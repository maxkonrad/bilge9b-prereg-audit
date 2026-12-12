from __future__ import annotations

import hashlib
import json
import math
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .config import ExperimentConfig
from .datasets_tr import GSM8KItem, load_gsm8k_tr
from .evaluator import (
    _load_hf_model_and_tokenizer,
    _run_gsm8k_tr_dry,
    _run_gsm8k_tr_real,
    _run_tr_mmlu_dry,
    _run_tr_mmlu_real,
)
from .datasets_tr import load_tr_mmlu
from .parser import detect_repetition_loop, extract_gsm8k_answer, numbers_match
from .prompts import build_gsm8k_tr_prompt


@dataclass(frozen=True)
class WSEConfig:
    n_diag: int = 120
    n_val: int = 80
    layer_counts: tuple[int, ...] = (2, 4)
    top_k_columns: tuple[int, ...] = (64, 128, 256)
    alphas: tuple[float, ...] = (0.5, 1.0, 1.5)
    n_shots: int = 5
    max_new_tokens: int = 320
    batch_size: int = 8
    tail_tokens_for_probe: int = 32
    seed: int = 20261212


@dataclass
class LayerDiagnosis:
    layer_idx: int
    fisher_score: float
    cohen_d: float
    direction_norm: float
    n_pass: int
    n_fail: int
    direction: np.ndarray        # shape: [d_model], unit vector
    column_scores: np.ndarray    # shape: [d_intermediate]


@dataclass
class WeightEditSpec:
    layers: list[int]
    columns_by_layer: dict[int, list[int]]
    alpha: float
    mode: str                    # "directional_ablation" or "random_control"
    total_model_params: int
    modified_params: int
    modified_fraction_pct: float
    patch_l2_norm: float
    patch_sha256: str


def load_disjoint_wse_splits(
    cfg: ExperimentConfig,
    wse_cfg: WSEConfig,
    dry_run: bool = False,
) -> tuple[list[GSM8KItem], list[GSM8KItem], list[GSM8KItem], list[GSM8KItem]]:
    """Return strictly disjoint (dev_5shot, diag, val, test) GSM8K-TR splits.

    Guarantees ZERO overlap with the frozen 5-shot pool [0:5] and frozen test slice [5:505].
    """
    if dry_run:
        test_items, dev_items, _ = load_gsm8k_tr(cfg.gsm8k_tr, cfg.seed, dry_run=True)
        rng = random.Random(wse_cfg.seed + 999)

        def _make_items(prefix: str, count: int) -> list[GSM8KItem]:
            out: list[GSM8KItem] = []
            for i in range(count):
                a, b, c = rng.randint(6, 40), rng.randint(2, 8), rng.randint(1, 15)
                ans = a * b + c
                out.append(
                    GSM8KItem(
                        item_id=f"{prefix}_{i}",
                        question=f"Bir sepette {b} paket ve her pakette {a} elma var. Masada {c} elma daha var. Toplam kaç elma?",
                        reference_solution=f"{b} * {a} = {a * b}. +{c} = {ans}.\nCevap: {ans}",
                        reference_number=float(ans),
                    )
                )
            return out

        return dev_items, _make_items("wse_diag", 24), _make_items("wse_val", 20), test_items

    from datasets import load_dataset
    from .parser import extract_reference_number

    ds_dict = load_dataset(cfg.gsm8k_tr.dataset_id)
    split_name = cfg.gsm8k_tr.split if cfg.gsm8k_tr.split in ds_dict else list(ds_dict.keys())[0]
    raw_ds = ds_dict[split_name]

    valid_items: list[GSM8KItem] = []
    for idx, row in enumerate(raw_ds):
        q = str(row.get("question") or row.get("soru") or "").strip()
        a_text = str(row.get("answer") or row.get("cevap") or "").strip()
        ref_num = extract_reference_number(a_text)
        if not q or ref_num is None:
            continue
        valid_items.append(
            GSM8KItem(
                item_id=f"gsm8k_{idx}",
                question=q,
                reference_solution=a_text,
                reference_number=ref_num,
            )
        )

    rng = random.Random(cfg.seed)
    indices = list(range(len(valid_items)))
    rng.shuffle(indices)

    n_fs = cfg.gsm8k_tr.n_fewshot_pool
    n_test = cfg.gsm8k_tr.n_test
    n_diag = wse_cfg.n_diag
    n_val = wse_cfg.n_val

    total_needed = n_fs + n_test + n_diag + n_val
    if len(indices) < total_needed:
        raise ValueError(f"Need {total_needed} GSM8K-TR rows, found {len(indices)}.")

    dev_items = [valid_items[i] for i in indices[:n_fs]]
    test_items = [valid_items[i] for i in indices[n_fs : n_fs + n_test]]
    diag_start = n_fs + n_test
    diag_items = [valid_items[i] for i in indices[diag_start : diag_start + n_diag]]
    val_items = [valid_items[i] for i in indices[diag_start + n_diag : diag_start + n_diag + n_val]]
    return dev_items, diag_items, val_items, test_items


def find_transformer_layers(model: Any) -> list[Any]:
    """Locate the decoder layer list on standard HF CausalLM architectures (Llama/Gemma/Qwen/etc.)."""
    for attr_path in (("model", "layers"), ("transformer", "h"), ("gpt_neox", "layers")):
        obj = model
        for part in attr_path:
            obj = getattr(obj, part, None)
            if obj is None:
                break
        if obj is not None and len(obj) > 0:
            return list(obj)
    raise RuntimeError("Could not locate decoder layers on model.")


def find_mlp_down_proj(layer: Any) -> Any:
    """Locate the MLP output projection linear layer (`W_down: d_inter -> d_model`)."""
    mlp = getattr(layer, "mlp", None)
    if mlp is not None:
        for name in ("down_proj", "c_proj", "fc2", "dense_4h_to_h", "w2"):
            proj = getattr(mlp, name, None)
            if proj is not None and hasattr(proj, "weight"):
                return proj
    raise RuntimeError(f"Could not locate MLP down_proj in layer {type(layer).__name__}")


def _compute_layer_diagnosis_from_arrays(
    layer_idx: int,
    h_pass: np.ndarray,
    h_fail: np.ndarray,
    z_pass: np.ndarray,
    z_fail: np.ndarray,
    w_down: np.ndarray,
) -> LayerDiagnosis:
    """Compute contrastive failure direction v_l and per-column surgical contribution scores.

    Args:
        h_pass: [N_pass, d_model] MLP outputs on successful items
        h_fail: [N_fail, d_model] MLP outputs on failed/looping items
        z_pass: [N_pass, d_inter] pre-down_proj activations on successful items
        z_fail: [N_fail, d_inter] pre-down_proj activations on failed items
        w_down: [d_model, d_inter] MLP down_proj weight matrix
    """
    mu_pass = h_pass.mean(axis=0)
    mu_fail = h_fail.mean(axis=0)
    diff = mu_fail - mu_pass
    norm = float(np.linalg.norm(diff))
    if norm < 1e-12:
        unit_v = np.zeros_like(diff)
        cohen_d = 0.0
        fisher = 0.0
    else:
        unit_v = diff / norm
        proj_pass = h_pass @ unit_v
        proj_fail = h_fail @ unit_v
        var_pass = float(np.var(proj_pass)) + 1e-8
        var_fail = float(np.var(proj_fail)) + 1e-8
        pooled_sd = math.sqrt(0.5 * (var_pass + var_fail))
        cohen_d = float((proj_fail.mean() - proj_pass.mean()) / pooled_sd)
        fisher = float(((proj_fail.mean() - proj_pass.mean()) ** 2) / (var_pass + var_fail))

    # Per-column contribution toward failure direction:
    # column j adds z_j * W[:, j] to h, so its directional shift is Δz_j * (v^T W[:, j])
    delta_z = z_fail.mean(axis=0) - z_pass.mean(axis=0)  # [d_inter]
    col_align = unit_v @ w_down                          # [d_inter]
    # Positive product means column j pushes representations toward FAIL; rank by signed positive push
    signed_push = delta_z * col_align
    col_scores = np.maximum(signed_push, 0.0) + 0.1 * np.abs(signed_push)

    return LayerDiagnosis(
        layer_idx=layer_idx,
        fisher_score=fisher,
        cohen_d=cohen_d,
        direction_norm=norm,
        n_pass=int(len(h_pass)),
        n_fail=int(len(h_fail)),
        direction=unit_v.astype(np.float32),
        column_scores=col_scores.astype(np.float32),
    )


def diagnose_model_real(
    model: Any,
    tokenizer: Any,
    diag_items: list[GSM8KItem],
    dev_items: list[GSM8KItem],
    wse_cfg: WSEConfig,
    stop_strings: tuple[str, ...],
) -> tuple[list[LayerDiagnosis], list[dict[str, Any]]]:
    """Run greedy rollouts on disjoint diag split, then probe MLP down_proj activations."""
    import torch

    layers = find_transformer_layers(model)
    n_layers = len(layers)

    # 1. Rollout on diag items to separate PASS vs FAIL sequences
    rollout_records: list[dict[str, Any]] = []
    full_texts: list[str] = []
    pass_flags: list[bool] = []

    for i in range(0, len(diag_items), wse_cfg.batch_size):
        batch = diag_items[i : i + wse_cfg.batch_size]
        prompts = [build_gsm8k_tr_prompt(it, dev_items, wse_cfg.n_shots) for it in batch]
        enc = tokenizer(prompts, return_tensors="pt", padding=True, truncation=True, max_length=2048)
        enc = {k: v.to(model.device) for k, v in enc.items()}
        input_len = enc["input_ids"].shape[1]

        with torch.inference_mode():
            gen_out = model.generate(
                **enc,
                max_new_tokens=wse_cfg.max_new_tokens,
                do_sample=False,
                repetition_penalty=1.0,
                temperature=None,
                top_p=None,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )

        gen_tokens = gen_out[:, input_len:]
        for it, prompt, tok_row in zip(batch, prompts, gen_tokens):
            non_pad = tok_row[tok_row != tokenizer.pad_token_id]
            raw = tokenizer.decode(non_pad, skip_special_tokens=True)
            earliest = len(raw)
            hit_stop = False
            for s in stop_strings:
                idx = raw.find(s)
                if idx != -1 and idx < earliest:
                    earliest = idx
                    hit_stop = True
            clean = raw[:earliest]
            parsed = extract_gsm8k_answer(clean)
            ok = numbers_match(parsed.value, it.reference_number)
            trunc = (int(non_pad.numel()) >= wse_cfg.max_new_tokens) and (not hit_stop) and (parsed.mode != "strict")
            looped = detect_repetition_loop(clean)
            rollout_records.append(
                {
                    "item_id": it.item_id,
                    "correct": ok,
                    "parse_mode": parsed.mode,
                    "truncated": trunc,
                    "loop_detected": looped,
                    "gen_tokens": int(non_pad.numel()),
                }
            )
            full_texts.append(prompt + clean)
            pass_flags.append(ok and not trunc and not looped)

    n_pass = sum(pass_flags)
    n_fail = len(pass_flags) - n_pass
    if n_pass < 3 or n_fail < 3:
        raise RuntimeError(
            f"Need at least 3 PASS and 3 FAIL diag items for contrastive probing "
            f"(got {n_pass} pass, {n_fail} fail)."
        )

    # 2. Forward pass with hooks on each layer's mlp.down_proj to collect mean tail activations
    h_pass_lists: list[list[np.ndarray]] = [[] for _ in range(n_layers)]
    h_fail_lists: list[list[np.ndarray]] = [[] for _ in range(n_layers)]
    z_pass_lists: list[list[np.ndarray]] = [[] for _ in range(n_layers)]
    z_fail_lists: list[list[np.ndarray]] = [[] for _ in range(n_layers)]

    # Use single-example (or small batch) forward passes so tail token slicing is exact
    captured_in: dict[int, np.ndarray] = {}
    captured_out: dict[int, np.ndarray] = {}
    hooks = []

    def _make_hook(l_idx: int):
        def _hook(_mod: Any, inp: tuple[Any, ...], out: Any) -> None:
            # inp[0]: [1, seq, d_inter], out: [1, seq, d_model]
            tail = wse_cfg.tail_tokens_for_probe
            z_tail = inp[0][0, -tail:, :].float().mean(dim=0).cpu().numpy()
            h_tail = out[0, -tail:, :].float().mean(dim=0).cpu().numpy()
            captured_in[l_idx] = z_tail
            captured_out[l_idx] = h_tail

        return _hook

    for l_idx, layer in enumerate(layers):
        proj = find_mlp_down_proj(layer)
        hooks.append(proj.register_forward_hook(_make_hook(l_idx)))

    try:
        for text, is_pass in zip(full_texts, pass_flags):
            captured_in.clear()
            captured_out.clear()
            enc = tokenizer(text, return_tensors="pt", truncation=True, max_length=2048)
            enc = {k: v.to(model.device) for k, v in enc.items()}
            with torch.inference_mode():
                try:
                    _ = model(**enc, use_cache=False, logits_to_keep=1)
                except TypeError:
                    _ = model(**enc, use_cache=False)
            del enc
            for l_idx in range(n_layers):
                if is_pass:
                    z_pass_lists[l_idx].append(captured_in[l_idx])
                    h_pass_lists[l_idx].append(captured_out[l_idx])
                else:
                    z_fail_lists[l_idx].append(captured_in[l_idx])
                    h_fail_lists[l_idx].append(captured_out[l_idx])
    finally:
        for hk in hooks:
            hk.remove()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    diagnoses: list[LayerDiagnosis] = []
    for l_idx, layer in enumerate(layers):
        proj = find_mlp_down_proj(layer)
        w_down = proj.weight.detach().float().cpu().numpy()
        diag = _compute_layer_diagnosis_from_arrays(
            layer_idx=l_idx,
            h_pass=np.stack(h_pass_lists[l_idx], axis=0),
            h_fail=np.stack(h_fail_lists[l_idx], axis=0),
            z_pass=np.stack(z_pass_lists[l_idx], axis=0),
            z_fail=np.stack(z_fail_lists[l_idx], axis=0),
            w_down=w_down,
        )
        diagnoses.append(diag)

    return diagnoses, rollout_records


def apply_surgical_weight_edit(
    model: Any,
    diagnoses_by_layer: dict[int, LayerDiagnosis],
    selected_layers: list[int],
    top_k: int,
    alpha: float,
    mode: str = "directional_ablation",
    seed: int = 20261212,
) -> tuple[WeightEditSpec, dict[int, tuple[list[int], Any]]]:
    """Apply in-place reversible rank-1 directional ablation to top-k MLP down_proj columns.

    Returns (WeightEditSpec, backup_slices) so edits can be cleanly reverted via `restore_weight_edit`.
    """
    import torch

    layers = find_transformer_layers(model)
    total_params = sum(p.numel() for p in model.parameters())
    rng = random.Random(seed)

    columns_by_layer: dict[int, list[int]] = {}
    backup_slices: dict[int, tuple[list[int], torch.Tensor]] = {}
    modified_params = 0
    l2_sq_sum = 0.0
    hasher = hashlib.sha256()

    for l_idx in selected_layers:
        diag = diagnoses_by_layer[l_idx]
        proj = find_mlp_down_proj(layers[l_idx])
        w = proj.weight.data  # [d_model, d_inter]
        d_model, d_inter = w.shape
        k_eff = min(top_k, d_inter)

        if mode == "directional_ablation":
            col_indices = np.argsort(-diag.column_scores)[:k_eff].tolist()
        elif mode == "random_control":
            col_indices = sorted(rng.sample(range(d_inter), k_eff))
        else:
            raise ValueError(f"Unsupported WSE mode: {mode}")

        col_idx_t = torch.tensor(col_indices, dtype=torch.long, device=w.device)
        orig_cols = w[:, col_idx_t].detach().clone()
        backup_slices[l_idx] = (col_indices, orig_cols.cpu())

        # W[:, S] <- W[:, S] - alpha * v * (v^T @ W[:, S])
        v = torch.tensor(diag.direction, dtype=torch.float32, device=w.device)
        v_norm = torch.linalg.norm(v)
        if float(v_norm) > 1e-12:
            v = v / v_norm
            cols_f32 = orig_cols.float()
            proj_coeff = torch.matmul(v, cols_f32)         # [k_eff]
            delta = alpha * torch.outer(v, proj_coeff)     # [d_model, k_eff]
            new_cols = (cols_f32 - delta).to(w.dtype)
            w[:, col_idx_t] = new_cols

            delta_np = delta.detach().cpu().numpy().astype(np.float32)
            l2_sq_sum += float(np.sum(delta_np**2))
            hasher.update(f"layer={l_idx};cols={col_indices};".encode("utf-8"))
            hasher.update(delta_np.tobytes())

        columns_by_layer[l_idx] = col_indices
        modified_params += d_model * k_eff

    spec = WeightEditSpec(
        layers=list(selected_layers),
        columns_by_layer=columns_by_layer,
        alpha=float(alpha),
        mode=mode,
        total_model_params=int(total_params),
        modified_params=int(modified_params),
        modified_fraction_pct=round(100.0 * modified_params / max(total_params, 1), 6),
        patch_l2_norm=round(math.sqrt(l2_sq_sum), 6),
        patch_sha256=hasher.hexdigest(),
    )
    return spec, backup_slices


def restore_weight_edit(model: Any, backup_slices: dict[int, tuple[list[int], Any]]) -> None:
    """Restore original weight columns in-place so the model returns bit-identically to unedited BF16."""
    import torch

    layers = find_transformer_layers(model)
    for l_idx, (col_indices, orig_cols_cpu) in backup_slices.items():
        proj = find_mlp_down_proj(layers[l_idx])
        w = proj.weight.data
        col_idx_t = torch.tensor(col_indices, dtype=torch.long, device=w.device)
        w[:, col_idx_t] = orig_cols_cpu.to(device=w.device, dtype=w.dtype)


def save_compact_patch(
    model: Any,
    spec: WeightEditSpec,
    out_path: str | Path,
) -> Path:
    """Save only the modified columns (~a few MB) instead of an 18 GB full checkpoint."""
    import torch

    layers = find_transformer_layers(model)
    payload: dict[str, Any] = {"spec": asdict(spec), "edited_columns": {}}
    for l_idx, cols in spec.columns_by_layer.items():
        proj = find_mlp_down_proj(layers[l_idx])
        col_idx_t = torch.tensor(cols, dtype=torch.long, device=proj.weight.device)
        payload["edited_columns"][l_idx] = {
            "columns": cols,
            "values": proj.weight.data[:, col_idx_t].detach().cpu(),
        }
    target = Path(out_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, target)
    return target


def _eval_gsm8k_subset_quick(
    model: Any,
    tokenizer: Any,
    items: list[GSM8KItem],
    dev_items: list[GSM8KItem],
    wse_cfg: WSEConfig,
    stop_strings: tuple[str, ...],
) -> dict[str, float]:
    import torch

    correct = 0
    trunc_or_loop = 0
    for i in range(0, len(items), wse_cfg.batch_size):
        batch = items[i : i + wse_cfg.batch_size]
        prompts = [build_gsm8k_tr_prompt(it, dev_items, wse_cfg.n_shots) for it in batch]
        enc = tokenizer(prompts, return_tensors="pt", padding=True, truncation=True, max_length=2048)
        enc = {k: v.to(model.device) for k, v in enc.items()}
        input_len = enc["input_ids"].shape[1]

        with torch.inference_mode():
            gen_out = model.generate(
                **enc,
                max_new_tokens=wse_cfg.max_new_tokens,
                do_sample=False,
                repetition_penalty=1.0,
                temperature=None,
                top_p=None,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )

        for it, tok_row in zip(batch, gen_out[:, input_len:]):
            non_pad = tok_row[tok_row != tokenizer.pad_token_id]
            raw = tokenizer.decode(non_pad, skip_special_tokens=True)
            earliest = len(raw)
            hit_stop = False
            for s in stop_strings:
                idx = raw.find(s)
                if idx != -1 and idx < earliest:
                    earliest = idx
                    hit_stop = True
            clean = raw[:earliest]
            parsed = extract_gsm8k_answer(clean)
            if numbers_match(parsed.value, it.reference_number):
                correct += 1
            trunc = (int(non_pad.numel()) >= wse_cfg.max_new_tokens) and (not hit_stop) and (parsed.mode != "strict")
            if trunc or detect_repetition_loop(clean):
                trunc_or_loop += 1

    n = max(len(items), 1)
    return {
        "accuracy": correct / n,
        "trunc_or_loop_rate": trunc_or_loop / n,
        "n": len(items),
    }


def _run_wse_dry(
    cfg: ExperimentConfig,
    wse_cfg: WSEConfig,
    output_dir: Path,
) -> Path:
    """Deterministic synthetic dry-run for verifying the complete WSE pipeline locally."""
    output_dir.mkdir(parents=True, exist_ok=True)
    dev_items, diag_items, val_items, test_items = load_disjoint_wse_splits(cfg, wse_cfg, dry_run=True)
    mmlu_items, _, _ = load_tr_mmlu(cfg.tr_mmlu, cfg.seed, dry_run=True)

    rng = np.random.default_rng(wse_cfg.seed)
    n_layers = 32
    d_model = 4096
    d_inter = 14336

    # Synthetic layer separability peaking in middle-late layers (18..24)
    layer_profile = []
    for l_idx in range(n_layers):
        peak = math.exp(-((l_idx - 21) ** 2) / 18.0)
        fisher = float(0.15 + 1.35 * peak + rng.uniform(0.0, 0.08))
        layer_profile.append(
            {
                "layer_idx": l_idx,
                "fisher_score": round(fisher, 5),
                "cohen_d": round(math.sqrt(2.0 * fisher), 5),
                "direction_norm": round(float(1.2 + 0.8 * peak), 4),
            }
        )

    ranked_layers = [r["layer_idx"] for r in sorted(layer_profile, key=lambda x: -x["fisher_score"])]

    # Synthetic validation sweep
    val_baseline = {"accuracy": 0.45, "trunc_or_loop_rate": 0.20, "n": len(val_items)}
    sweep_rows = []
    best_row = None
    for n_l in wse_cfg.layer_counts:
        for k in wse_cfg.top_k_columns:
            for alpha in wse_cfg.alphas:
                gain = 0.10 if (n_l == 2 and k == 128 and alpha == 1.0) else rng.uniform(-0.02, 0.07)
                acc = round(min(0.95, val_baseline["accuracy"] + gain), 4)
                tl = round(max(0.02, val_baseline["trunc_or_loop_rate"] - max(0.0, gain) * 0.8), 4)
                row = {
                    "n_layers": n_l,
                    "layers": ranked_layers[:n_l],
                    "top_k": k,
                    "alpha": alpha,
                    "val_accuracy": acc,
                    "val_trunc_or_loop_rate": tl,
                    "val_delta_vs_base": round(acc - val_baseline["accuracy"], 4),
                }
                sweep_rows.append(row)
                if best_row is None or (row["val_accuracy"], -row["val_trunc_or_loop_rate"]) > (
                    best_row["val_accuracy"],
                    -best_row["val_trunc_or_loop_rate"],
                ):
                    best_row = row

    assert best_row is not None
    total_params = 9_000_000_000
    mod_params = len(best_row["layers"]) * best_row["top_k"] * d_model

    best_spec = WeightEditSpec(
        layers=best_row["layers"],
        columns_by_layer={l: list(range(best_row["top_k"])) for l in best_row["layers"]},
        alpha=best_row["alpha"],
        mode="directional_ablation",
        total_model_params=total_params,
        modified_params=mod_params,
        modified_fraction_pct=round(100.0 * mod_params / total_params, 6),
        patch_l2_norm=3.4215,
        patch_sha256=hashlib.sha256(b"dry-run-wse-patch").hexdigest(),
    )

    # Generate held-out GSM8K-TR & TR-MMLU JSONL for 3 arms: unedited, wse_edited, wse_random_control
    def _write_dry_arm(arm: str, gsm_boost: float, mmlu_shift: float, trunc_mult: float) -> None:
        g_path = output_dir / "gsm8k_tr" / f"{arm}.jsonl"
        g_path.parent.mkdir(parents=True, exist_ok=True)
        with g_path.open("w", encoding="utf-8") as fg:
            for idx, it in enumerate(test_items):
                irng = random.Random(cfg.seed + 5000 + idx * 131)
                ease = irng.uniform(0.15, 0.55)
                crng = random.Random(cfg.seed + 5000 + idx * 131 + hash(arm) % 10000)
                p_ok = min(0.96, max(0.05, ease + 0.22 + gsm_boost))
                ok = crng.random() < p_ok
                trunc = (not ok) and (crng.random() < 0.14 * trunc_mult)
                looped = trunc and (crng.random() < 0.6)
                rec = {
                    "item_id": it.item_id,
                    "reference_number": it.reference_number,
                    "predicted_number": it.reference_number if ok else (None if trunc else it.reference_number + 5),
                    "parse_mode": "strict" if not trunc else "none",
                    "correct": ok,
                    "gen_tokens": 320 if trunc else crng.randint(50, 150),
                    "truncated": trunc,
                    "loop_detected": looped,
                }
                fg.write(json.dumps(rec, ensure_ascii=False) + "\n")

        m_path = output_dir / "tr_mmlu" / f"{arm}.jsonl"
        m_path.parent.mkdir(parents=True, exist_ok=True)
        with m_path.open("w", encoding="utf-8") as fm:
            for idx, it in enumerate(mmlu_items):
                irng = random.Random(cfg.seed + idx * 97)
                ease = irng.uniform(0.35, 0.75)
                crng = random.Random(cfg.seed + idx * 97 + hash(arm) % 10000)
                p_ok = min(0.97, max(0.10, ease + 0.095 + mmlu_shift))
                ok = crng.random() < p_ok
                rec = {
                    "item_id": it.item_id,
                    "subject": it.subject,
                    "gold_idx": it.answer_idx,
                    "pred_idx": it.answer_idx if ok else (it.answer_idx + 1) % 4,
                    "correct": ok,
                    "confidence": 0.78 if ok else 0.55,
                    "nll": 0.25 if ok else 1.4,
                    "brier": 0.08 if ok else 0.65,
                }
                fm.write(json.dumps(rec, ensure_ascii=False) + "\n")

    _write_dry_arm("unedited", gsm_boost=0.0, mmlu_shift=0.0, trunc_mult=1.0)
    _write_dry_arm("wse_edited", gsm_boost=0.14, mmlu_shift=-0.005, trunc_mult=0.35)
    _write_dry_arm("wse_random_control", gsm_boost=-0.01, mmlu_shift=-0.01, trunc_mult=1.05)

    manifest = {
        "experiment": "bilge9b-weight-space-editing-v1",
        "dry_run": True,
        "wse_config": asdict(wse_cfg),
        "layer_profile": layer_profile,
        "val_baseline": val_baseline,
        "val_sweep": sweep_rows,
        "selected_edit": asdict(best_spec),
        "diag_summary": {"n_diag": len(diag_items), "d_model": d_model, "d_intermediate": d_inter},
    }
    manifest_path = output_dir / "wse_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return manifest_path


def _save_diag_cache(
    cache_path: Path,
    diagnoses: list[LayerDiagnosis],
    diag_rollouts: list[dict[str, Any]],
) -> None:
    meta = {
        "diag_rollouts": diag_rollouts,
        "layers": [
            {
                "layer_idx": d.layer_idx,
                "fisher_score": d.fisher_score,
                "cohen_d": d.cohen_d,
                "direction_norm": d.direction_norm,
                "n_pass": d.n_pass,
                "n_fail": d.n_fail,
            }
            for d in diagnoses
        ],
    }
    arrays: dict[str, Any] = {"meta_json": np.array(json.dumps(meta, ensure_ascii=False))}
    for d in diagnoses:
        arrays[f"dir_{d.layer_idx}"] = d.direction
        arrays[f"col_{d.layer_idx}"] = d.column_scores
    np.savez_compressed(cache_path, **arrays)


def _load_diag_cache(cache_path: Path) -> tuple[list[LayerDiagnosis], list[dict[str, Any]]]:
    data = np.load(cache_path, allow_pickle=False)
    meta = json.loads(str(data["meta_json"]))
    diagnoses: list[LayerDiagnosis] = []
    for row in meta["layers"]:
        l_idx = int(row["layer_idx"])
        diagnoses.append(
            LayerDiagnosis(
                layer_idx=l_idx,
                fisher_score=float(row["fisher_score"]),
                cohen_d=float(row["cohen_d"]),
                direction_norm=float(row["direction_norm"]),
                n_pass=int(row["n_pass"]),
                n_fail=int(row["n_fail"]),
                direction=data[f"dir_{l_idx}"],
                column_scores=data[f"col_{l_idx}"],
            )
        )
    return diagnoses, list(meta["diag_rollouts"])


def run_weight_space_editing(
    cfg: ExperimentConfig,
    wse_cfg: WSEConfig,
    output_dir: str | Path,
    existing_bf16_results_dir: str | Path | None = None,
    dry_run: bool = False,
) -> Path:
    """Full end-to-end Weight-Space Editing experiment on BILGEM-AI/Bilge-9B-base.

    1. Loads strictly disjoint (dev_5shot, diag, val, test) GSM8K-TR splits + TR-MMLU test split.
    2. Diagnoses failure/loop directions in MLP down_proj across all layers on `diag` (cached to Drive).
    3. Sweeps surgical top-k column rank-1 edits on `val` reversibly in-memory (cached to Drive).
    4. Locks best edit, saves compact `.pt` patch, and evaluates held-out GSM8K-TR & TR-MMLU for:
       - `unedited` (reuses `existing_bf16_results_dir` if already completed!)
       - `wse_edited`
       - `wse_random_control`
    """
    out_root = Path(output_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    if dry_run:
        return _run_wse_dry(cfg, wse_cfg, out_root)

    import shutil
    import torch

    dev_items, diag_items, val_items, test_items = load_disjoint_wse_splits(cfg, wse_cfg, dry_run=False)
    mmlu_items, mmlu_dev, _ = load_tr_mmlu(cfg.tr_mmlu, cfg.seed, dry_run=False)

    model, tokenizer, model_meta = _load_hf_model_and_tokenizer(cfg, precision="bf16")

    # Phase 1: Diagnosis on disjoint diag split (with resume cache!)
    t0 = time.perf_counter()
    diag_cache_path = out_root / "wse_diag_cache.npz"
    if diag_cache_path.exists():
        print(f"[WSE 1/4] Loaded cached diagnosis from {diag_cache_path}", flush=True)
        diagnoses, diag_rollouts = _load_diag_cache(diag_cache_path)
    else:
        print(f"[WSE 1/4] Running diagnosis rollouts & MLP activation probing on {len(diag_items)} disjoint items...", flush=True)
        diagnoses, diag_rollouts = diagnose_model_real(
            model=model,
            tokenizer=tokenizer,
            diag_items=diag_items,
            dev_items=dev_items,
            wse_cfg=wse_cfg,
            stop_strings=cfg.gsm8k_tr.stop_strings,
        )
        _save_diag_cache(diag_cache_path, diagnoses, diag_rollouts)

    diag_by_layer = {d.layer_idx: d for d in diagnoses}
    ranked_layers = [d.layer_idx for d in sorted(diagnoses, key=lambda x: -x.fisher_score)]
    print(
        f"[WSE 1/4] Top failure-separating layers (Fisher): {ranked_layers[:6]} "
        f"(diag pass={sum(r['correct'] for r in diag_rollouts)}/{len(diag_rollouts)})",
        flush=True,
    )

    # Phase 2: Validation sweep (reversible in-memory edits, with resume cache!)
    sweep_cache_path = out_root / "wse_sweep_cache.json"
    if sweep_cache_path.exists():
        print(f"[WSE 2/4] Loaded cached val sweep from {sweep_cache_path}", flush=True)
        sc = json.loads(sweep_cache_path.read_text(encoding="utf-8"))
        val_baseline = sc["val_baseline"]
        sweep_rows = sc["val_sweep"]
        best_row = sc["best_row"]
    else:
        print(f"[WSE 2/4] Evaluating unedited baseline on {len(val_items)} disjoint val items...", flush=True)
        val_baseline = _eval_gsm8k_subset_quick(
            model, tokenizer, val_items, dev_items, wse_cfg, cfg.gsm8k_tr.stop_strings
        )
        print(
            f"[WSE 2/4] Val baseline acc={val_baseline['accuracy']*100:.2f}%, "
            f"trunc/loop={val_baseline['trunc_or_loop_rate']*100:.2f}%",
            flush=True,
        )

        sweep_rows = []
        best_row = None
        for n_l in wse_cfg.layer_counts:
            chosen_layers = ranked_layers[:n_l]
            for k in wse_cfg.top_k_columns:
                for alpha in wse_cfg.alphas:
                    spec, backup = apply_surgical_weight_edit(
                        model=model,
                        diagnoses_by_layer=diag_by_layer,
                        selected_layers=chosen_layers,
                        top_k=k,
                        alpha=alpha,
                        mode="directional_ablation",
                        seed=wse_cfg.seed,
                    )
                    try:
                        metrics = _eval_gsm8k_subset_quick(
                            model, tokenizer, val_items, dev_items, wse_cfg, cfg.gsm8k_tr.stop_strings
                        )
                    finally:
                        restore_weight_edit(model, backup)

                    row = {
                        "n_layers": n_l,
                        "layers": chosen_layers,
                        "top_k": k,
                        "alpha": alpha,
                        "modified_params": spec.modified_params,
                        "modified_fraction_pct": spec.modified_fraction_pct,
                        "val_accuracy": round(metrics["accuracy"], 5),
                        "val_trunc_or_loop_rate": round(metrics["trunc_or_loop_rate"], 5),
                        "val_delta_vs_base": round(metrics["accuracy"] - val_baseline["accuracy"], 5),
                    }
                    sweep_rows.append(row)
                    print(
                        f"  -> layers={chosen_layers} k={k} alpha={alpha} ({spec.modified_fraction_pct:.4f}% params): "
                        f"val_acc={metrics['accuracy']*100:.2f}% ({row['val_delta_vs_base']*100:+.2f} pp)",
                        flush=True,
                    )
                    if best_row is None or (row["val_accuracy"], -row["val_trunc_or_loop_rate"]) > (
                        best_row["val_accuracy"],
                        -best_row["val_trunc_or_loop_rate"],
                    ):
                        best_row = row

        sweep_cache_path.write_text(
            json.dumps(
                {"val_baseline": val_baseline, "val_sweep": sweep_rows, "best_row": best_row},
                indent=2,
                ensure_ascii=False,
            )
            + "\n",
            encoding="utf-8",
        )

    assert best_row is not None
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    print(
        f"[WSE 3/4] Locked winning edit: layers={best_row['layers']}, k={best_row['top_k']}, "
        f"alpha={best_row['alpha']} -> evaluating held-out GSM8K-TR & TR-MMLU...",
        flush=True,
    )

    # Phase 3: Held-out evaluation (Arm 1: Unedited — reuse existing bf16_5shot if present!)
    unedited_gsm = out_root / "gsm8k_tr" / "unedited.jsonl"
    unedited_mmlu = out_root / "tr_mmlu" / "unedited.jsonl"
    if existing_bf16_results_dir is not None:
        ext = Path(existing_bf16_results_dir)
        src_g = ext / "gsm8k_tr" / "bf16_5shot.jsonl"
        src_m = ext / "tr_mmlu" / "bf16_5shot.jsonl"
        if src_g.exists() and not unedited_gsm.exists():
            unedited_gsm.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src_g, unedited_gsm)
        if src_m.exists() and not unedited_mmlu.exists():
            unedited_mmlu.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src_m, unedited_mmlu)

    _run_gsm8k_tr_real(model, tokenizer, test_items, dev_items, wse_cfg.n_shots, cfg, unedited_gsm)
    _run_tr_mmlu_real(
        model,
        tokenizer,
        model_meta["choice_token_ids"],
        mmlu_items,
        mmlu_dev,
        wse_cfg.n_shots,
        cfg,
        unedited_mmlu,
    )

    # Phase 3: Arm 2 — Locked Surgical Weight-Space Edit
    best_spec, best_backup = apply_surgical_weight_edit(
        model=model,
        diagnoses_by_layer=diag_by_layer,
        selected_layers=best_row["layers"],
        top_k=best_row["top_k"],
        alpha=best_row["alpha"],
        mode="directional_ablation",
        seed=wse_cfg.seed,
    )
    try:
        save_compact_patch(model, best_spec, out_root / "bilge9b_wse_patch.pt")
        _run_gsm8k_tr_real(
            model,
            tokenizer,
            test_items,
            dev_items,
            wse_cfg.n_shots,
            cfg,
            out_root / "gsm8k_tr" / "wse_edited.jsonl",
        )
        _run_tr_mmlu_real(
            model,
            tokenizer,
            model_meta["choice_token_ids"],
            mmlu_items,
            mmlu_dev,
            wse_cfg.n_shots,
            cfg,
            out_root / "tr_mmlu" / "wse_edited.jsonl",
        )
    finally:
        restore_weight_edit(model, best_backup)

    # Phase 3: Arm 3 — Random-Column Control (same # of modified weights in same layers!)
    rand_spec, rand_backup = apply_surgical_weight_edit(
        model=model,
        diagnoses_by_layer=diag_by_layer,
        selected_layers=best_row["layers"],
        top_k=best_row["top_k"],
        alpha=best_row["alpha"],
        mode="random_control",
        seed=wse_cfg.seed + 777,
    )
    try:
        _run_gsm8k_tr_real(
            model,
            tokenizer,
            test_items,
            dev_items,
            wse_cfg.n_shots,
            cfg,
            out_root / "gsm8k_tr" / "wse_random_control.jsonl",
        )
        _run_tr_mmlu_real(
            model,
            tokenizer,
            model_meta["choice_token_ids"],
            mmlu_items,
            mmlu_dev,
            wse_cfg.n_shots,
            cfg,
            out_root / "tr_mmlu" / "wse_random_control.jsonl",
        )
    finally:
        restore_weight_edit(model, rand_backup)

    manifest = {
        "experiment": "bilge9b-weight-space-editing-v1",
        "dry_run": False,
        "elapsed_total_s": round(time.perf_counter() - t0, 2),
        "model_meta": model_meta,
        "wse_config": asdict(wse_cfg),
        "diag_rollout_summary": {
            "n_diag": len(diag_rollouts),
            "n_pass": sum(1 for r in diag_rollouts if r["correct"]),
            "n_truncated": sum(1 for r in diag_rollouts if r["truncated"]),
            "n_loop": sum(1 for r in diag_rollouts if r["loop_detected"]),
        },
        "layer_profile": [
            {
                "layer_idx": d.layer_idx,
                "fisher_score": round(d.fisher_score, 6),
                "cohen_d": round(d.cohen_d, 6),
                "direction_norm": round(d.direction_norm, 6),
            }
            for d in diagnoses
        ],
        "val_baseline": val_baseline,
        "val_sweep": sweep_rows,
        "selected_edit": asdict(best_spec),
        "random_control_edit": asdict(rand_spec),
    }
    manifest_path = out_root / "wse_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return manifest_path
