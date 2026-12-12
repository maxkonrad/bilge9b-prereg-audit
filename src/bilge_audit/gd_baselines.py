from __future__ import annotations

import gc
import hashlib
import json
import math
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from .config import ExperimentConfig
from .datasets_tr import GSM8KItem, load_tr_mmlu
from .evaluator import (
    _load_hf_model_and_tokenizer,
    _run_gsm8k_tr_real,
    _run_tr_mmlu_real,
)
from .prompts import GSM8K_HEADER, _normalize_gsm8k_demo_solution
from .weight_editor import (
    WSEConfig,
    find_mlp_down_proj,
    find_transformer_layers,
    load_disjoint_wse_splits,
    restore_weight_edit,
)


@dataclass(frozen=True)
class GDBaselineConfig:
    n_train: int = 400
    epochs: int = 2
    batch_size: int = 2
    grad_accum_steps: int = 8
    max_seq_length: int = 768
    sparse_lr: float = 5e-4
    lora_lr: float = 2e-4
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    n_eval_shots: int = 5
    seed: int = 20261212


def load_disjoint_gd_train_split(
    cfg: ExperimentConfig,
    wse_cfg: WSEConfig,
    gd_cfg: GDBaselineConfig,
    dry_run: bool = False,
) -> list[GSM8KItem]:
    """Load strictly disjoint GSM8K-TR training examples AFTER dev + test + diag + val.

    Slice layout (all from the same seed=20261212 permutation):
      [0 : 5]               -> 5-shot dev exemplars
      [5 : 505]             -> Frozen held-out test set (N=500)
      [505 : 625]           -> WSE diagnosis split (N=120)
      [625 : 705]           -> WSE validation sweep split (N=80)
      [705 : 705 + n_train] -> GD (Sparse GD + LoRA) training split (N=400)
    """
    if dry_run:
        rng = random.Random(gd_cfg.seed + 333)
        items: list[GSM8KItem] = []
        for i in range(20):
            a, b, c = rng.randint(5, 30), rng.randint(2, 7), rng.randint(1, 12)
            ans = a * b + c
            items.append(
                GSM8KItem(
                    item_id=f"gd_train_{i}",
                    question=f"Bir sınıfta {b} sıra ve her sırada {a} kitap var. Masada {c} kitap daha var. Toplam kaç kitap?",
                    reference_solution=f"{b} * {a} = {a * b}. +{c} = {ans}.\nCevap: {ans}",
                    reference_number=float(ans),
                )
            )
        return items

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

    start = cfg.gsm8k_tr.n_fewshot_pool + cfg.gsm8k_tr.n_test + wse_cfg.n_diag + wse_cfg.n_val
    end = start + gd_cfg.n_train
    if len(indices) < end:
        raise ValueError(f"Need {end} rows for disjoint GD train split, found {len(indices)}.")
    return [valid_items[i] for i in indices[start:end]]


def make_sparse_column_delta_wrapper(base_linear: Any, col_indices: list[int]) -> Any:
    """Wrap an nn.Linear so ONLY the selected input columns receive trainable deltas.

    Untouched columns remain structurally frozen and consume zero optimizer memory.
    """
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    class SparseColumnDeltaLinear(nn.Module):
        def __init__(self, linear: nn.Linear, cols: list[int]) -> None:
            super().__init__()
            self.base = linear
            self.base.weight.requires_grad_(False)
            if self.base.bias is not None:
                self.base.bias.requires_grad_(False)
            self.register_buffer(
                "col_idx",
                torch.tensor(cols, dtype=torch.long, device=linear.weight.device),
            )
            d_out = linear.weight.shape[0]
            self.delta = nn.Parameter(
                torch.zeros(d_out, len(cols), dtype=torch.float32, device=linear.weight.device)
            )

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            base_out = self.base(x)
            x_sel = x.index_select(-1, self.col_idx)
            delta_out = F.linear(x_sel.float(), self.delta).to(base_out.dtype)
            return base_out + delta_out

        def merge_into_base(self) -> tuple[list[int], torch.Tensor, float]:
            with torch.no_grad():
                cols = self.col_idx.detach().cpu().tolist()
                orig_cols = self.base.weight.data[:, self.col_idx].detach().clone().cpu()
                delta_f32 = self.delta.detach().float()
                l2 = float(torch.linalg.norm(delta_f32).item())
                merged = (self.base.weight.data[:, self.col_idx].float() + delta_f32).to(
                    self.base.weight.dtype
                )
                self.base.weight.data[:, self.col_idx] = merged
            return cols, orig_cols, l2

    return SparseColumnDeltaLinear(base_linear, col_indices)


def _format_sft_pair(item: GSM8KItem) -> tuple[str, str]:
    prompt = f"{GSM8K_HEADER}\n\nSoru: {item.question}\nÇözüm:\n"
    target = _normalize_gsm8k_demo_solution(item)
    return prompt, target


def _build_tokenized_sft_samples(
    items: list[GSM8KItem],
    tokenizer: Any,
    max_seq_length: int,
) -> list[dict[str, list[int]]]:
    eos_id = tokenizer.eos_token_id
    samples: list[dict[str, list[int]]] = []
    for it in items:
        prompt, target = _format_sft_pair(it)
        p_ids = tokenizer.encode(prompt, add_special_tokens=True)
        t_ids = tokenizer.encode(target, add_special_tokens=False)
        if eos_id is not None:
            t_ids = t_ids + [int(eos_id)]

        full_ids = (p_ids + t_ids)[:max_seq_length]
        prompt_len = min(len(p_ids), len(full_ids))
        labels = [-100] * prompt_len + full_ids[prompt_len:]
        if any(lbl != -100 for lbl in labels):
            samples.append({"input_ids": full_ids, "labels": labels})
    return samples


def _train_sft_loop(
    model: Any,
    samples: list[dict[str, list[int]]],
    pad_token_id: int,
    lr: float,
    epochs: int,
    batch_size: int,
    grad_accum_steps: int,
    seed: int,
    label: str,
) -> dict[str, Any]:
    import torch

    trainable = [p for p in model.parameters() if p.requires_grad]
    n_trainable = sum(p.numel() for p in trainable)
    if n_trainable == 0:
        raise RuntimeError(f"No trainable parameters found for {label}.")

    optimizer = torch.optim.AdamW(trainable, lr=lr, weight_decay=0.0)
    rng = random.Random(seed)
    prev_use_cache = getattr(model.config, "use_cache", True)
    if hasattr(model.config, "use_cache"):
        model.config.use_cache = False
    if hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable()
    if hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()

    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

    model.train()
    t0 = time.perf_counter()
    losses: list[float] = []
    global_steps = 0

    try:
        for ep in range(epochs):
            order = list(range(len(samples)))
            rng.shuffle(order)
            optimizer.zero_grad(set_to_none=True)
            ep_losses: list[float] = []

            for step_i, b_start in enumerate(range(0, len(order), batch_size)):
                batch_samples = [samples[idx] for idx in order[b_start : b_start + batch_size]]
                max_len = max(len(s["input_ids"]) for s in batch_samples)

                input_ids_rows = []
                attn_rows = []
                label_rows = []
                for s in batch_samples:
                    pad_n = max_len - len(s["input_ids"])
                    input_ids_rows.append(s["input_ids"] + [pad_token_id] * pad_n)
                    attn_rows.append([1] * len(s["input_ids"]) + [0] * pad_n)
                    label_rows.append(s["labels"] + [-100] * pad_n)

                device = next(model.parameters()).device
                inp_t = torch.tensor(input_ids_rows, dtype=torch.long, device=device)
                att_t = torch.tensor(attn_rows, dtype=torch.long, device=device)
                lbl_t = torch.tensor(label_rows, dtype=torch.long, device=device)

                out = model(input_ids=inp_t, attention_mask=att_t, labels=lbl_t)
                loss = out.loss / grad_accum_steps
                loss.backward()
                ep_losses.append(float(out.loss.detach().cpu().item()))

                is_last = (b_start + batch_size) >= len(order)
                if ((step_i + 1) % grad_accum_steps == 0) or is_last:
                    torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                    optimizer.step()
                    optimizer.zero_grad(set_to_none=True)
                    global_steps += 1

            mean_ep = sum(ep_losses) / max(len(ep_losses), 1)
            losses.append(mean_ep)
            print(
                f"  [{label}] epoch {ep + 1}/{epochs} | mean_loss={mean_ep:.4f} | steps={global_steps}",
                flush=True,
            )
    finally:
        model.eval()
        if hasattr(model, "gradient_checkpointing_disable"):
            model.gradient_checkpointing_disable()
        if hasattr(model.config, "use_cache"):
            model.config.use_cache = prev_use_cache

    elapsed = time.perf_counter() - t0
    peak_vram = (
        round(torch.cuda.max_memory_allocated() / (1024**3), 3)
        if torch.cuda.is_available()
        else 0.0
    )
    return {
        "trainable_params": int(n_trainable),
        "epochs": epochs,
        "optimizer_steps": global_steps,
        "epoch_losses": [round(x, 5) for x in losses],
        "final_loss": round(losses[-1], 5) if losses else None,
        "train_elapsed_s": round(elapsed, 2),
        "train_peak_vram_gb": peak_vram,
    }


def _set_mlp_down_proj(layer: Any, new_module: Any) -> None:
    mlp = getattr(layer, "mlp", None)
    for name in ("down_proj", "c_proj", "fc2", "dense_4h_to_h", "w2"):
        if getattr(mlp, name, None) is not None:
            setattr(mlp, name, new_module)
            return
    raise RuntimeError("Could not set MLP down_proj module on layer.")


def _run_gd_dry(
    cfg: ExperimentConfig,
    wse_cfg: WSEConfig,
    gd_cfg: GDBaselineConfig,
    wse_dir: Path,
) -> Path:
    """Populate synthetic sparse_gd and lora_sft held-out arms for local dry-run verification."""
    manifest_path = wse_dir / "wse_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    _, _, _, test_items = load_disjoint_wse_splits(cfg, wse_cfg, dry_run=True)
    mmlu_items, _, _ = load_tr_mmlu(cfg.tr_mmlu, cfg.seed, dry_run=True)

    def _write_dry_arm(arm: str, gsm_boost: float, mmlu_shift: float, trunc_mult: float) -> None:
        g_path = wse_dir / "gsm8k_tr" / f"{arm}.jsonl"
        g_path.parent.mkdir(parents=True, exist_ok=True)
        with g_path.open("w", encoding="utf-8") as fg:
            for idx, it in enumerate(test_items):
                irng = random.Random(cfg.seed + 5000 + idx * 131)
                ease = irng.uniform(0.15, 0.55)
                crng = random.Random(cfg.seed + 5000 + idx * 131 + hash(arm) % 10000)
                p_ok = min(0.97, max(0.05, ease + 0.22 + gsm_boost))
                ok = crng.random() < p_ok
                trunc = (not ok) and (crng.random() < 0.14 * trunc_mult)
                looped = trunc and (crng.random() < 0.6)
                rec = {
                    "item_id": it.item_id,
                    "reference_number": it.reference_number,
                    "predicted_number": it.reference_number if ok else (None if trunc else it.reference_number + 4),
                    "parse_mode": "strict" if not trunc else "none",
                    "correct": ok,
                    "gen_tokens": 320 if trunc else crng.randint(45, 145),
                    "truncated": trunc,
                    "loop_detected": looped,
                }
                fg.write(json.dumps(rec, ensure_ascii=False) + "\n")

        m_path = wse_dir / "tr_mmlu" / f"{arm}.jsonl"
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
                    "confidence": 0.77 if ok else 0.54,
                    "nll": 0.26 if ok else 1.42,
                    "brier": 0.09 if ok else 0.66,
                }
                fm.write(json.dumps(rec, ensure_ascii=False) + "\n")

    _write_dry_arm("sparse_gd", gsm_boost=0.17, mmlu_shift=-0.012, trunc_mult=0.30)
    _write_dry_arm("lora_sft", gsm_boost=0.23, mmlu_shift=-0.030, trunc_mult=0.20)

    sel = manifest.get("selected_edit", {})
    manifest["gd_baselines"] = {
        "config": asdict(gd_cfg),
        "sparse_gd": {
            "layers": sel.get("layers", []),
            "trainable_params": sel.get("modified_params", 1048576),
            "trainable_fraction_pct": sel.get("modified_fraction_pct", 0.011651),
            "patch_l2_norm": 4.18,
            "final_loss": 0.612,
            "train_elapsed_s": 0.2,
            "train_peak_vram_gb": 22.4,
        },
        "lora_sft": {
            "lora_r": gd_cfg.lora_r,
            "trainable_params": 41_943_040,
            "trainable_fraction_pct": 0.466034,
            "final_loss": 0.448,
            "train_elapsed_s": 0.3,
            "train_peak_vram_gb": 24.8,
        },
    }
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return manifest_path


def run_gd_baselines(
    cfg: ExperimentConfig,
    wse_cfg: WSEConfig,
    gd_cfg: GDBaselineConfig,
    wse_dir: str | Path,
    run_sparse_gd: bool = True,
    run_lora_sft: bool = True,
    dry_run: bool = False,
) -> Path:
    """Train & evaluate (1) Masked Sparse GD on exact WSE columns and (2) Standard BF16 LoRA."""
    root = Path(wse_dir)
    manifest_path = root / "wse_manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(
            f"Run scripts/run_wse.py first so selected layers/columns exist in {manifest_path}."
        )

    if dry_run:
        return _run_gd_dry(cfg, wse_cfg, gd_cfg, root)

    import torch

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    selected_edit = manifest["selected_edit"]
    columns_by_layer = {int(k): list(v) for k, v in selected_edit["columns_by_layer"].items()}

    dev_items, _, _, test_items = load_disjoint_wse_splits(cfg, wse_cfg, dry_run=False)
    train_items = load_disjoint_gd_train_split(cfg, wse_cfg, gd_cfg, dry_run=False)
    mmlu_items, mmlu_dev, _ = load_tr_mmlu(cfg.tr_mmlu, cfg.seed, dry_run=False)

    gd_summary: dict[str, Any] = dict(manifest.get("gd_baselines", {}))
    gd_summary["config"] = asdict(gd_cfg)

    # --- ARM 4: Masked Sparse Gradient Descent on EXACT SAME (layers, columns) as WSE ---
    if run_sparse_gd:
        print(
            f"[GD 1/2] Training Masked Sparse GD on exact WSE columns "
            f"(layers={sorted(columns_by_layer)}, n_train={len(train_items)})...",
            flush=True,
        )
        model, tokenizer, model_meta = _load_hf_model_and_tokenizer(cfg, precision="bf16")
        total_params = sum(p.numel() for p in model.parameters())
        for p in model.parameters():
            p.requires_grad_(False)

        layers = find_transformer_layers(model)
        wrappers: dict[int, Any] = {}
        for l_idx, cols in columns_by_layer.items():
            base_proj = find_mlp_down_proj(layers[l_idx])
            wrapped = make_sparse_column_delta_wrapper(base_proj, cols)
            _set_mlp_down_proj(layers[l_idx], wrapped)
            wrappers[l_idx] = wrapped

        samples = _build_tokenized_sft_samples(train_items, tokenizer, gd_cfg.max_seq_length)
        train_stats = _train_sft_loop(
            model=model,
            samples=samples,
            pad_token_id=int(tokenizer.pad_token_id),
            lr=gd_cfg.sparse_lr,
            epochs=gd_cfg.epochs,
            batch_size=gd_cfg.batch_size,
            grad_accum_steps=gd_cfg.grad_accum_steps,
            seed=gd_cfg.seed,
            label="sparse_gd",
        )

        # Merge trained column deltas into base weights & save compact patch
        backup_slices: dict[int, tuple[list[int], Any]] = {}
        patch_payload: dict[str, Any] = {"columns_by_layer": columns_by_layer, "edited_columns": {}}
        l2_sq = 0.0
        hasher = hashlib.sha256()
        for l_idx, wrapped in wrappers.items():
            cols, orig_cols, l2 = wrapped.merge_into_base()
            backup_slices[l_idx] = (cols, orig_cols)
            l2_sq += l2**2
            _set_mlp_down_proj(layers[l_idx], wrapped.base)
            col_idx_t = torch.tensor(cols, dtype=torch.long, device=wrapped.base.weight.device)
            vals = wrapped.base.weight.data[:, col_idx_t].detach().cpu()
            patch_payload["edited_columns"][l_idx] = {"columns": cols, "values": vals}
            hasher.update(vals.float().numpy().tobytes())

        torch.save(patch_payload, root / "bilge9b_sparse_gd_patch.pt")

        try:
            print("[GD 1/2] Evaluating Masked Sparse GD on held-out GSM8K-TR & TR-MMLU...", flush=True)
            _run_gsm8k_tr_real(
                model,
                tokenizer,
                test_items,
                dev_items,
                gd_cfg.n_eval_shots,
                cfg,
                root / "gsm8k_tr" / "sparse_gd.jsonl",
            )
            _run_tr_mmlu_real(
                model,
                tokenizer,
                model_meta["choice_token_ids"],
                mmlu_items,
                mmlu_dev,
                gd_cfg.n_eval_shots,
                cfg,
                root / "tr_mmlu" / "sparse_gd.jsonl",
            )
        finally:
            restore_weight_edit(model, backup_slices)
            del model, tokenizer
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        gd_summary["sparse_gd"] = {
            **train_stats,
            "layers": sorted(columns_by_layer),
            "trainable_fraction_pct": round(100.0 * train_stats["trainable_params"] / max(total_params, 1), 6),
            "patch_l2_norm": round(math.sqrt(l2_sq), 6),
            "patch_sha256": hasher.hexdigest(),
        }

    # --- ARM 5: Standard BF16 LoRA Fine-Tuning (peft) ---
    if run_lora_sft:
        from peft import LoraConfig, get_peft_model

        print(
            f"[GD 2/2] Training Standard BF16 LoRA (r={gd_cfg.lora_r}, n_train={len(train_items)})...",
            flush=True,
        )
        model, tokenizer, model_meta = _load_hf_model_and_tokenizer(cfg, precision="bf16")
        total_params = sum(p.numel() for p in model.parameters())

        lora_cfg = LoraConfig(
            r=gd_cfg.lora_r,
            lora_alpha=gd_cfg.lora_alpha,
            lora_dropout=gd_cfg.lora_dropout,
            bias="none",
            task_type="CAUSAL_LM",
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        )
        peft_model = get_peft_model(model, lora_cfg)
        samples = _build_tokenized_sft_samples(train_items, tokenizer, gd_cfg.max_seq_length)
        train_stats = _train_sft_loop(
            model=peft_model,
            samples=samples,
            pad_token_id=int(tokenizer.pad_token_id),
            lr=gd_cfg.lora_lr,
            epochs=gd_cfg.epochs,
            batch_size=gd_cfg.batch_size,
            grad_accum_steps=gd_cfg.grad_accum_steps,
            seed=gd_cfg.seed + 1,
            label="lora_sft",
        )

        adapter_dir = root / "bilge9b_lora_adapter"
        peft_model.save_pretrained(adapter_dir)

        try:
            print("[GD 2/2] Evaluating Standard LoRA on held-out GSM8K-TR & TR-MMLU...", flush=True)
            _run_gsm8k_tr_real(
                peft_model,
                tokenizer,
                test_items,
                dev_items,
                gd_cfg.n_eval_shots,
                cfg,
                root / "gsm8k_tr" / "lora_sft.jsonl",
            )
            _run_tr_mmlu_real(
                peft_model,
                tokenizer,
                model_meta["choice_token_ids"],
                mmlu_items,
                mmlu_dev,
                gd_cfg.n_eval_shots,
                cfg,
                root / "tr_mmlu" / "lora_sft.jsonl",
            )
        finally:
            del peft_model, model, tokenizer
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        gd_summary["lora_sft"] = {
            **train_stats,
            "lora_r": gd_cfg.lora_r,
            "lora_alpha": gd_cfg.lora_alpha,
            "trainable_fraction_pct": round(100.0 * train_stats["trainable_params"] / max(total_params, 1), 6),
            "adapter_dir": str(adapter_dir.relative_to(root)),
        }

    manifest["gd_baselines"] = gd_summary
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return manifest_path
