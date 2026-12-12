from __future__ import annotations

import gc
import json
import math
import platform
import random
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .config import ExperimentConfig
from .datasets_tr import (
    CHOICE_LETTERS,
    GSM8KItem,
    MMLUItem,
    load_gsm8k_tr,
    load_tr_mmlu,
)
from .parser import detect_repetition_loop, extract_gsm8k_answer, numbers_match
from .prompts import build_gsm8k_tr_prompt, build_tr_mmlu_prompt


def _load_completed_ids(jsonl_path: Path) -> set[str]:
    if not jsonl_path.exists():
        return set()
    done: set[str] = set()
    with jsonl_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
                if "item_id" in rec:
                    done.add(str(rec["item_id"]))
            except json.JSONDecodeError:
                continue
    return done


def _truncate_at_stop_strings(text: str, stop_strings: tuple[str, ...]) -> tuple[str, bool]:
    earliest = len(text)
    hit = False
    for stop in stop_strings:
        idx = text.find(stop)
        if idx != -1 and idx < earliest:
            earliest = idx
            hit = True
    return text[:earliest], hit


def _softmax(vals: list[float]) -> list[float]:
    m = max(vals)
    exps = [math.exp(v - m) for v in vals]
    s = sum(exps)
    return [e / s for e in exps]


def _resolve_choice_token_ids(tokenizer: Any) -> dict[str, int]:
    """Resolve canonical single-token IDs for A/B/C/D immediately following `Cevap:`."""
    mapping: dict[str, int] = {}
    for letter in CHOICE_LETTERS:
        # Prefer leading-space token (" A") because prompt ends with "Cevap:" without trailing space
        for candidate in (f" {letter}", letter):
            ids = tokenizer.encode(candidate, add_special_tokens=False)
            if len(ids) == 1:
                mapping[letter] = int(ids[0])
                break
        if letter not in mapping:
            # Fallback to last sub-token if tokenizer splits unexpectedly
            ids = tokenizer.encode(f" {letter}", add_special_tokens=False)
            mapping[letter] = int(ids[-1])
    return mapping


def _collect_env_metadata() -> dict[str, Any]:
    meta: dict[str, Any] = {
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
    }
    try:
        import torch

        meta["torch_version"] = torch.__version__
        meta["cuda_available"] = torch.cuda.is_available()
        if torch.cuda.is_available():
            meta["gpu_name"] = torch.cuda.get_device_name(0)
            meta["gpu_total_vram_gb"] = round(
                torch.cuda.get_device_properties(0).total_memory / (1024**3), 2
            )
            meta["cuda_version"] = torch.version.cuda
    except ImportError:
        meta["torch_version"] = None
        meta["cuda_available"] = False

    for pkg in ("transformers", "bitsandbytes", "accelerate", "datasets"):
        try:
            mod = __import__(pkg)
            meta[f"{pkg}_version"] = getattr(mod, "__version__", "unknown")
        except ImportError:
            meta[f"{pkg}_version"] = None
    return meta


def _load_hf_model_and_tokenizer(cfg: ExperimentConfig, precision: str) -> tuple[Any, Any, dict[str, Any]]:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    t0 = time.perf_counter()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

    tokenizer = AutoTokenizer.from_pretrained(
        cfg.model.repo_id,
        revision=cfg.model.revision,
        trust_remote_code=cfg.model.trust_remote_code,
    )
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    load_kwargs: dict[str, Any] = {
        "revision": cfg.model.revision,
        "trust_remote_code": cfg.model.trust_remote_code,
        "device_map": "auto",
    }

    if precision == "bf16":
        load_kwargs["dtype"] = torch.bfloat16
    elif precision == "int8":
        load_kwargs["quantization_config"] = BitsAndBytesConfig(load_in_8bit=True)
    elif precision == "nf4":
        load_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
        )
    else:
        raise ValueError(f"Unsupported precision: {precision}")

    model = AutoModelForCausalLM.from_pretrained(cfg.model.repo_id, **load_kwargs)
    model.eval()

    load_time_s = time.perf_counter() - t0
    peak_vram_gb = (
        round(torch.cuda.max_memory_allocated() / (1024**3), 3)
        if torch.cuda.is_available()
        else 0.0
    )

    model_meta = {
        "repo_id": cfg.model.repo_id,
        "revision": cfg.model.revision,
        "precision": precision,
        "load_time_s": round(load_time_s, 3),
        "load_peak_vram_gb": peak_vram_gb,
        "choice_token_ids": _resolve_choice_token_ids(tokenizer),
        "model_commit_hash": getattr(model.config, "_commit_hash", None),
    }
    return model, tokenizer, model_meta


def _run_tr_mmlu_real(
    model: Any,
    tokenizer: Any,
    choice_token_ids: dict[str, int],
    items: list[MMLUItem],
    dev_map: dict[str, list[MMLUItem]],
    n_shots: int,
    cfg: ExperimentConfig,
    out_jsonl: Path,
) -> dict[str, Any]:
    import torch

    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    completed = _load_completed_ids(out_jsonl)
    pending = [it for it in items if it.item_id not in completed]

    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

    choice_id_list = [choice_token_ids[ch] for ch in CHOICE_LETTERS]
    t_start = time.perf_counter()
    total_prompt_tokens = 0
    batch_size = min(cfg.tr_mmlu.batch_size, 2)

    with out_jsonl.open("a", encoding="utf-8") as fout:
        for i in range(0, len(pending), batch_size):
            batch = pending[i : i + batch_size]
            prompts = [
                build_tr_mmlu_prompt(it, dev_map.get(it.subject, []), n_shots) for it in batch
            ]
            enc = tokenizer(
                prompts,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=cfg.tr_mmlu.max_seq_length,
            )
            enc = {k: v.to(model.device) for k, v in enc.items()}

            t_b0 = time.perf_counter()
            with torch.inference_mode():
                # Compute lm_head logits ONLY for the final token (avoids ~2.4 GB [B, L, V] OOM)
                try:
                    out = model(**enc, use_cache=False, logits_to_keep=1)
                except TypeError:
                    out = model(**enc, use_cache=False)
                last_logits = out.logits[:, -1, :]
                choice_logits = last_logits[:, choice_id_list].float().cpu().tolist()
                del out, last_logits
            dt_batch = time.perf_counter() - t_b0

            attn_lens = enc["attention_mask"].sum(dim=1).cpu().tolist()
            del enc
            total_prompt_tokens += int(sum(attn_lens))

            for it, logits_4, p_len in zip(batch, choice_logits, attn_lens):
                probs = _softmax(logits_4)
                pred_idx = int(max(range(4), key=lambda k: probs[k]))
                gold_prob = max(probs[it.answer_idx], 1e-12)
                nll = -math.log(gold_prob)
                brier = sum((probs[k] - (1.0 if k == it.answer_idx else 0.0)) ** 2 for k in range(4))

                rec = {
                    "item_id": it.item_id,
                    "subject": it.subject,
                    "gold_idx": it.answer_idx,
                    "pred_idx": pred_idx,
                    "correct": pred_idx == it.answer_idx,
                    "confidence": round(max(probs), 6),
                    "probs": [round(p, 6) for p in probs],
                    "logits": [round(x, 4) for x in logits_4],
                    "nll": round(nll, 6),
                    "brier": round(brier, 6),
                    "prompt_tokens": int(p_len),
                    "latency_s": round(dt_batch / len(batch), 4),
                }
                fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
            fout.flush()

    elapsed_s = time.perf_counter() - t_start
    peak_vram_gb = (
        round(torch.cuda.max_memory_allocated() / (1024**3), 3)
        if torch.cuda.is_available()
        else 0.0
    )
    return {
        "n_total": len(items),
        "n_newly_evaluated": len(pending),
        "elapsed_s": round(elapsed_s, 3),
        "prompt_tokens_processed": total_prompt_tokens,
        "peak_vram_gb": peak_vram_gb,
    }


def _run_gsm8k_tr_real(
    model: Any,
    tokenizer: Any,
    items: list[GSM8KItem],
    dev_items: list[GSM8KItem],
    n_shots: int,
    cfg: ExperimentConfig,
    out_jsonl: Path,
) -> dict[str, Any]:
    import torch

    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    completed = _load_completed_ids(out_jsonl)
    pending = [it for it in items if it.item_id not in completed]

    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

    t_start = time.perf_counter()
    total_gen_tokens = 0
    batch_size = cfg.gsm8k_tr.batch_size
    max_new_tokens = cfg.gsm8k_tr.max_new_tokens

    with out_jsonl.open("a", encoding="utf-8") as fout:
        for i in range(0, len(pending), batch_size):
            batch = pending[i : i + batch_size]
            prompts = [build_gsm8k_tr_prompt(it, dev_items, n_shots) for it in batch]
            enc = tokenizer(
                prompts,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=2048,
            )
            enc = {k: v.to(model.device) for k, v in enc.items()}
            input_len = enc["input_ids"].shape[1]

            t_b0 = time.perf_counter()
            with torch.inference_mode():
                gen_out = model.generate(
                    **enc,
                    max_new_tokens=max_new_tokens,
                    do_sample=False,
                    repetition_penalty=1.0,
                    temperature=None,
                    top_p=None,
                    pad_token_id=tokenizer.pad_token_id,
                    eos_token_id=tokenizer.eos_token_id,
                )
            dt_batch = time.perf_counter() - t_b0

            gen_tokens = gen_out[:, input_len:].cpu()
            del enc, gen_out
            for it, tok_row in zip(batch, gen_tokens):
                # Count non-pad tokens generated
                non_pad = tok_row[tok_row != tokenizer.pad_token_id]
                n_gen = int(non_pad.numel())
                total_gen_tokens += n_gen

                raw_text = tokenizer.decode(non_pad, skip_special_tokens=True)
                clean_text, hit_stop = _truncate_at_stop_strings(raw_text, cfg.gsm8k_tr.stop_strings)
                parsed = extract_gsm8k_answer(clean_text)
                is_correct = numbers_match(parsed.value, it.reference_number)
                truncated = (n_gen >= max_new_tokens) and (not hit_stop) and (parsed.mode != "strict")
                looped = detect_repetition_loop(clean_text)

                rec = {
                    "item_id": it.item_id,
                    "reference_number": it.reference_number,
                    "predicted_number": parsed.value,
                    "raw_match": parsed.raw_match,
                    "parse_mode": parsed.mode,
                    "correct": is_correct,
                    "gen_tokens": n_gen,
                    "truncated": truncated,
                    "loop_detected": looped,
                    "latency_s": round(dt_batch / len(batch), 4),
                    "raw_generation": clean_text,
                }
                fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
            fout.flush()

    elapsed_s = time.perf_counter() - t_start
    peak_vram_gb = (
        round(torch.cuda.max_memory_allocated() / (1024**3), 3)
        if torch.cuda.is_available()
        else 0.0
    )
    return {
        "n_total": len(items),
        "n_newly_evaluated": len(pending),
        "elapsed_s": round(elapsed_s, 3),
        "total_gen_tokens": total_gen_tokens,
        "tokens_per_sec": round(total_gen_tokens / max(elapsed_s, 1e-6), 2),
        "peak_vram_gb": peak_vram_gb,
    }


def _run_tr_mmlu_dry(
    items: list[MMLUItem],
    precision: str,
    n_shots: int,
    seed: int,
    out_jsonl: Path,
) -> dict[str, Any]:
    """Deterministic synthetic simulator for pipeline verification without GPU."""
    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    completed = _load_completed_ids(out_jsonl)
    pending = [it for it in items if it.item_id not in completed]

    # Realistic synthetic base-model profile (for dry-run verification only)
    prec_penalty = {"bf16": 0.0, "int8": 0.008, "nf4": 0.025}[precision]
    shot_boost = 0.095 if n_shots >= 5 else 0.0
    vram_mock = {"bf16": 19.4, "int8": 11.2, "nf4": 6.8}[precision]

    with out_jsonl.open("a", encoding="utf-8") as fout:
        for idx, it in enumerate(pending):
            # Shared item difficulty + precision noise -> realistic paired correlation
            item_rng = random.Random(seed + idx * 97)
            item_ease = item_rng.uniform(0.35, 0.75)
            cond_rng = random.Random(seed + idx * 97 + hash((precision, n_shots)) % 10000)

            p_correct = min(0.97, max(0.10, item_ease + shot_boost - prec_penalty))
            is_correct = cond_rng.random() < p_correct

            if is_correct:
                pred_idx = it.answer_idx
            else:
                wrong_opts = [k for k in range(4) if k != it.answer_idx]
                pred_idx = cond_rng.choice(wrong_opts)

            # Higher overconfidence under nf4 to exercise ECE diagnostics
            sharpness = 2.6 + (0.45 if precision == "nf4" else 0.0)
            logits = [cond_rng.uniform(-0.4, 0.4) for _ in range(4)]
            logits[pred_idx] += sharpness
            probs = _softmax(logits)
            nll = -math.log(max(probs[it.answer_idx], 1e-12))
            brier = sum((probs[k] - (1.0 if k == it.answer_idx else 0.0)) ** 2 for k in range(4))

            rec = {
                "item_id": it.item_id,
                "subject": it.subject,
                "gold_idx": it.answer_idx,
                "pred_idx": pred_idx,
                "correct": pred_idx == it.answer_idx,
                "confidence": round(max(probs), 6),
                "probs": [round(p, 6) for p in probs],
                "logits": [round(x, 4) for x in logits],
                "nll": round(nll, 6),
                "brier": round(brier, 6),
                "prompt_tokens": 110 + (450 if n_shots >= 5 else 0),
                "latency_s": 0.045 if precision == "bf16" else (0.095 if precision == "int8" else 0.070),
            }
            fout.write(json.dumps(rec, ensure_ascii=False) + "\n")

    return {
        "n_total": len(items),
        "n_newly_evaluated": len(pending),
        "elapsed_s": 0.12,
        "prompt_tokens_processed": len(pending) * (560 if n_shots >= 5 else 110),
        "peak_vram_gb": vram_mock,
    }


def _run_gsm8k_tr_dry(
    items: list[GSM8KItem],
    precision: str,
    n_shots: int,
    seed: int,
    out_jsonl: Path,
) -> dict[str, Any]:
    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    completed = _load_completed_ids(out_jsonl)
    pending = [it for it in items if it.item_id not in completed]

    prec_penalty = {"bf16": 0.0, "int8": 0.015, "nf4": 0.075}[precision]
    shot_boost = 0.22 if n_shots >= 5 else 0.0
    vram_mock = {"bf16": 20.1, "int8": 11.8, "nf4": 7.3}[precision]
    tps_mock = {"bf16": 48.0, "int8": 19.5, "nf4": 31.0}[precision]

    with out_jsonl.open("a", encoding="utf-8") as fout:
        for idx, it in enumerate(pending):
            item_rng = random.Random(seed + 5000 + idx * 131)
            item_ease = item_rng.uniform(0.15, 0.55)
            cond_rng = random.Random(seed + 5000 + idx * 131 + hash((precision, n_shots)) % 10000)

            p_correct = min(0.95, max(0.05, item_ease + shot_boost - prec_penalty))
            is_correct = cond_rng.random() < p_correct
            truncated = (not is_correct) and (cond_rng.random() < (0.24 if precision == "nf4" else 0.07))
            looped = truncated and (cond_rng.random() < 0.65)

            if is_correct:
                pred_val = it.reference_number
                text = f"Adım adım hesaplayalım.\nCevap: {int(pred_val)}"
                parse_mode = "strict"
                n_gen = cond_rng.randint(45, 140)
            elif truncated:
                pred_val = None
                text = "Adım adım hesaplayalım. " + ("Sonuç hesaplanıyor tekrar. " * (15 if looped else 4))
                parse_mode = "none"
                n_gen = 320
            else:
                pred_val = it.reference_number + cond_rng.choice([-10, -2, 3, 7])
                text = f"Hesaplama hatası sonucu bulunan değer: {int(pred_val)}\nCevap: {int(pred_val)}"
                parse_mode = "strict"
                n_gen = cond_rng.randint(60, 180)

            rec = {
                "item_id": it.item_id,
                "reference_number": it.reference_number,
                "predicted_number": pred_val,
                "raw_match": None if pred_val is None else str(int(pred_val)),
                "parse_mode": parse_mode,
                "correct": is_correct,
                "gen_tokens": n_gen,
                "truncated": truncated,
                "loop_detected": looped,
                "latency_s": round(n_gen / tps_mock, 4),
                "raw_generation": text,
            }
            fout.write(json.dumps(rec, ensure_ascii=False) + "\n")

    return {
        "n_total": len(items),
        "n_newly_evaluated": len(pending),
        "elapsed_s": 0.15,
        "total_gen_tokens": len(pending) * 110,
        "tokens_per_sec": tps_mock,
        "peak_vram_gb": vram_mock,
    }


def run_experiment(
    cfg: ExperimentConfig,
    output_dir: str | Path,
    precisions: list[str] | None = None,
    shots: list[int] | None = None,
    benchmarks: list[str] | None = None,
    dry_run: bool = False,
) -> Path:
    """Run the preregistered 3x2 audit (or a subset of conditions) with resume support."""
    out_root = Path(output_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    run_precisions = precisions or list(cfg.conditions.precisions)
    run_shots = shots or list(cfg.conditions.shots)
    run_benchmarks = benchmarks or [
        b
        for b, enabled in (("tr_mmlu", cfg.tr_mmlu.enabled), ("gsm8k_tr", cfg.gsm8k_tr.enabled))
        if enabled
    ]

    manifest_path = out_root / "run_manifest.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    else:
        manifest = {
            "experiment_name": cfg.experiment_name,
            "protocol_version": cfg.protocol_version,
            "config_sha256": cfg.canonical_sha256(),
            "dry_run": dry_run,
            "environment": _collect_env_metadata(),
            "datasets": {},
            "runs": {},
        }

    mmlu_items: list[MMLUItem] = []
    mmlu_dev: dict[str, list[MMLUItem]] = {}
    if "tr_mmlu" in run_benchmarks:
        mmlu_items, mmlu_dev, mmlu_meta = load_tr_mmlu(cfg.tr_mmlu, cfg.seed, dry_run=dry_run)
        manifest["datasets"]["tr_mmlu"] = mmlu_meta

    gsm_items: list[GSM8KItem] = []
    gsm_dev: list[GSM8KItem] = []
    if "gsm8k_tr" in run_benchmarks:
        gsm_items, gsm_dev, gsm_meta = load_gsm8k_tr(cfg.gsm8k_tr, cfg.seed, dry_run=dry_run)
        manifest["datasets"]["gsm8k_tr"] = gsm_meta

    for precision in run_precisions:
        model = tokenizer = None
        model_meta: dict[str, Any] = {"precision": precision, "dry_run": dry_run}
        if not dry_run:
            model, tokenizer, model_meta = _load_hf_model_and_tokenizer(cfg, precision)

        try:
            for n_shots in run_shots:
                cond_key = f"{precision}_{n_shots}shot"

                if "tr_mmlu" in run_benchmarks:
                    out_jsonl = out_root / "tr_mmlu" / f"{cond_key}.jsonl"
                    if dry_run:
                        stats = _run_tr_mmlu_dry(mmlu_items, precision, n_shots, cfg.seed, out_jsonl)
                    else:
                        stats = _run_tr_mmlu_real(
                            model,
                            tokenizer,
                            model_meta["choice_token_ids"],
                            mmlu_items,
                            mmlu_dev,
                            n_shots,
                            cfg,
                            out_jsonl,
                        )
                    manifest["runs"][f"tr_mmlu::{cond_key}"] = {
                        "benchmark": "tr_mmlu",
                        "precision": precision,
                        "shots": n_shots,
                        "output_file": str(out_jsonl.relative_to(out_root)),
                        "model_meta": model_meta,
                        "telemetry": stats,
                    }

                if "gsm8k_tr" in run_benchmarks:
                    out_jsonl = out_root / "gsm8k_tr" / f"{cond_key}.jsonl"
                    if dry_run:
                        stats = _run_gsm8k_tr_dry(gsm_items, precision, n_shots, cfg.seed, out_jsonl)
                    else:
                        stats = _run_gsm8k_tr_real(
                            model,
                            tokenizer,
                            gsm_items,
                            gsm_dev,
                            n_shots,
                            cfg,
                            out_jsonl,
                        )
                    manifest["runs"][f"gsm8k_tr::{cond_key}"] = {
                        "benchmark": "gsm8k_tr",
                        "precision": precision,
                        "shots": n_shots,
                        "output_file": str(out_jsonl.relative_to(out_root)),
                        "model_meta": model_meta,
                        "telemetry": stats,
                    }

                manifest_path.write_text(
                    json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
                )
        finally:
            if model is not None:
                del model
            if tokenizer is not None:
                del tokenizer
            gc.collect()
            try:
                import torch

                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except ImportError:
                pass

    return manifest_path
