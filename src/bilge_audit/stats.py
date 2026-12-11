from __future__ import annotations

import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from .config import ExperimentConfig


def _exact_two_sided_sign_test_p(k: int, n: int) -> float:
    """Exact two-sided binomial p-value for H0: p = 0.5 using log-gamma (overflow-safe)."""
    if n <= 0:
        return 1.0
    k = min(k, n - k)
    log_n_fact = math.lgamma(n + 1)
    n_log2 = n * math.log(2.0)
    tail = 0.0
    for i in range(k + 1):
        log_pmf = log_n_fact - math.lgamma(i + 1) - math.lgamma(n - i + 1) - n_log2
        tail += math.exp(log_pmf)
    return min(1.0, 2.0 * tail)


def _load_jsonl_by_id(path: Path) -> dict[str, dict[str, Any]]:
    records: dict[str, dict[str, Any]] = {}
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            records[str(rec["item_id"])] = rec
    return records


def compute_ece(confidences: np.ndarray, correct: np.ndarray, n_bins: int = 10) -> float:
    """Compute 10-bin Expected Calibration Error (ECE)."""
    if len(confidences) == 0:
        return 0.0
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(confidences)
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        if i == n_bins - 1:
            mask = (confidences >= lo) & (confidences <= hi)
        else:
            mask = (confidences >= lo) & (confidences < hi)
        count = int(mask.sum())
        if count > 0:
            avg_conf = float(confidences[mask].mean())
            avg_acc = float(correct[mask].mean())
            ece += (count / n) * abs(avg_acc - avg_conf)
    return float(ece)


def bootstrap_mean_ci(
    values: np.ndarray,
    n_resamples: int = 10000,
    confidence: float = 0.95,
    seed: int = 20261212,
) -> dict[str, float]:
    n = len(values)
    if n == 0:
        return {"mean": 0.0, "ci_low": 0.0, "ci_high": 0.0}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_resamples, n))
    boot = values[idx].mean(axis=1)
    alpha = (1.0 - confidence) / 2.0
    lo, hi = np.quantile(boot, [alpha, 1.0 - alpha])
    return {
        "mean": float(values.mean()),
        "ci_low": float(lo),
        "ci_high": float(hi),
    }


def paired_mcnemar_and_bootstrap(
    a_correct: np.ndarray,
    b_correct: np.ndarray,
    n_resamples: int = 10000,
    confidence: float = 0.95,
    seed: int = 20261212,
) -> dict[str, Any]:
    """Compare condition A minus condition B on identical paired items."""
    assert len(a_correct) == len(b_correct)
    diff = a_correct.astype(float) - b_correct.astype(float)
    ci = bootstrap_mean_ci(diff, n_resamples=n_resamples, confidence=confidence, seed=seed)

    # Discordant pairs: n10 = A correct & B wrong; n01 = A wrong & B correct
    n10 = int(((a_correct == 1) & (b_correct == 0)).sum())
    n01 = int(((a_correct == 0) & (b_correct == 1)).sum())
    n_disc = n10 + n01
    p_value = 1.0 if n_disc == 0 else _exact_two_sided_sign_test_p(min(n10, n01), n_disc)

    return {
        "n_paired": int(len(diff)),
        "delta": ci["mean"],
        "ci_low": ci["ci_low"],
        "ci_high": ci["ci_high"],
        "n10_a_only": n10,
        "n01_b_only": n01,
        "mcnemar_p": p_value,
    }


def holm_bonferroni(p_values: dict[str, float]) -> dict[str, float]:
    """Apply Holm-Bonferroni step-down adjustment to a named family of p-values."""
    m = len(p_values)
    if m == 0:
        return {}
    sorted_items = sorted(p_values.items(), key=lambda kv: kv[1])
    adjusted: dict[str, float] = {}
    running_max = 0.0
    for rank, (name, p) in enumerate(sorted_items):
        adj = min(1.0, p * (m - rank))
        running_max = max(running_max, adj)
        adjusted[name] = running_max
    return adjusted


def _paired_bootstrap_ece_diff(
    conf_a: np.ndarray,
    corr_a: np.ndarray,
    conf_b: np.ndarray,
    corr_b: np.ndarray,
    n_bins: int,
    n_resamples: int,
    confidence: float,
    seed: int,
) -> dict[str, float]:
    n = len(conf_a)
    point = compute_ece(conf_a, corr_a, n_bins) - compute_ece(conf_b, corr_b, n_bins)
    rng = np.random.default_rng(seed)
    diffs = np.empty(n_resamples, dtype=float)
    for r in range(n_resamples):
        idx = rng.integers(0, n, size=n)
        diffs[r] = compute_ece(conf_a[idx], corr_a[idx], n_bins) - compute_ece(
            conf_b[idx], corr_b[idx], n_bins
        )
    alpha = (1.0 - confidence) / 2.0
    lo, hi = np.quantile(diffs, [alpha, 1.0 - alpha])
    return {"delta_ece": float(point), "ci_low": float(lo), "ci_high": float(hi)}


def _align_records(
    recs_a: dict[str, dict[str, Any]],
    recs_b: dict[str, dict[str, Any]],
) -> tuple[list[str], list[dict[str, Any]], list[dict[str, Any]]]:
    shared = sorted(set(recs_a.keys()) & set(recs_b.keys()))
    return shared, [recs_a[k] for k in shared], [recs_b[k] for k in shared]


def _summarize_tr_mmlu_condition(
    records: dict[str, dict[str, Any]],
    cfg: ExperimentConfig,
    telemetry: dict[str, Any],
) -> dict[str, Any]:
    ordered = [records[k] for k in sorted(records.keys())]
    corr = np.array([1.0 if r["correct"] else 0.0 for r in ordered], dtype=float)
    conf = np.array([float(r["confidence"]) for r in ordered], dtype=float)
    nll = np.array([float(r["nll"]) for r in ordered], dtype=float)
    brier = np.array([float(r["brier"]) for r in ordered], dtype=float)

    acc_ci = bootstrap_mean_ci(
        corr,
        n_resamples=cfg.statistics.bootstrap_resamples,
        confidence=cfg.statistics.confidence_level,
        seed=cfg.seed,
    )

    by_subj: dict[str, list[float]] = defaultdict(list)
    for r in ordered:
        by_subj[str(r["subject"])].append(1.0 if r["correct"] else 0.0)
    subject_acc = {s: float(np.mean(vals)) for s, vals in sorted(by_subj.items())}

    return {
        "n_items": len(ordered),
        "accuracy": acc_ci["mean"],
        "ci_low": acc_ci["ci_low"],
        "ci_high": acc_ci["ci_high"],
        "macro_subject_accuracy": float(np.mean(list(subject_acc.values()))) if subject_acc else 0.0,
        "ece": compute_ece(conf, corr, cfg.statistics.ece_bins),
        "mean_nll": float(nll.mean()) if len(nll) else 0.0,
        "mean_brier": float(brier.mean()) if len(brier) else 0.0,
        "peak_vram_gb": float(telemetry.get("peak_vram_gb", 0.0)),
        "mean_latency_s": float(np.mean([float(r.get("latency_s", 0.0)) for r in ordered])) if ordered else 0.0,
        "subject_accuracy": subject_acc,
    }


def _summarize_gsm8k_condition(
    records: dict[str, dict[str, Any]],
    cfg: ExperimentConfig,
    telemetry: dict[str, Any],
) -> dict[str, Any]:
    ordered = [records[k] for k in sorted(records.keys())]
    corr = np.array([1.0 if r["correct"] else 0.0 for r in ordered], dtype=float)
    trunc = np.array([1.0 if r.get("truncated") else 0.0 for r in ordered], dtype=float)
    looped = np.array([1.0 if r.get("loop_detected") else 0.0 for r in ordered], dtype=float)
    strict = np.array([1.0 if r.get("parse_mode") == "strict" else 0.0 for r in ordered], dtype=float)
    tokens = np.array([float(r.get("gen_tokens", 0)) for r in ordered], dtype=float)

    acc_ci = bootstrap_mean_ci(
        corr,
        n_resamples=cfg.statistics.bootstrap_resamples,
        confidence=cfg.statistics.confidence_level,
        seed=cfg.seed,
    )
    return {
        "n_items": len(ordered),
        "accuracy": acc_ci["mean"],
        "ci_low": acc_ci["ci_low"],
        "ci_high": acc_ci["ci_high"],
        "strict_parse_rate": float(strict.mean()) if len(strict) else 0.0,
        "truncation_rate": float(trunc.mean()) if len(trunc) else 0.0,
        "loop_rate": float(looped.mean()) if len(looped) else 0.0,
        "mean_gen_tokens": float(tokens.mean()) if len(tokens) else 0.0,
        "tokens_per_sec": float(telemetry.get("tokens_per_sec", 0.0)),
        "peak_vram_gb": float(telemetry.get("peak_vram_gb", 0.0)),
    }


def analyze_experiment(results_dir: str | Path, cfg: ExperimentConfig) -> dict[str, Any]:
    """Run the full preregistered statistical suite and hypothesis checks (H1-H4)."""
    root = Path(results_dir)
    manifest_path = root / "run_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {}
    runs_meta = manifest.get("runs", {})

    loaded: dict[str, dict[str, dict[str, dict[str, Any]]]] = {"tr_mmlu": {}, "gsm8k_tr": {}}
    summaries: dict[str, dict[str, Any]] = {"tr_mmlu": {}, "gsm8k_tr": {}}

    for bench in ("tr_mmlu", "gsm8k_tr"):
        b_dir = root / bench
        if not b_dir.exists():
            continue
        for jsonl_file in sorted(b_dir.glob("*.jsonl")):
            cond = jsonl_file.stem
            recs = _load_jsonl_by_id(jsonl_file)
            loaded[bench][cond] = recs
            telem = runs_meta.get(f"{bench}::{cond}", {}).get("telemetry", {})
            if bench == "tr_mmlu":
                summaries[bench][cond] = _summarize_tr_mmlu_condition(recs, cfg, telem)
            else:
                summaries[bench][cond] = _summarize_gsm8k_condition(recs, cfg, telem)

    # Primary paired comparisons
    comparisons: dict[str, dict[str, Any]] = {}
    raw_p_values: dict[str, float] = {}
    pair_specs = [
        ("bf16_5shot", "bf16_0shot", "fewshot_gain_bf16"),
        ("int8_5shot", "bf16_5shot", "int8_vs_bf16_5shot"),
        ("nf4_5shot", "bf16_5shot", "nf4_vs_bf16_5shot"),
        ("nf4_0shot", "bf16_0shot", "nf4_vs_bf16_0shot"),
        ("nf4_5shot", "nf4_0shot", "fewshot_gain_nf4"),
    ]

    for bench in ("tr_mmlu", "gsm8k_tr"):
        for cond_a, cond_b, label in pair_specs:
            if cond_a in loaded[bench] and cond_b in loaded[bench]:
                _, ra, rb = _align_records(loaded[bench][cond_a], loaded[bench][cond_b])
                arr_a = np.array([1 if r["correct"] else 0 for r in ra], dtype=int)
                arr_b = np.array([1 if r["correct"] else 0 for r in rb], dtype=int)
                key = f"{bench}::{label}"
                res = paired_mcnemar_and_bootstrap(
                    arr_a,
                    arr_b,
                    n_resamples=cfg.statistics.bootstrap_resamples,
                    confidence=cfg.statistics.confidence_level,
                    seed=cfg.seed,
                )
                comparisons[key] = res
                raw_p_values[key] = res["mcnemar_p"]

    adj_p = holm_bonferroni(raw_p_values)
    for k, p_adj in adj_p.items():
        comparisons[k]["holm_adjusted_p"] = p_adj

    # Evaluate Preregistered Hypotheses H1-H4
    hypotheses: dict[str, Any] = {}
    n_boot = cfg.statistics.bootstrap_resamples
    conf_lvl = cfg.statistics.confidence_level
    alpha_tail = (1.0 - conf_lvl) / 2.0

    # H1: |Acc(bf16, 5-shot) - Acc(bf16, 0-shot)| > |Acc(bf16, 5-shot) - Acc(nf4, 5-shot)|
    h1_results: dict[str, Any] = {}
    for bench in ("tr_mmlu", "gsm8k_tr"):
        need = ("bf16_5shot", "bf16_0shot", "nf4_5shot")
        if all(k in loaded[bench] for k in need):
            shared = sorted(
                set(loaded[bench]["bf16_5shot"])
                & set(loaded[bench]["bf16_0shot"])
                & set(loaded[bench]["nf4_5shot"])
            )
            a5 = np.array([1.0 if loaded[bench]["bf16_5shot"][i]["correct"] else 0.0 for i in shared])
            a0 = np.array([1.0 if loaded[bench]["bf16_0shot"][i]["correct"] else 0.0 for i in shared])
            n5 = np.array([1.0 if loaded[bench]["nf4_5shot"][i]["correct"] else 0.0 for i in shared])
            rng = np.random.default_rng(cfg.seed + 101)
            idx = rng.integers(0, len(shared), size=(n_boot, len(shared)))
            d_fs = np.abs(a5[idx].mean(axis=1) - a0[idx].mean(axis=1))
            d_q = np.abs(a5[idx].mean(axis=1) - n5[idx].mean(axis=1))
            margin = d_fs - d_q
            lo, hi = np.quantile(margin, [alpha_tail, 1.0 - alpha_tail])
            point = float(abs(a5.mean() - a0.mean()) - abs(a5.mean() - n5.mean()))
            h1_results[bench] = {
                "fewshot_abs_delta": float(abs(a5.mean() - a0.mean())),
                "nf4_abs_delta": float(abs(a5.mean() - n5.mean())),
                "diff_of_magnitudes": point,
                "ci_low": float(lo),
                "ci_high": float(hi),
                "supported": bool(lo > 0.0),
            }
    hypotheses["H1_fewshot_gt_nf4"] = h1_results

    # H2: NF4 degradation on GSM8K-TR (5-shot) > NF4 degradation on TR-MMLU (5-shot)
    if (
        "bf16_5shot" in loaded["gsm8k_tr"]
        and "nf4_5shot" in loaded["gsm8k_tr"]
        and "bf16_5shot" in loaded["tr_mmlu"]
        and "nf4_5shot" in loaded["tr_mmlu"]
    ):
        _, g_bf, g_nf = _align_records(loaded["gsm8k_tr"]["bf16_5shot"], loaded["gsm8k_tr"]["nf4_5shot"])
        _, m_bf, m_nf = _align_records(loaded["tr_mmlu"]["bf16_5shot"], loaded["tr_mmlu"]["nf4_5shot"])
        g_drop = np.array([(1.0 if a["correct"] else 0.0) - (1.0 if b["correct"] else 0.0) for a, b in zip(g_bf, g_nf)])
        m_drop = np.array([(1.0 if a["correct"] else 0.0) - (1.0 if b["correct"] else 0.0) for a, b in zip(m_bf, m_nf)])

        rng = np.random.default_rng(cfg.seed + 202)
        g_idx = rng.integers(0, len(g_drop), size=(n_boot, len(g_drop)))
        m_idx = rng.integers(0, len(m_drop), size=(n_boot, len(m_drop)))
        diff_deg = g_drop[g_idx].mean(axis=1) - m_drop[m_idx].mean(axis=1)
        lo, hi = np.quantile(diff_deg, [alpha_tail, 1.0 - alpha_tail])
        hypotheses["H2_gsm8k_degrades_more_than_mmlu"] = {
            "gsm8k_nf4_drop": float(g_drop.mean()),
            "tr_mmlu_nf4_drop": float(m_drop.mean()),
            "degradation_diff": float(g_drop.mean() - m_drop.mean()),
            "ci_low": float(lo),
            "ci_high": float(hi),
            "supported": bool(lo > 0.0),
        }

    # H3: Practical equivalence of int8 vs bf16 on TR-MMLU 5-shot within ±1.5pp
    margin_dec = cfg.statistics.equivalence_margin_pp / 100.0
    if "tr_mmlu::int8_vs_bf16_5shot" in comparisons:
        c = comparisons["tr_mmlu::int8_vs_bf16_5shot"]
        hypotheses["H3_int8_equivalence_tr_mmlu"] = {
            "margin": margin_dec,
            "delta": c["delta"],
            "ci_low": c["ci_low"],
            "ci_high": c["ci_high"],
            "supported": bool(c["ci_low"] >= -margin_dec and c["ci_high"] <= margin_dec),
        }

    # H4: Hidden degradation — ECE increase on TR-MMLU and truncation/loop increase on GSM8K-TR
    h4: dict[str, Any] = {}
    if "nf4_5shot" in loaded["tr_mmlu"] and "bf16_5shot" in loaded["tr_mmlu"]:
        _, r_nf, r_bf = _align_records(loaded["tr_mmlu"]["nf4_5shot"], loaded["tr_mmlu"]["bf16_5shot"])
        ece_res = _paired_bootstrap_ece_diff(
            conf_a=np.array([float(r["confidence"]) for r in r_nf]),
            corr_a=np.array([1.0 if r["correct"] else 0.0 for r in r_nf]),
            conf_b=np.array([float(r["confidence"]) for r in r_bf]),
            corr_b=np.array([1.0 if r["correct"] else 0.0 for r in r_bf]),
            n_bins=cfg.statistics.ece_bins,
            n_resamples=min(n_boot, 2000),  # fast & accurate ECE bootstrap
            confidence=conf_lvl,
            seed=cfg.seed + 404,
        )
        ece_res["supported"] = bool(ece_res["ci_low"] > 0.0)
        h4["tr_mmlu_ece_nf4_minus_bf16"] = ece_res

    if "nf4_5shot" in loaded["gsm8k_tr"] and "bf16_5shot" in loaded["gsm8k_tr"]:
        _, r_nf, r_bf = _align_records(loaded["gsm8k_tr"]["nf4_5shot"], loaded["gsm8k_tr"]["bf16_5shot"])
        nf_deg = np.array([1 if (r.get("truncated") or r.get("loop_detected")) else 0 for r in r_nf])
        bf_deg = np.array([1 if (r.get("truncated") or r.get("loop_detected")) else 0 for r in r_bf])
        deg_cmp = paired_mcnemar_and_bootstrap(
            nf_deg, bf_deg, n_resamples=n_boot, confidence=conf_lvl, seed=cfg.seed + 405
        )
        deg_cmp["supported"] = bool(deg_cmp["delta"] > 0.0 and deg_cmp["mcnemar_p"] < cfg.statistics.alpha)
        h4["gsm8k_trunc_or_loop_nf4_minus_bf16"] = deg_cmp

    hypotheses["H4_hidden_degradation"] = h4

    return {
        "experiment_name": cfg.experiment_name,
        "protocol_version": cfg.protocol_version,
        "dry_run": bool(manifest.get("dry_run", False)),
        "datasets": manifest.get("datasets", {}),
        "environment": manifest.get("environment", {}),
        "condition_summaries": summaries,
        "paired_comparisons": comparisons,
        "hypotheses": hypotheses,
    }
