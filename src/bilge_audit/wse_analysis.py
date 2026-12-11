from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .config import ExperimentConfig
from .stats import (
    _align_records,
    _load_jsonl_by_id,
    bootstrap_mean_ci,
    paired_mcnemar_and_bootstrap,
)


def analyze_wse_results(wse_dir: str | Path, cfg: ExperimentConfig) -> dict[str, Any]:
    """Run paired statistical comparisons for Unedited vs Weight-Space Edited vs Random Control."""
    root = Path(wse_dir)
    manifest = json.loads((root / "wse_manifest.json").read_text(encoding="utf-8"))

    arms = ("unedited", "wse_edited", "wse_random_control")
    loaded: dict[str, dict[str, dict[str, dict[str, Any]]]] = {"gsm8k_tr": {}, "tr_mmlu": {}}
    summaries: dict[str, dict[str, Any]] = {"gsm8k_tr": {}, "tr_mmlu": {}}

    for bench in ("gsm8k_tr", "tr_mmlu"):
        for arm in arms:
            p = root / bench / f"{arm}.jsonl"
            if not p.exists():
                continue
            recs = _load_jsonl_by_id(p)
            loaded[bench][arm] = recs
            ordered = [recs[k] for k in sorted(recs.keys())]
            corr = np.array([1.0 if r["correct"] else 0.0 for r in ordered], dtype=float)
            ci = bootstrap_mean_ci(
                corr,
                n_resamples=cfg.statistics.bootstrap_resamples,
                confidence=cfg.statistics.confidence_level,
                seed=cfg.seed,
            )
            entry: dict[str, Any] = {
                "n": len(ordered),
                "accuracy": ci["mean"],
                "ci_low": ci["ci_low"],
                "ci_high": ci["ci_high"],
            }
            if bench == "gsm8k_tr":
                entry["truncation_rate"] = float(np.mean([1.0 if r.get("truncated") else 0.0 for r in ordered]))
                entry["loop_rate"] = float(np.mean([1.0 if r.get("loop_detected") else 0.0 for r in ordered]))
                entry["strict_parse_rate"] = float(
                    np.mean([1.0 if r.get("parse_mode") == "strict" else 0.0 for r in ordered])
                )
            else:
                entry["mean_nll"] = float(np.mean([float(r.get("nll", 0.0)) for r in ordered]))
            summaries[bench][arm] = entry

    comparisons: dict[str, Any] = {}
    for bench in ("gsm8k_tr", "tr_mmlu"):
        for a, b, label in (
            ("wse_edited", "unedited", "edited_vs_unedited"),
            ("wse_edited", "wse_random_control", "edited_vs_random_control"),
            ("wse_random_control", "unedited", "random_control_vs_unedited"),
        ):
            if a in loaded[bench] and b in loaded[bench]:
                _, ra, rb = _align_records(loaded[bench][a], loaded[bench][b])
                arr_a = np.array([1 if r["correct"] else 0 for r in ra], dtype=int)
                arr_b = np.array([1 if r["correct"] else 0 for r in rb], dtype=int)
                comparisons[f"{bench}::{label}"] = paired_mcnemar_and_bootstrap(
                    arr_a,
                    arr_b,
                    n_resamples=cfg.statistics.bootstrap_resamples,
                    confidence=cfg.statistics.confidence_level,
                    seed=cfg.seed,
                )

    return {
        "experiment": manifest.get("experiment", "bilge9b-weight-space-editing-v1"),
        "dry_run": bool(manifest.get("dry_run", False)),
        "selected_edit": manifest.get("selected_edit", {}),
        "layer_profile": manifest.get("layer_profile", []),
        "val_baseline": manifest.get("val_baseline", {}),
        "val_sweep": manifest.get("val_sweep", []),
        "arm_summaries": summaries,
        "paired_comparisons": comparisons,
    }


def plot_wse_figures(analysis: dict[str, Any], out_dir: str | Path) -> list[Path]:
    fig_dir = Path(out_dir)
    fig_dir.mkdir(parents=True, exist_ok=True)
    created: list[Path] = []

    # 1. Layer-wise Failure Direction Separability (Fisher Score)
    profile = analysis.get("layer_profile", [])
    selected_layers = set(analysis.get("selected_edit", {}).get("layers", []))
    if profile:
        fig, ax = plt.subplots(figsize=(10.5, 4.2), dpi=200)
        xs = [r["layer_idx"] for r in profile]
        ys = [r["fisher_score"] for r in profile]
        colors = ["#C62828" if x in selected_layers else "#5B8FF9" for x in xs]
        ax.bar(xs, ys, color=colors, width=0.72)
        ax.set_xlabel("Transformer Katman İndeksi (mlp.down_proj)")
        ax.set_ylabel("Başarısızlık Ayrışım Skoru (Fisher)")
        ax.set_title(
            "Bilge-9B-base Katman Bazlı Hata/Döngü Ayrışımı (Kırmızı = Cerrahi Düzenlenen Katmanlar)",
            fontsize=11,
            fontweight="bold",
        )
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.grid(axis="y", linestyle="--", alpha=0.35)
        fig.tight_layout()
        p1 = fig_dir / "wse_fig1_layer_separability.png"
        fig.savefig(p1, bbox_inches="tight")
        plt.close(fig)
        created.append(p1)

    # 2. Held-out Comparison: Unedited vs Weight-Space Edited vs Random Control
    summaries = analysis.get("arm_summaries", {})
    arms = ("unedited", "wse_edited", "wse_random_control")
    arm_labels = ["Dokunulmamış\n(Unedited)", "Weight-Space\nEdited", "Rastgele Sütun\nKontrolü"]
    arm_colors = ["#607D8B", "#2E7D32", "#B0BEC5"]

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6), dpi=200)
    for ax, (bench, title) in zip(
        axes,
        [
            ("gsm8k_tr", "GSM8K-TR Held-Out (Hedef Görev)"),
            ("tr_mmlu", "TR-MMLU Held-Out (Yan Etki / Unutma Kontrolü)"),
        ],
    ):
        b_map = summaries.get(bench, {})
        means, elo, ehi = [], [], []
        for arm in arms:
            rec = b_map.get(arm)
            if rec:
                m = rec["accuracy"] * 100.0
                means.append(m)
                elo.append(max(0.0, m - rec["ci_low"] * 100.0))
                ehi.append(max(0.0, rec["ci_high"] * 100.0 - m))
            else:
                means.append(0.0)
                elo.append(0.0)
                ehi.append(0.0)
        x = np.arange(len(arms))
        bars = ax.bar(x, means, yerr=[elo, ehi], capsize=5, color=arm_colors, width=0.55)
        for b, m in zip(bars, means):
            ax.text(
                b.get_x() + b.get_width() / 2,
                m + 2.0,
                f"{m:.1f}%",
                ha="center",
                va="bottom",
                fontsize=9.5,
                fontweight="bold",
            )
        ax.set_xticks(x)
        ax.set_xticklabels(arm_labels, fontsize=9)
        ax.set_ylim(0, 105)
        ax.set_ylabel("Doğruluk (%) ± %95 Bootstrap GA")
        ax.set_title(title, fontsize=10.5, fontweight="bold")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.grid(axis="y", linestyle="--", alpha=0.35)

    edit = analysis.get("selected_edit", {})
    mod_p = edit.get("modified_params", 0)
    mod_pct = edit.get("modified_fraction_pct", 0.0)
    fig.suptitle(
        f"Bilge-9B-base Weight-Space Editing Sonuçları ({mod_p:,} ağırlık = %{mod_pct:.4f}, Eğitim Yok)",
        fontsize=12.5,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    p2 = fig_dir / "wse_fig2_heldout_comparison.png"
    fig.savefig(p2, bbox_inches="tight")
    plt.close(fig)
    created.append(p2)

    return created


def render_wse_markdown_summary(analysis: dict[str, Any], out_path: str | Path) -> Path:
    edit = analysis.get("selected_edit", {})
    sums = analysis.get("arm_summaries", {})
    cmps = analysis.get("paired_comparisons", {})

    def _fmt_arm(bench: str, arm: str) -> str:
        r = sums.get(bench, {}).get(arm)
        if not r:
            return "—"
        return f"{r['accuracy'] * 100:.2f}% [{r['ci_low'] * 100:.2f}%, {r['ci_high'] * 100:.2f}%]"

    def _fmt_cmp(key: str) -> str:
        c = cmps.get(key)
        if not c:
            return "—"
        return (
            f"{c['delta'] * 100:+.2f} yp "
            f"[{c['ci_low'] * 100:+.2f}, {c['ci_high'] * 100:+.2f}] "
            f"(n10={c['n10_a_only']}, n01={c['n01_b_only']}, McNemar p={c['mcnemar_p']:.4g})"
        )

    banner = (
        "> [!WARNING]\n> **DRY-RUN ÇIKTISI:** Sentetik verilerle üretilmiştir.\n\n"
        if analysis.get("dry_run")
        else ""
    )

    md = f"""# Bilge-9B-base Weight-Space Editing Raporu (Eğitimsiz Cerrahi Ağırlık Müdahalesi)

{banner}## 1. Cerrahi Müdahale Özeti
- **Düzenlenen Katmanlar (`mlp.down_proj`):** `{edit.get('layers', [])}`
- **Projeksiyon Katsayısı (`alpha`):** `{edit.get('alpha', '—')}`
- **Değiştirilen Ağırlık Sayısı:** `{edit.get('modified_params', 0):,}` / `{edit.get('total_model_params', 0):,}` (**%{edit.get('modified_fraction_pct', 0.0):.5f}**)
- **Ağırlık Delta L2 Normu:** `{edit.get('patch_l2_norm', 0.0)}`
- **Yama SHA-256:** `{str(edit.get('patch_sha256', '—'))[:16]}…`

## 2. Held-Out Performans Tablosu

| Kol | GSM8K-TR (Hedef Görev) | TR-MMLU (Yan Etki Kontrolü) |
|---|---|---|
| **Dokunulmamış (`unedited`)** | {_fmt_arm('gsm8k_tr', 'unedited')} | {_fmt_arm('tr_mmlu', 'unedited')} |
| **Weight-Space Edited (`wse_edited`)** | {_fmt_arm('gsm8k_tr', 'wse_edited')} | {_fmt_arm('tr_mmlu', 'wse_edited')} |
| **Rastgele Sütun Kontrolü (`wse_random_control`)** | {_fmt_arm('gsm8k_tr', 'wse_random_control')} | {_fmt_arm('tr_mmlu', 'wse_random_control')} |

## 3. Eşleştirilmiş İstatistiksel Karşılaştırmalar

- **GSM8K-TR (`Edited − Unedited`):** {_fmt_cmp('gsm8k_tr::edited_vs_unedited')}
- **GSM8K-TR (`Edited − Random Control`):** {_fmt_cmp('gsm8k_tr::edited_vs_random_control')}
- **TR-MMLU (`Edited − Unedited`, unutma kontrolü):** {_fmt_cmp('tr_mmlu::edited_vs_unedited')}

![Katman Ayrışımı](figures/wse_fig1_layer_separability.png)

![Held-Out Karşılaştırma](figures/wse_fig2_heldout_comparison.png)
"""
    target = Path(out_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(md, encoding="utf-8")
    return target
