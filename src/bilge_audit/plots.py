from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

PRECISION_ORDER = ("bf16", "int8", "nf4")
PRECISION_LABELS = {"bf16": "BF16 (16-bit)", "int8": "INT8 (8-bit)", "nf4": "NF4 (4-bit)"}
SHOT_COLORS = {0: "#5B8FF9", 5: "#0F4C81"}


def _style_axes(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.set_axisbelow(True)


def generate_all_plots(analysis: dict[str, Any], figures_dir: str | Path) -> list[Path]:
    out_dir = Path(figures_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    created: list[Path] = []

    summaries = analysis.get("condition_summaries", {})
    comparisons = analysis.get("paired_comparisons", {})

    # 1. Precision x Few-Shot Accuracy Grid (TR-MMLU & GSM8K-TR side by side)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), dpi=200)
    bench_meta = [
        ("tr_mmlu", "TR-MMLU (Log-Olasılık Doğruluğu)"),
        ("gsm8k_tr", "GSM8K-TR (Üretken Matematik Doğruluğu)"),
    ]
    for ax, (bench, title) in zip(axes, bench_meta):
        b_sum = summaries.get(bench, {})
        x = np.arange(len(PRECISION_ORDER))
        width = 0.34
        for offset_i, shots in enumerate((0, 5)):
            means, err_lo, err_hi = [], [], []
            for prec in PRECISION_ORDER:
                rec = b_sum.get(f"{prec}_{shots}shot")
                if rec:
                    m = rec["accuracy"] * 100.0
                    means.append(m)
                    err_lo.append(max(0.0, m - rec["ci_low"] * 100.0))
                    err_hi.append(max(0.0, rec["ci_high"] * 100.0 - m))
                else:
                    means.append(0.0)
                    err_lo.append(0.0)
                    err_hi.append(0.0)
            pos = x + (-width / 2 if offset_i == 0 else width / 2)
            bars = ax.bar(
                pos,
                means,
                width=width,
                yerr=[err_lo, err_hi],
                capsize=4,
                label=f"{shots}-shot",
                color=SHOT_COLORS[shots],
                edgecolor="white",
            )
            for b, m in zip(bars, means):
                if m > 0:
                    ax.text(
                        b.get_x() + b.get_width() / 2,
                        m + 1.8,
                        f"{m:.1f}%",
                        ha="center",
                        va="bottom",
                        fontsize=8.5,
                        fontweight="bold",
                    )
        ax.set_xticks(x)
        ax.set_xticklabels([PRECISION_LABELS[p] for p in PRECISION_ORDER], fontsize=9.5)
        ax.set_ylim(0, 105)
        ax.set_ylabel("Doğruluk (%) ± %95 Bootstrap GA")
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.legend(frameon=False)
        _style_axes(ax)

    fig.suptitle("Bilge-9B-base: Nicemleme × Few-Shot Etkisi", fontsize=13, fontweight="bold", y=1.02)
    fig.tight_layout()
    p1 = out_dir / "fig1_precision_fewshot_accuracy.png"
    fig.savefig(p1, bbox_inches="tight")
    plt.close(fig)
    created.append(p1)

    # 2. Paired Delta Forest Plot (Few-shot gain vs Quantization drop)
    delta_specs = [
        ("tr_mmlu::fewshot_gain_bf16", "TR-MMLU: 5-shot − 0-shot (BF16)"),
        ("tr_mmlu::int8_vs_bf16_5shot", "TR-MMLU: INT8 − BF16 (5-shot)"),
        ("tr_mmlu::nf4_vs_bf16_5shot", "TR-MMLU: NF4 − BF16 (5-shot)"),
        ("gsm8k_tr::fewshot_gain_bf16", "GSM8K-TR: 5-shot − 0-shot (BF16)"),
        ("gsm8k_tr::int8_vs_bf16_5shot", "GSM8K-TR: INT8 − BF16 (5-shot)"),
        ("gsm8k_tr::nf4_vs_bf16_5shot", "GSM8K-TR: NF4 − BF16 (5-shot)"),
    ]
    present = [(k, lbl) for k, lbl in delta_specs if k in comparisons]
    if present:
        fig, ax = plt.subplots(figsize=(9.5, 4.6), dpi=200)
        y = np.arange(len(present))[::-1]
        ax.axvline(0.0, color="#333333", linewidth=1.1, linestyle="--")
        ax.axvspan(-1.5, 1.5, color="#E8F5E9", alpha=0.6, label="H3 Eşdeğerlik Bandı (±1.5 yp)")
        for yi, (key, lbl) in zip(y, present):
            c = comparisons[key]
            d = c["delta"] * 100.0
            lo = c["ci_low"] * 100.0
            hi = c["ci_high"] * 100.0
            color = "#2E7D32" if d >= 0 else "#C62828"
            ax.errorbar(
                d,
                yi,
                xerr=[[max(0.0, d - lo)], [max(0.0, hi - d)]],
                fmt="o",
                color=color,
                capsize=4,
                markersize=7,
                linewidth=2,
            )
            ax.text(hi + 0.6, yi, f"{d:+.2f} yp", va="center", fontsize=8.5)
        ax.set_yticks(y)
        ax.set_yticklabels([lbl for _, lbl in present], fontsize=9.5)
        ax.set_xlabel("Eşleştirilmiş Doğruluk Farkı (Yüzde Puan, %95 Bootstrap GA)")
        ax.set_title("Bağlam Kazancı vs. Nicemleme Kaybı (Eşleştirilmiş Farklar)", fontsize=11.5, fontweight="bold")
        ax.legend(frameon=False, loc="lower right")
        _style_axes(ax)
        fig.tight_layout()
        p2 = out_dir / "fig2_paired_deltas_forest.png"
        fig.savefig(p2, bbox_inches="tight")
        plt.close(fig)
        created.append(p2)

    # 3. Accuracy vs Peak VRAM Pareto Frontier (5-shot)
    fig, ax = plt.subplots(figsize=(8.2, 4.8), dpi=200)
    markers = {"tr_mmlu": "o", "gsm8k_tr": "s"}
    colors = {"tr_mmlu": "#0F4C81", "gsm8k_tr": "#D95F02"}
    labels_b = {"tr_mmlu": "TR-MMLU (5-shot)", "gsm8k_tr": "GSM8K-TR (5-shot)"}
    for bench in ("tr_mmlu", "gsm8k_tr"):
        pts_v, pts_a, pts_name = [], [], []
        for prec in PRECISION_ORDER:
            rec = summaries.get(bench, {}).get(f"{prec}_5shot")
            if rec:
                pts_v.append(rec.get("peak_vram_gb", 0.0))
                pts_a.append(rec["accuracy"] * 100.0)
                pts_name.append(prec.upper())
        if pts_v:
            ax.plot(
                pts_v,
                pts_a,
                marker=markers[bench],
                color=colors[bench],
                linewidth=2,
                markersize=8,
                label=labels_b[bench],
            )
            for v, a, nm in zip(pts_v, pts_a, pts_name):
                ax.annotate(
                    nm,
                    (v, a),
                    textcoords="offset points",
                    xytext=(6, 6),
                    fontsize=8.5,
                    fontweight="bold",
                )
    ax.set_xlabel("Pik GPU VRAM Kullanımı (GB)")
    ax.set_ylabel("5-Shot Doğruluk (%)")
    ax.set_title("Doğruluk – VRAM Verimlilik Sınırı (Bilge-9B-base)", fontsize=11.5, fontweight="bold")
    ax.legend(frameon=False)
    _style_axes(ax)
    fig.tight_layout()
    p3 = out_dir / "fig3_vram_accuracy_pareto.png"
    fig.savefig(p3, bbox_inches="tight")
    plt.close(fig)
    created.append(p3)

    # 4. Hidden Degradation Diagnostics (ECE on TR-MMLU + Truncation/Loop on GSM8K-TR)
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4), dpi=200)
    x = np.arange(len(PRECISION_ORDER))

    # Left: ECE (5-shot)
    ece_vals = [
        summaries.get("tr_mmlu", {}).get(f"{p}_5shot", {}).get("ece", 0.0) * 100.0
        for p in PRECISION_ORDER
    ]
    axes[0].bar(x, ece_vals, color=["#2B5B84", "#4A90E2", "#D9534F"], width=0.52)
    for xi, v in zip(x, ece_vals):
        axes[0].text(xi, v + 0.3, f"{v:.2f}%", ha="center", va="bottom", fontsize=9, fontweight="bold")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels([p.upper() for p in PRECISION_ORDER])
    axes[0].set_ylabel("ECE (%, düşük daha iyi)")
    axes[0].set_title("TR-MMLU Kalibrasyon Hatası (5-shot)", fontsize=10.5, fontweight="bold")
    _style_axes(axes[0])

    # Right: Truncation & Loop Rate on GSM8K-TR (5-shot)
    trunc_vals = [
        summaries.get("gsm8k_tr", {}).get(f"{p}_5shot", {}).get("truncation_rate", 0.0) * 100.0
        for p in PRECISION_ORDER
    ]
    loop_vals = [
        summaries.get("gsm8k_tr", {}).get(f"{p}_5shot", {}).get("loop_rate", 0.0) * 100.0
        for p in PRECISION_ORDER
    ]
    w = 0.34
    axes[1].bar(x - w / 2, trunc_vals, width=w, label="Kesilme (Truncated)", color="#F39C12")
    axes[1].bar(x + w / 2, loop_vals, width=w, label="Tekrar Döngüsü (Loop)", color="#C0392B")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels([p.upper() for p in PRECISION_ORDER])
    axes[1].set_ylabel("Oran (%, düşük daha iyi)")
    axes[1].set_title("GSM8K-TR Üretim Bozulmaları (5-shot)", fontsize=10.5, fontweight="bold")
    axes[1].legend(frameon=False)
    _style_axes(axes[1])

    fig.suptitle("H4 Tanı Analizi: Üst-1 Doğruluk Dışındaki Bozulmalar", fontsize=12.5, fontweight="bold", y=1.02)
    fig.tight_layout()
    p4 = out_dir / "fig4_hidden_degradation.png"
    fig.savefig(p4, bbox_inches="tight")
    plt.close(fig)
    created.append(p4)

    return created
