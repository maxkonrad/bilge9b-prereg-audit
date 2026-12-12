#!/usr/bin/env python3
"""Render publication-ready figures from verified Colab Pro A100 experimental results."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUT_DIR = Path(__file__).resolve().parents[1] / "docs" / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def _clean_ax(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.set_axisbelow(True)


def make_fig1_inference_trap() -> Path:
    """Compare the +66.2 pp inference config recovery against all 4 weight-modification arms."""
    labels = [
        "Varsayılan Config\n(rep_penalty=1.1)\n[0 ağırlık]",
        "Unedited BF16\n(rep_penalty=1.0)\n[0 ağırlık]",
        "Weight-Space Edit\n(0 GD, 1.05M)\n[%0.0116]",
        "Rastgele Sütun\nKontrolü (1.05M)\n[%0.0116]",
        "Masked Sparse GD\n(Aynı 1.05M)\n[%0.0116]",
        "Standart LoRA\n(r=16, 47.2M)\n[%0.5224]",
    ]
    vals = [0.0, 66.20, 65.20, 66.40, 65.60, 66.80]
    err_lo = [0.0, 66.20 - 62.00, 65.20 - 61.00, 66.40 - 62.20, 65.60 - 61.40, 66.80 - 62.60]
    err_hi = [0.0, 70.40 - 66.20, 69.20 - 65.20, 70.60 - 66.40, 69.80 - 65.60, 70.80 - 66.80]
    colors = ["#D32F2F", "#37474F", "#2E7D32", "#90A4AE", "#1565C0", "#7B1FA2"]

    fig, ax = plt.subplots(figsize=(11.5, 4.9), dpi=220)
    x = np.arange(len(labels))
    bars = ax.bar(x, vals, yerr=[err_lo, err_hi], capsize=4, color=colors, width=0.58, edgecolor="white")

    for i, (b, v) in enumerate(zip(bars, vals)):
        y_txt = v + (err_hi[i] if i > 0 else 0) + 2.2
        txt = "0.0%\n(0/120)" if i == 0 else f"{v:.1f}%"
        ax.text(
            b.get_x() + b.get_width() / 2,
            y_txt,
            txt,
            ha="center",
            va="bottom",
            fontsize=9,
            fontweight="bold",
            color="#B71C1C" if i == 0 else "#222222",
        )

    ax.annotate(
        "+66.2 yp kazanım:\nTek bir inference bayrağı\n(sıfır ağırlık değişimi!)",
        xy=(1.0, 66.2),
        xytext=(0.15, 42.0),
        arrowprops={"arrowstyle": "->", "color": "#B71C1C", "lw": 1.8},
        fontsize=9,
        fontweight="bold",
        color="#B71C1C",
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "#FFEBEE", "edgecolor": "#EF9A9A"},
    )

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.5)
    ax.set_ylim(0, 84)
    ax.set_ylabel("GSM8K-TR 5-Shot Doğruluk (%) ± %95 Bootstrap GA")
    ax.set_title(
        "Bilge-9B-base: Varsayılan Inference Tuzağı vs. Cerrahi Ağırlık Müdahaleleri",
        fontsize=12,
        fontweight="bold",
    )
    _clean_ax(ax)
    fig.tight_layout()
    out = OUT_DIR / "fig1_inference_trap_vs_weight_edits.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def make_fig2_val_mirage() -> Path:
    """Visualize the N=80 validation sweep (+6.25 pp) vs N=500 held-out test reality (-1.00 pp)."""
    # Exact 18-point val sweep from Colab Pro A100 run
    val_baseline = 65.00
    sweep_2l = [67.50, 68.75, 65.00, 67.50, 68.75, 71.25, 67.50, 67.50, 65.00]
    sweep_4l = [70.00, 70.00, 71.25, 67.50, 66.25, 71.25, 67.50, 66.25, 66.25]
    x_labels = [
        "k=64\nα=0.5", "k=64\nα=1.0", "k=64\nα=1.5",
        "k=128\nα=0.5", "k=128\nα=1.0", "k=128\nα=1.5",
        "k=256\nα=0.5", "k=256\nα=1.0", "k=256\nα=1.5",
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.0, 4.8), dpi=220, gridspec_kw={"width_ratios": [1.55, 1.0]})

    # Left: Validation sweep
    x = np.arange(len(x_labels))
    w = 0.36
    ax1.axhline(val_baseline, color="#37474F", linestyle="--", linewidth=1.4, label="Val Baseline (%65.00)")
    ax1.bar(x - w / 2, sweep_2l, width=w, color="#64B5F6", label="2 Katman [30, 27]")
    ax1.bar(x + w / 2, sweep_4l, width=w, color="#1976D2", label="4 Katman [30, 27, 28, 29]")
    ax1.annotate(
        "Seçilen: %71.25\n(+6.25 yp!)",
        xy=(2 + w / 2, 71.25),
        xytext=(3.2, 74.2),
        arrowprops={"arrowstyle": "->", "color": "#C62828", "lw": 1.6},
        fontsize=8.8,
        fontweight="bold",
        color="#C62828",
    )
    ax1.set_xticks(x)
    ax1.set_xticklabels(x_labels, fontsize=8)
    ax1.set_ylim(58, 79.5)
    ax1.set_ylabel("GSM8K-TR Doğruluk (%)")
    ax1.set_title("Ayrık Val Taraması (N=80): 16/18 Ayar Baseline'ı Geçti", fontsize=10.5, fontweight="bold")
    ax1.legend(frameon=True, facecolor="white", edgecolor="#E0E0E0", loc="upper right", fontsize=8.3)
    _clean_ax(ax1)

    # Right: Val delta vs Held-out delta
    comp_labels = ["Val Seti (N=80)\nSeçim Aşaması", "Held-Out Test (N=500)\nKilitleme Sonrası"]
    deltas = [6.25, -1.00]
    err_lo = [0.0, 1.00 - (-3.60) if False else 2.60]  # [-3.60, +1.80] around -1.00 -> lo=2.60, hi=2.80
    err_hi = [0.0, 2.80]
    bar_cols = ["#2E7D32", "#C62828"]

    x2 = np.arange(2)
    ax2.axhline(0.0, color="#222222", linewidth=1.1)
    bars2 = ax2.bar(x2, deltas, width=0.48, color=bar_cols)
    ax2.errorbar(
        [1], [-1.00], yerr=[[2.60], [2.80]], fmt="none", ecolor="#222222", capsize=5, linewidth=1.8
    )
    ax2.text(0, 6.6, "+6.25 yp\n(Seçim Yanlılığı)", ha="center", va="bottom", fontsize=9, fontweight="bold", color="#1B5E20")
    ax2.text(1, -4.2, "-1.00 yp\n(p = 0.568)", ha="center", va="top", fontsize=9, fontweight="bold", color="#B71C1C")
    ax2.set_xticks(x2)
    ax2.set_xticklabels(comp_labels, fontsize=9)
    ax2.set_ylim(-6.5, 9.5)
    ax2.set_ylabel("WSE − Unedited Farkı (Yüzde Puan)")
    ax2.set_title("Held-Out Gerçeklik Kontrolü", fontsize=10.5, fontweight="bold")
    _clean_ax(ax2)

    fig.suptitle(
        "Validation Serabı: N=80 Taramasındaki +6.25 yp Sıçrama N=500 Held-Out Sette Kayboluyor",
        fontsize=12,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    out = OUT_DIR / "fig2_val_mirage_vs_heldout.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def make_fig3_five_arms() -> Path:
    """Plot exact 5-arm held-out GSM8K-TR and TR-MMLU results with 95% bootstrap CIs."""
    arms = [
        "Dokunulmamış\n(0)",
        "Rastgele Sütun\n(%0.0116)",
        "Weight-Space\nEdit (%0.0116)",
        "Masked Sparse\nGD (%0.0116)",
        "BF16 LoRA\n(%0.5224)",
    ]
    colors = ["#546E7A", "#B0BEC5", "#2E7D32", "#1565C0", "#7B1FA2"]

    gsm = [66.20, 66.40, 65.20, 65.60, 66.80]
    gsm_lo = [66.20 - 62.00, 66.40 - 62.20, 65.20 - 61.00, 65.60 - 61.40, 66.80 - 62.60]
    gsm_hi = [70.40 - 66.20, 70.60 - 66.40, 69.20 - 65.20, 69.80 - 65.60, 70.80 - 66.80]

    mmlu = [55.99, 55.79, 55.04, 55.54, 56.39]
    mmlu_lo = [55.99 - 53.83, 55.79 - 53.63, 55.04 - 52.88, 55.54 - 53.38, 56.39 - 54.24]
    mmlu_hi = [58.15 - 55.99, 57.99 - 55.79, 57.19 - 55.04, 57.69 - 55.54, 58.60 - 56.39]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 4.7), dpi=220)
    x = np.arange(len(arms))

    for ax, vals, elo, ehi, title, ylim in (
        (ax1, gsm, gsm_lo, gsm_hi, "GSM8K-TR Held-Out (N=500, Hedef Görev)", (55, 76)),
        (ax2, mmlu, mmlu_lo, mmlu_hi, "TR-MMLU Held-Out (57 Konu, Unutma Kontrolü)", (48, 64)),
    ):
        ax.axhline(vals[0], color="#37474F", linestyle="--", linewidth=1.1, alpha=0.7)
        bars = ax.bar(x, vals, yerr=[elo, ehi], capsize=4, color=colors, width=0.58, edgecolor="white")
        for i, (b, v) in enumerate(zip(bars, vals)):
            ax.text(
                b.get_x() + b.get_width() / 2,
                v + ehi[i] + 0.6,
                f"{v:.2f}%",
                ha="center",
                va="bottom",
                fontsize=8.5,
                fontweight="bold",
            )
        ax.set_xticks(x)
        ax.set_xticklabels(arms, fontsize=8.3)
        ax.set_ylim(*ylim)
        ax.set_ylabel("Doğruluk (%) ± %95 Bootstrap GA")
        ax.set_title(title, fontsize=10.5, fontweight="bold")
        _clean_ax(ax)

    fig.suptitle(
        "Bilge-9B-base 5 Kollu Held-Out Denetim: Tüm Farklar İstatistiksel Olarak Sıfır (Tüm McNemar p > 0.18)",
        fontsize=11.8,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    out = OUT_DIR / "fig3_five_arm_heldout_and_forgetting.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


if __name__ == "__main__":
    for fn in (make_fig1_inference_trap, make_fig2_val_mirage, make_fig3_five_arms):
        p = fn()
        print(f"[OK] Generated {p}")
