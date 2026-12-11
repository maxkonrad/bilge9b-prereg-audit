from __future__ import annotations

from pathlib import Path
from typing import Any


def _pct(val: float | None) -> str:
    if val is None:
        return "—"
    return f"{val * 100.0:.2f}%"


def _pp(val: float | None) -> str:
    if val is None:
        return "—"
    return f"{val * 100.0:+.2f} yp"


def _ci_pct(rec: dict[str, Any] | None) -> str:
    if not rec:
        return "—"
    return f"{rec['accuracy'] * 100:.2f}% [{rec['ci_low'] * 100:.2f}%, {rec['ci_high'] * 100:.2f}%]"


def _verdict_badge(supported: bool | None) -> str:
    if supported is None:
        return "BEKLEMEDE"
    return "**DESTEKLENDİ**" if supported else "**DESTEKLENMEDİ**"


def _build_condition_table(summaries: dict[str, Any]) -> str:
    lines = [
        "| Benchmark | Koşul | N | Doğruluk (%95 Bootstrap GA) | Pik VRAM (GB) | Ek Tanı |",
        "|---|---|---:|---|---:|---|",
    ]
    for bench, b_label in (("tr_mmlu", "TR-MMLU"), ("gsm8k_tr", "GSM8K-TR")):
        b_map = summaries.get(bench, {})
        for prec in ("bf16", "int8", "nf4"):
            for shots in (0, 5):
                key = f"{prec}_{shots}shot"
                rec = b_map.get(key)
                if not rec:
                    continue
                if bench == "tr_mmlu":
                    extra = f"ECE={_pct(rec['ece'])}, NLL={rec['mean_nll']:.3f}"
                else:
                    extra = (
                        f"Strict={_pct(rec['strict_parse_rate'])}, "
                        f"Trunc={_pct(rec['truncation_rate'])}, "
                        f"Loop={_pct(rec['loop_rate'])}"
                    )
                lines.append(
                    f"| {b_label} | `{prec.upper()} / {shots}-shot` | {rec['n_items']} | "
                    f"{_ci_pct(rec)} | {rec.get('peak_vram_gb', 0.0):.2f} | {extra} |"
                )
    return "\n".join(lines)


def _build_comparisons_table(comparisons: dict[str, Any]) -> str:
    lines = [
        "| Karşılaştırma | N (Eşli) | Fark (%95 GA) | n10 / n01 | McNemar p | Holm p |",
        "|---|---:|---|---|---:|---:|",
    ]
    for key, c in comparisons.items():
        lines.append(
            f"| `{key}` | {c['n_paired']} | "
            f"{_pp(c['delta'])} [{_pp(c['ci_low'])}, {_pp(c['ci_high'])}] | "
            f"{c['n10_a_only']} / {c['n01_b_only']} | "
            f"{c['mcnemar_p']:.4g} | {c.get('holm_adjusted_p', c['mcnemar_p']):.4g} |"
        )
    return "\n".join(lines)


def _build_hypotheses_table(hypotheses: dict[str, Any]) -> str:
    lines = [
        "| Hipotez | Ön Kayıtlı Karar Ölçütü | Bulgu Özeti | Sonuç |",
        "|---|---|---|---|",
    ]

    h1 = hypotheses.get("H1_fewshot_gt_nf4", {})
    for bench, b_label in (("tr_mmlu", "TR-MMLU"), ("gsm8k_tr", "GSM8K-TR")):
        if bench in h1:
            r = h1[bench]
            lines.append(
                f"| **H1 ({b_label})** | `|Δ_fewshot| − |Δ_nf4|` %95 GA > 0 | "
                f"Few-shot={_pct(r['fewshot_abs_delta'])}, NF4={_pct(r['nf4_abs_delta'])}, "
                f"Fark={_pp(r['diff_of_magnitudes'])} [{_pp(r['ci_low'])}, {_pp(r['ci_high'])}] | "
                f"{_verdict_badge(r['supported'])} |"
            )

    h2 = hypotheses.get("H2_gsm8k_degrades_more_than_mmlu")
    if h2:
        lines.append(
            f"| **H2** | `Δ_GSM8K(NF4) − Δ_MMLU(NF4)` %95 GA > 0 | "
            f"GSM8K kayıp={_pp(h2['gsm8k_nf4_drop'])}, MMLU kayıp={_pp(h2['tr_mmlu_nf4_drop'])}, "
            f"Fark={_pp(h2['degradation_diff'])} [{_pp(h2['ci_low'])}, {_pp(h2['ci_high'])}] | "
            f"{_verdict_badge(h2['supported'])} |"
        )

    h3 = hypotheses.get("H3_int8_equivalence_tr_mmlu")
    if h3:
        lines.append(
            f"| **H3 (TOST)** | INT8−BF16 %95 GA ⊂ `[-1.5, +1.5]` yp | "
            f"Fark={_pp(h3['delta'])} [{_pp(h3['ci_low'])}, {_pp(h3['ci_high'])}] | "
            f"{_verdict_badge(h3['supported'])} |"
        )

    h4 = hypotheses.get("H4_hidden_degradation", {})
    if "tr_mmlu_ece_nf4_minus_bf16" in h4:
        r = h4["tr_mmlu_ece_nf4_minus_bf16"]
        lines.append(
            f"| **H4a (ECE)** | `ECE(NF4) − ECE(BF16)` %95 GA > 0 | "
            f"ΔECE={_pp(r['delta_ece'])} [{_pp(r['ci_low'])}, {_pp(r['ci_high'])}] | "
            f"{_verdict_badge(r['supported'])} |"
        )
    if "gsm8k_trunc_or_loop_nf4_minus_bf16" in h4:
        r = h4["gsm8k_trunc_or_loop_nf4_minus_bf16"]
        lines.append(
            f"| **H4b (Kesilme/Döngü)** | NF4−BF16 > 0 ve McNemar `p < 0.05` | "
            f"Fark={_pp(r['delta'])}, McNemar p={r['mcnemar_p']:.4g} | "
            f"{_verdict_badge(r['supported'])} |"
        )

    return "\n".join(lines)


def render_blog_report(
    analysis: dict[str, Any],
    template_path: str | Path,
    output_path: str | Path,
) -> Path:
    template = Path(template_path).read_text(encoding="utf-8")
    env = analysis.get("environment", {})
    datasets = analysis.get("datasets", {})

    dry_banner = (
        "> [!WARNING]\n"
        "> **DRY-RUN ÇIKTISI:** Bu rapor sentetik test verisiyle üretilmiştir. "
        "Gerçek Colab Pro sonuçlarıyla değiştirmeden yayımlamayın.\n"
        if analysis.get("dry_run")
        else ""
    )

    replacements = {
        "{{DRY_RUN_BANNER}}": dry_banner,
        "{{EXPERIMENT_NAME}}": str(analysis.get("experiment_name", "")),
        "{{PROTOCOL_VERSION}}": str(analysis.get("protocol_version", "")),
        "{{GPU_NAME}}": str(env.get("gpu_name") or "CPU / Dry-Run"),
        "{{TRANSFORMERS_VERSION}}": str(env.get("transformers_version") or "N/A"),
        "{{BITSANDBYTES_VERSION}}": str(env.get("bitsandbytes_version") or "N/A"),
        "{{TR_MMLU_SHA256}}": str(datasets.get("tr_mmlu", {}).get("dataset_sha256", "—"))[:16],
        "{{GSM8K_TR_SHA256}}": str(datasets.get("gsm8k_tr", {}).get("dataset_sha256", "—"))[:16],
        "{{CONDITION_TABLE}}": _build_condition_table(analysis.get("condition_summaries", {})),
        "{{COMPARISONS_TABLE}}": _build_comparisons_table(analysis.get("paired_comparisons", {})),
        "{{HYPOTHESES_TABLE}}": _build_hypotheses_table(analysis.get("hypotheses", {})),
    }

    rendered = template
    for k, v in replacements.items():
        rendered = rendered.replace(k, v)

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(rendered, encoding="utf-8")
    return out
