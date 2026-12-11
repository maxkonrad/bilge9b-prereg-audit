from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from bilge_audit.config import load_config
from bilge_audit.evaluator import run_experiment
from bilge_audit.freeze import build_frozen_manifest, verify_frozen_manifest, write_frozen_manifest
from bilge_audit.parser import (
    detect_repetition_loop,
    extract_gsm8k_answer,
    normalize_turkish_number,
    numbers_match,
)
from bilge_audit.plots import generate_all_plots
from bilge_audit.report_gen import render_blog_report
from bilge_audit.stats import analyze_experiment, holm_bonferroni, paired_mcnemar_and_bootstrap

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_turkish_number_parser_edge_cases() -> None:
    assert normalize_turkish_number("1.250") == 1250.0
    assert normalize_turkish_number("1.250,75") == 1250.75
    assert normalize_turkish_number("1,250.75") == 1250.75
    assert normalize_turkish_number("3,5") == 3.5
    assert normalize_turkish_number("3/4") == 0.75
    assert normalize_turkish_number("-42") == -42.0

    p1 = extract_gsm8k_answer("Adım 1: 10 * 5 = 50.\nCevap: 50 TL")
    assert p1.mode == "strict" and numbers_match(p1.value, 50.0)

    p2 = extract_gsm8k_answer("Toplam tutar 1.250 TL olur.\n#### 1.250")
    assert p2.mode == "strict" and numbers_match(p2.value, 1250.0)

    p3 = extract_gsm8k_answer("Sonuçta elde edilen sayı 18,5 olarak bulunur.")
    assert p3.mode == "fallback" and numbers_match(p3.value, 18.5)

    assert detect_repetition_loop("Bu cümle sürekli tekrar ediyor.\n" * 4) is True
    assert detect_repetition_loop("Adım 1: 5 + 3 = 8.\nCevap: 8") is False


def test_stats_mcnemar_and_holm() -> None:
    a = np.array([1, 1, 1, 1, 1, 1, 1, 1, 0, 0])
    b = np.array([1, 0, 0, 0, 0, 0, 0, 0, 0, 0])
    res = paired_mcnemar_and_bootstrap(a, b, n_resamples=1000, seed=42)
    assert res["n10_a_only"] == 7
    assert res["n01_b_only"] == 0
    assert res["mcnemar_p"] < 0.02
    assert res["ci_low"] > 0.0

    adj = holm_bonferroni({"p1": 0.01, "p2": 0.04, "p3": 0.20})
    assert abs(adj["p1"] - 0.03) < 1e-9
    assert abs(adj["p2"] - 0.08) < 1e-9
    assert abs(adj["p3"] - 0.20) < 1e-9


def test_end_to_end_dry_run_pipeline_and_resume(tmp_path: Path) -> None:
    cfg = load_config(REPO_ROOT / "configs" / "experiment.yaml")
    res_dir = tmp_path / "results"
    ana_dir = tmp_path / "analysis"

    # First pass: full synthetic dry-run
    manifest_path = run_experiment(cfg=cfg, output_dir=res_dir, dry_run=True)
    assert manifest_path.exists()

    # Second pass: verify resume skips already completed items (0 newly evaluated)
    run_experiment(cfg=cfg, output_dir=res_dir, dry_run=True)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["runs"]["tr_mmlu::bf16_5shot"]["telemetry"]["n_newly_evaluated"] == 0
    assert manifest["runs"]["gsm8k_tr::nf4_5shot"]["telemetry"]["n_newly_evaluated"] == 0

    # Statistical analysis
    analysis = analyze_experiment(res_dir, cfg)
    assert "H1_fewshot_gt_nf4" in analysis["hypotheses"]
    assert "H2_gsm8k_degrades_more_than_mmlu" in analysis["hypotheses"]
    assert "H3_int8_equivalence_tr_mmlu" in analysis["hypotheses"]
    assert "H4_hidden_degradation" in analysis["hypotheses"]

    # Figures & blog report
    figs = generate_all_plots(analysis, ana_dir / "figures")
    assert len(figs) == 4
    for fig_path in figs:
        assert fig_path.exists() and fig_path.stat().st_size > 1000

    report = render_blog_report(
        analysis,
        REPO_ROOT / "docs" / "blog_report_template.md",
        ana_dir / "blog_report.md",
    )
    text = report.read_text(encoding="utf-8")
    assert "DRY-RUN ÇIKTISI" in text
    assert "{{" not in text  # No unresolved template placeholders


def test_protocol_freeze_and_verify(tmp_path: Path) -> None:
    manifest_file = write_frozen_manifest(REPO_ROOT, tmp_path / "FROZEN_MANIFEST.json")
    ok, mismatches = verify_frozen_manifest(REPO_ROOT, manifest_file)
    assert ok and not mismatches
    built = build_frozen_manifest(REPO_ROOT)
    assert len(built["bundle_sha256"]) == 64
