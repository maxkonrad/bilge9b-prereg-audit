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
from bilge_audit.gd_baselines import (
    GDBaselineConfig,
    make_sparse_column_delta_wrapper,
    run_gd_baselines,
)
from bilge_audit.report_gen import render_blog_report
from bilge_audit.stats import analyze_experiment, holm_bonferroni, paired_mcnemar_and_bootstrap
from bilge_audit.weight_editor import (
    WSEConfig,
    _compute_layer_diagnosis_from_arrays,
    apply_surgical_weight_edit,
    restore_weight_edit,
    run_weight_space_editing,
    save_compact_patch,
)
from bilge_audit.wse_analysis import (
    analyze_wse_results,
    plot_wse_figures,
    render_wse_markdown_summary,
)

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


def test_pytorch_surgical_weight_edit_orthogonality_and_restore(tmp_path: Path) -> None:
    import torch
    import torch.nn as nn

    class MockMLP(nn.Module):
        def __init__(self, d_model: int, d_inter: int) -> None:
            super().__init__()
            self.down_proj = nn.Linear(d_inter, d_model, bias=False)

    class MockLayer(nn.Module):
        def __init__(self, d_model: int, d_inter: int) -> None:
            super().__init__()
            self.mlp = MockMLP(d_model, d_inter)

    class MockBackbone(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.layers = nn.ModuleList([MockLayer(16, 32), MockLayer(16, 32)])

    class MockCausalLM(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.model = MockBackbone()

    torch.manual_seed(7)
    model = MockCausalLM()
    w0_before = model.model.layers[1].mlp.down_proj.weight.data.clone()

    # Construct synthetic PASS vs FAIL activations along unit direction e_0
    rng = np.random.default_rng(7)
    h_pass = rng.normal(0.0, 0.2, size=(10, 16))
    h_fail = rng.normal(0.0, 0.2, size=(10, 16))
    h_fail[:, 0] += 3.0
    z_pass = rng.normal(0.0, 0.5, size=(10, 32))
    z_fail = rng.normal(0.0, 0.5, size=(10, 32))
    z_fail[:, :4] += 2.5

    diag = _compute_layer_diagnosis_from_arrays(
        layer_idx=1,
        h_pass=h_pass,
        h_fail=h_fail,
        z_pass=z_pass,
        z_fail=z_fail,
        w_down=w0_before.numpy(),
    )
    assert diag.fisher_score > 1.0

    # Apply rank-1 directional ablation (alpha=1.0) on top-4 columns
    spec, backup = apply_surgical_weight_edit(
        model=model,
        diagnoses_by_layer={1: diag},
        selected_layers=[1],
        top_k=4,
        alpha=1.0,
        mode="directional_ablation",
    )
    assert spec.modified_params == 16 * 4
    assert spec.patch_l2_norm > 0.0

    # Check orthogonality: v^T W_edited[:, S] == 0 for edited columns, untouched cols unchanged
    w_after = model.model.layers[1].mlp.down_proj.weight.data
    v = torch.tensor(diag.direction, dtype=torch.float32)
    edited_cols = spec.columns_by_layer[1]
    proj_after = torch.matmul(v, w_after[:, edited_cols].float())
    assert torch.allclose(proj_after, torch.zeros_like(proj_after), atol=1e-5)

    untouched = [c for c in range(32) if c not in edited_cols]
    assert torch.equal(w_after[:, untouched], w0_before[:, untouched])

    # Compact patch save
    patch_file = save_compact_patch(model, spec, tmp_path / "patch.pt")
    assert patch_file.exists() and patch_file.stat().st_size > 100

    # Exact bit-identical restore
    restore_weight_edit(model, backup)
    assert torch.equal(model.model.layers[1].mlp.down_proj.weight.data, w0_before)


def test_wse_end_to_end_dry_run(tmp_path: Path) -> None:
    cfg = load_config(REPO_ROOT / "configs" / "experiment.yaml")
    wse_dir = tmp_path / "results_wse"
    ana_dir = tmp_path / "analysis_wse"

    manifest_path = run_weight_space_editing(cfg, WSEConfig(), wse_dir, dry_run=True)
    assert manifest_path.exists()

    # Add both GD baselines (Sparse GD + LoRA) in dry-run mode
    run_gd_baselines(cfg, WSEConfig(), GDBaselineConfig(), wse_dir, dry_run=True)

    analysis = analyze_wse_results(wse_dir, cfg)
    assert "gsm8k_tr::edited_vs_unedited" in analysis["paired_comparisons"]
    assert "gsm8k_tr::edited_vs_random_control" in analysis["paired_comparisons"]
    assert "gsm8k_tr::sparse_gd_vs_wse_edited" in analysis["paired_comparisons"]
    assert "gsm8k_tr::lora_sft_vs_wse_edited" in analysis["paired_comparisons"]
    assert "tr_mmlu::lora_sft_vs_unedited" in analysis["paired_comparisons"]

    figs = plot_wse_figures(analysis, ana_dir / "figures")
    assert len(figs) == 2
    for fp in figs:
        assert fp.exists() and fp.stat().st_size > 1000

    report = render_wse_markdown_summary(analysis, ana_dir / "wse_report.md")
    text = report.read_text(encoding="utf-8")
    assert "Weight-Space Editing" in text
    assert "Sparse GD" in text
    assert "LoRA" in text


def test_sparse_column_delta_gd_isolation() -> None:
    import torch
    import torch.nn as nn

    torch.manual_seed(123)
    base = nn.Linear(12, 8, bias=False)
    w_init = base.weight.data.clone()
    selected = [1, 4, 9]
    untouched = [i for i in range(12) if i not in selected]

    wrapped = make_sparse_column_delta_wrapper(base, selected)
    assert sum(p.numel() for p in wrapped.parameters() if p.requires_grad) == 8 * 3

    opt = torch.optim.AdamW([p for p in wrapped.parameters() if p.requires_grad], lr=0.1)
    x = torch.randn(4, 5, 12)
    target = torch.randn(4, 5, 8)
    loss0 = float(((wrapped(x) - target) ** 2).mean().item())
    for _ in range(15):
        opt.zero_grad()
        loss = ((wrapped(x) - target) ** 2).mean()
        loss.backward()
        opt.step()
    loss1 = float(((wrapped(x) - target) ** 2).mean().item())
    assert loss1 < loss0

    # Merge into base and check: selected columns changed, untouched columns strictly identical
    cols, orig_cols, l2 = wrapped.merge_into_base()
    assert cols == selected and l2 > 0.0
    assert torch.equal(base.weight.data[:, untouched], w_init[:, untouched])
    assert not torch.equal(base.weight.data[:, selected], w_init[:, selected])
    assert torch.equal(orig_cols, w_init[:, selected])
