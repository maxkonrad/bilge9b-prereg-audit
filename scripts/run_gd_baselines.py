#!/usr/bin/env python3
"""Run Masked Sparse GD (on exact WSE columns) and Standard BF16 LoRA baselines."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from bilge_audit.config import load_config
from bilge_audit.gd_baselines import GDBaselineConfig, run_gd_baselines
from bilge_audit.weight_editor import WSEConfig


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Sparse GD and LoRA baselines for WSE comparison.")
    parser.add_argument("--config", type=Path, default=REPO_ROOT / "configs" / "experiment.yaml")
    parser.add_argument("--wse-dir", type=Path, default=REPO_ROOT / "results_wse")
    parser.add_argument("--n-diag", type=int, default=120)
    parser.add_argument("--n-val", type=int, default=80)
    parser.add_argument("--n-train", type=int, default=400)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--only", choices=["all", "sparse_gd", "lora_sft"], default="all")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    cfg = load_config(args.config)
    wse_cfg = WSEConfig(n_diag=args.n_diag, n_val=args.n_val)
    gd_cfg = GDBaselineConfig(n_train=args.n_train, epochs=args.epochs)

    manifest = run_gd_baselines(
        cfg=cfg,
        wse_cfg=wse_cfg,
        gd_cfg=gd_cfg,
        wse_dir=args.wse_dir,
        run_sparse_gd=(args.only in {"all", "sparse_gd"}),
        run_lora_sft=(args.only in {"all", "lora_sft"}),
        dry_run=args.dry_run,
    )
    print(f"[DONE] GD baselines complete. Manifest updated: {manifest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
