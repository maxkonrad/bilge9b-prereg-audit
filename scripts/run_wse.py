#!/usr/bin/env python3
"""Run surgical Weight-Space Editing (zero training) on BILGEM-AI/Bilge-9B-base."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from bilge_audit.config import load_config
from bilge_audit.weight_editor import WSEConfig, run_weight_space_editing


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Bilge-9B-base Weight-Space Editing.")
    parser.add_argument("--config", type=Path, default=REPO_ROOT / "configs" / "experiment.yaml")
    parser.add_argument("--output-dir", type=Path, default=REPO_ROOT / "results_wse")
    parser.add_argument(
        "--existing-bf16-dir",
        type=Path,
        default=None,
        help="Optional directory with completed bf16_5shot JSONLs to avoid re-running unedited arm",
    )
    parser.add_argument("--n-diag", type=int, default=120, help="Disjoint diagnosis split size")
    parser.add_argument("--n-val", type=int, default=80, help="Disjoint validation sweep split size")
    parser.add_argument("--dry-run", action="store_true", help="Run synthetic dry-run locally")
    args = parser.parse_args()

    cfg = load_config(args.config)
    wse_cfg = WSEConfig(n_diag=args.n_diag, n_val=args.n_val)
    manifest = run_weight_space_editing(
        cfg=cfg,
        wse_cfg=wse_cfg,
        output_dir=args.output_dir,
        existing_bf16_results_dir=args.existing_bf16_dir,
        dry_run=args.dry_run,
    )
    print(f"[DONE] Weight-Space Editing complete. Manifest: {manifest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
