#!/usr/bin/env python3
"""CLI entrypoint for executing the preregistered Bilge-9B-base 3x2 audit."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from bilge_audit.config import load_config
from bilge_audit.evaluator import run_experiment


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Bilge-9B-base preregistered audit.")
    parser.add_argument(
        "--config",
        type=Path,
        default=REPO_ROOT / "configs" / "experiment.yaml",
        help="Path to experiment YAML config",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=REPO_ROOT / "results",
        help="Directory to store JSONL outputs and run_manifest.json",
    )
    parser.add_argument(
        "--precisions",
        nargs="+",
        choices=["bf16", "int8", "nf4"],
        default=None,
        help="Optional subset of precisions to run",
    )
    parser.add_argument(
        "--shots",
        nargs="+",
        type=int,
        choices=[0, 5],
        default=None,
        help="Optional subset of few-shot regimes to run",
    )
    parser.add_argument(
        "--benchmarks",
        nargs="+",
        choices=["tr_mmlu", "gsm8k_tr"],
        default=None,
        help="Optional subset of benchmarks to run",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Run deterministic synthetic simulator locally without GPU/network",
    )
    args = parser.parse_args()

    cfg = load_config(args.config)
    manifest_path = run_experiment(
        cfg=cfg,
        output_dir=args.output_dir,
        precisions=args.precisions,
        shots=args.shots,
        benchmarks=args.benchmarks,
        dry_run=args.dry_run,
    )
    print(f"[DONE] Audit complete. Run manifest saved to: {manifest_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
