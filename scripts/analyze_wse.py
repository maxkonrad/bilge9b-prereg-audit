#!/usr/bin/env python3
"""Analyze Weight-Space Editing results, plot figures, and render the Markdown report."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from bilge_audit.config import load_config
from bilge_audit.wse_analysis import (
    analyze_wse_results,
    plot_wse_figures,
    render_wse_markdown_summary,
)


def main() -> int:
    parser = argparse.ArgumentParser(description="Analyze Bilge-9B-base Weight-Space Editing results.")
    parser.add_argument("--config", type=Path, default=REPO_ROOT / "configs" / "experiment.yaml")
    parser.add_argument("--wse-dir", type=Path, default=REPO_ROOT / "results_wse")
    parser.add_argument("--output-dir", type=Path, default=REPO_ROOT / "analysis_wse")
    args = parser.parse_args()

    cfg = load_config(args.config)
    analysis = analyze_wse_results(args.wse_dir, cfg)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    stats_path = args.output_dir / "wse_summary_stats.json"
    stats_path.write_text(json.dumps(analysis, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    figs = plot_wse_figures(analysis, args.output_dir / "figures")
    report = render_wse_markdown_summary(analysis, args.output_dir / "wse_report.md")

    print(f"[DONE] WSE stats:  {stats_path}")
    print(f"[DONE] Figures:    {', '.join(p.name for p in figs)}")
    print(f"[DONE] WSE report: {report}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
