#!/usr/bin/env python3
"""Run preregistered statistical analysis, generate figures, and render the blog report."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from bilge_audit.config import load_config
from bilge_audit.plots import generate_all_plots
from bilge_audit.report_gen import render_blog_report
from bilge_audit.stats import analyze_experiment


def main() -> int:
    parser = argparse.ArgumentParser(description="Analyze Bilge-9B-base audit results.")
    parser.add_argument(
        "--config",
        type=Path,
        default=REPO_ROOT / "configs" / "experiment.yaml",
    )
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=REPO_ROOT / "results",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=REPO_ROOT / "analysis",
    )
    parser.add_argument(
        "--template",
        type=Path,
        default=REPO_ROOT / "docs" / "blog_report_template.md",
    )
    args = parser.parse_args()

    cfg = load_config(args.config)
    analysis = analyze_experiment(args.results_dir, cfg)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    stats_path = args.output_dir / "summary_stats.json"
    stats_path.write_text(json.dumps(analysis, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    figs = generate_all_plots(analysis, args.output_dir / "figures")
    report_path = render_blog_report(analysis, args.template, args.output_dir / "blog_report.md")

    print(f"[DONE] Stats saved:  {stats_path}")
    print(f"[DONE] Figures ({len(figs)}): {', '.join(p.name for p in figs)}")
    print(f"[DONE] Blog report:  {report_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
