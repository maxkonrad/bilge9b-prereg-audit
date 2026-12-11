#!/usr/bin/env python3
"""Freeze protocol, config, and source code SHA-256 hashes prior to GPU execution."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from bilge_audit.freeze import verify_frozen_manifest, write_frozen_manifest


def main() -> int:
    parser = argparse.ArgumentParser(description="Freeze or verify preregistered protocol hashes.")
    parser.add_argument(
        "--manifest",
        type=Path,
        default=REPO_ROOT / "manifest" / "FROZEN_MANIFEST.json",
        help="Path to FROZEN_MANIFEST.json",
    )
    parser.add_argument(
        "--verify",
        action="store_true",
        help="Verify current files against an existing FROZEN_MANIFEST.json",
    )
    args = parser.parse_args()

    if args.verify:
        ok, mismatches = verify_frozen_manifest(REPO_ROOT, args.manifest)
        if ok:
            print(f"[OK] Protocol integrity verified against {args.manifest}")
            return 0
        print("[FAIL] Protocol hash mismatches detected:")
        for m in mismatches:
            print(f"  - {m}")
        return 1

    out = write_frozen_manifest(REPO_ROOT, args.manifest)
    print(f"[FROZEN] Wrote SHA-256 protocol manifest to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
