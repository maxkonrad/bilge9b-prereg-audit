from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

FROZEN_RELATIVE_PATHS = (
    "PREREGISTRATION.md",
    "configs/experiment.yaml",
    "src/bilge_audit/config.py",
    "src/bilge_audit/datasets_tr.py",
    "src/bilge_audit/prompts.py",
    "src/bilge_audit/parser.py",
    "src/bilge_audit/evaluator.py",
    "src/bilge_audit/stats.py",
)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def build_frozen_manifest(repo_root: str | Path) -> dict[str, Any]:
    root = Path(repo_root).resolve()
    files: dict[str, str] = {}
    for rel in FROZEN_RELATIVE_PATHS:
        p = root / rel
        if not p.exists():
            raise FileNotFoundError(f"Expected frozen protocol file missing: {p}")
        files[rel] = sha256_file(p)

    bundle_hash = hashlib.sha256(
        json.dumps(files, sort_keys=True).encode("utf-8")
    ).hexdigest()

    return {
        "frozen_at_utc": datetime.now(timezone.utc).isoformat(),
        "bundle_sha256": bundle_hash,
        "files": files,
    }


def write_frozen_manifest(repo_root: str | Path, out_path: str | Path | None = None) -> Path:
    root = Path(repo_root).resolve()
    target = Path(out_path) if out_path else (root / "manifest" / "FROZEN_MANIFEST.json")
    target.parent.mkdir(parents=True, exist_ok=True)
    manifest = build_frozen_manifest(root)
    target.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return target


def verify_frozen_manifest(repo_root: str | Path, manifest_path: str | Path) -> tuple[bool, list[str]]:
    root = Path(repo_root).resolve()
    saved = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    mismatches: list[str] = []
    for rel, expected in saved.get("files", {}).items():
        p = root / rel
        if not p.exists():
            mismatches.append(f"MISSING: {rel}")
            continue
        actual = sha256_file(p)
        if actual != expected:
            mismatches.append(f"MODIFIED: {rel} (expected {expected[:12]}, got {actual[:12]})")
    return len(mismatches) == 0, mismatches
