from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import yaml


@dataclass(frozen=True)
class ModelConfig:
    repo_id: str
    revision: str
    trust_remote_code: bool


@dataclass(frozen=True)
class ConditionsConfig:
    precisions: tuple[str, ...]
    shots: tuple[int, ...]


@dataclass(frozen=True)
class TRMMLUConfig:
    enabled: bool
    dataset_id: str
    dev_split: str
    test_split: str
    max_per_subject: int | None
    max_seq_length: int
    batch_size: int


@dataclass(frozen=True)
class GSM8KTRConfig:
    enabled: bool
    dataset_id: str
    split: str
    n_fewshot_pool: int
    n_test: int
    max_new_tokens: int
    batch_size: int
    stop_strings: tuple[str, ...]


@dataclass(frozen=True)
class StatisticsConfig:
    bootstrap_resamples: int
    confidence_level: float
    alpha: float
    equivalence_margin_pp: float
    ece_bins: int


@dataclass(frozen=True)
class ExperimentConfig:
    experiment_name: str
    protocol_version: str
    seed: int
    model: ModelConfig
    conditions: ConditionsConfig
    tr_mmlu: TRMMLUConfig
    gsm8k_tr: GSM8KTRConfig
    statistics: StatisticsConfig

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def canonical_sha256(self) -> str:
        payload = json.dumps(self.to_dict(), sort_keys=True, ensure_ascii=False).encode("utf-8")
        return hashlib.sha256(payload).hexdigest()


def load_config(path: str | Path) -> ExperimentConfig:
    cfg_path = Path(path)
    with cfg_path.open("r", encoding="utf-8") as f:
        raw = yaml.safe_load(f)

    m = raw["model"]
    c = raw["conditions"]
    b_mmlu = raw["benchmarks"]["tr_mmlu"]
    b_gsm = raw["benchmarks"]["gsm8k_tr"]
    s = raw["statistics"]

    return ExperimentConfig(
        experiment_name=str(raw["experiment_name"]),
        protocol_version=str(raw["protocol_version"]),
        seed=int(raw["seed"]),
        model=ModelConfig(
            repo_id=str(m["repo_id"]),
            revision=str(m.get("revision", "main")),
            trust_remote_code=bool(m.get("trust_remote_code", False)),
        ),
        conditions=ConditionsConfig(
            precisions=tuple(str(p) for p in c["precisions"]),
            shots=tuple(int(k) for k in c["shots"]),
        ),
        tr_mmlu=TRMMLUConfig(
            enabled=bool(b_mmlu.get("enabled", True)),
            dataset_id=str(b_mmlu["dataset_id"]),
            dev_split=str(b_mmlu.get("dev_split", "dev")),
            test_split=str(b_mmlu.get("test_split", "test")),
            max_per_subject=(
                None if b_mmlu.get("max_per_subject") is None else int(b_mmlu["max_per_subject"])
            ),
            max_seq_length=int(b_mmlu.get("max_seq_length", 2048)),
            batch_size=int(b_mmlu.get("batch_size", 4)),
        ),
        gsm8k_tr=GSM8KTRConfig(
            enabled=bool(b_gsm.get("enabled", True)),
            dataset_id=str(b_gsm["dataset_id"]),
            split=str(b_gsm.get("split", "train")),
            n_fewshot_pool=int(b_gsm.get("n_fewshot_pool", 5)),
            n_test=int(b_gsm.get("n_test", 500)),
            max_new_tokens=int(b_gsm.get("max_new_tokens", 320)),
            batch_size=int(b_gsm.get("batch_size", 8)),
            stop_strings=tuple(str(x) for x in b_gsm.get("stop_strings", ["\nSoru:", "\n\nSoru:"])),
        ),
        statistics=StatisticsConfig(
            bootstrap_resamples=int(s.get("bootstrap_resamples", 10000)),
            confidence_level=float(s.get("confidence_level", 0.95)),
            alpha=float(s.get("alpha", 0.05)),
            equivalence_margin_pp=float(s.get("equivalence_margin_pp", 1.5)),
            ece_bins=int(s.get("ece_bins", 10)),
        ),
    )
