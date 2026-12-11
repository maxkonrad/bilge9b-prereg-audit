from __future__ import annotations

import hashlib
import json
import random
from dataclasses import asdict, dataclass
from typing import Any

from .config import GSM8KTRConfig, TRMMLUConfig
from .parser import extract_reference_number

CHOICE_LETTERS = ("A", "B", "C", "D")


@dataclass(frozen=True)
class MMLUItem:
    item_id: str
    subject: str
    question: str
    choices: tuple[str, str, str, str]
    answer_idx: int


@dataclass(frozen=True)
class GSM8KItem:
    item_id: str
    question: str
    reference_solution: str
    reference_number: float


def compute_dataset_sha256(items: list[MMLUItem] | list[GSM8KItem]) -> str:
    """Compute a canonical SHA-256 fingerprint over the exact evaluated items."""
    h = hashlib.sha256()
    for item in items:
        line = json.dumps(asdict(item), sort_keys=True, ensure_ascii=False) + "\n"
        h.update(line.encode("utf-8"))
    return h.hexdigest()


def _parse_mmlu_answer(raw_answer: Any) -> int:
    if isinstance(raw_answer, int):
        if 0 <= raw_answer <= 3:
            return raw_answer
        raise ValueError(f"Out-of-range integer MMLU answer: {raw_answer}")
    s = str(raw_answer).strip().upper()
    if s in CHOICE_LETTERS:
        return CHOICE_LETTERS.index(s)
    if s.isdigit() and 0 <= int(s) <= 3:
        return int(s)
    raise ValueError(f"Unrecognized MMLU answer value: {raw_answer!r}")


def _extract_mmlu_fields(row: dict[str, Any]) -> tuple[str, tuple[str, str, str, str], int]:
    question = row.get("question_tr") or row.get("question") or row.get("soru")
    choices_raw = row.get("choices_tr") or row.get("choices") or row.get("secenekler")
    answer_raw = (
        row["answer_tr"]
        if "answer_tr" in row and row["answer_tr"] is not None
        else row.get("answer", row.get("cevap"))
    )

    if choices_raw is None and all(k in row for k in CHOICE_LETTERS):
        choices_raw = [row[k] for k in CHOICE_LETTERS]

    if not question or not choices_raw or len(choices_raw) < 4 or answer_raw is None:
        raise ValueError(f"Row missing required MMLU fields: {list(row.keys())}")

    choices = tuple(str(c).strip() for c in choices_raw[:4])
    return str(question).strip(), choices, _parse_mmlu_answer(answer_raw)  # type: ignore[return-value]


def _build_synthetic_tr_mmlu(seed: int) -> tuple[list[MMLUItem], dict[str, list[MMLUItem]]]:
    rng = random.Random(seed)
    subjects = [
        "high_school_biology",
        "high_school_physics",
        "high_school_world_history",
        "jurisprudence",
        "computer_security",
        "macroeconomics",
    ]
    dev_by_subject: dict[str, list[MMLUItem]] = {}
    test_items: list[MMLUItem] = []

    for subj in subjects:
        dev_list: list[MMLUItem] = []
        for idx in range(5):
            ans = rng.randrange(4)
            dev_list.append(
                MMLUItem(
                    item_id=f"{subj}__dev_{idx}",
                    subject=subj,
                    question=f"[{subj}] Örnek soru {idx + 1}: Aşağıdaki ifadelerden hangisi doğrudur?",
                    choices=(
                        f"Seçenek A ({subj} #{idx + 1})",
                        f"Seçenek B ({subj} #{idx + 1})",
                        f"Seçenek C ({subj} #{idx + 1})",
                        f"Seçenek D ({subj} #{idx + 1})",
                    ),
                    answer_idx=ans,
                )
            )
        dev_by_subject[subj] = dev_list

        for idx in range(15):
            ans = rng.randrange(4)
            test_items.append(
                MMLUItem(
                    item_id=f"{subj}__test_{idx}",
                    subject=subj,
                    question=f"[{subj}] Test sorusu {idx + 1}: İlgili kavram için doğru seçenek hangisidir?",
                    choices=(
                        f"A yanıtı ({idx + 1})",
                        f"B yanıtı ({idx + 1})",
                        f"C yanıtı ({idx + 1})",
                        f"D yanıtı ({idx + 1})",
                    ),
                    answer_idx=ans,
                )
            )

    return test_items, dev_by_subject


def load_tr_mmlu(
    cfg: TRMMLUConfig,
    seed: int,
    dry_run: bool = False,
) -> tuple[list[MMLUItem], dict[str, list[MMLUItem]], dict[str, Any]]:
    """Load TR-MMLU test items and disjoint per-subject 5-shot dev exemplars."""
    if dry_run:
        test_items, dev_map = _build_synthetic_tr_mmlu(seed)
        meta = {
            "dataset_id": "synthetic://tr_mmlu",
            "n_subjects": len(dev_map),
            "n_test": len(test_items),
            "dataset_sha256": compute_dataset_sha256(test_items),
        }
        return test_items, dev_map, meta

    from datasets import get_dataset_config_names, load_dataset

    configs = sorted(
        c for c in get_dataset_config_names(cfg.dataset_id) if c.lower() not in {"all", "default"}
    )
    if not configs:
        configs = ["default"]

    rng = random.Random(seed)
    dev_by_subject: dict[str, list[MMLUItem]] = {}
    test_items: list[MMLUItem] = []

    for subj in configs:
        ds_dict = load_dataset(cfg.dataset_id, name=None if subj == "default" else subj)

        # Disjoint few-shot exemplars from dev (fallback: validation)
        dev_split_name = (
            cfg.dev_split
            if cfg.dev_split in ds_dict
            else ("validation" if "validation" in ds_dict else None)
        )
        dev_rows: list[MMLUItem] = []
        if dev_split_name is not None:
            for idx, row in enumerate(ds_dict[dev_split_name]):
                if len(dev_rows) >= 5:
                    break
                try:
                    q, ch, ans = _extract_mmlu_fields(row)
                    dev_rows.append(
                        MMLUItem(
                            item_id=f"{subj}__dev_{idx}",
                            subject=subj,
                            question=q,
                            choices=ch,
                            answer_idx=ans,
                        )
                    )
                except ValueError:
                    continue
        dev_by_subject[subj] = dev_rows

        test_split_name = cfg.test_split if cfg.test_split in ds_dict else list(ds_dict.keys())[0]
        subj_test: list[MMLUItem] = []
        for idx, row in enumerate(ds_dict[test_split_name]):
            try:
                q, ch, ans = _extract_mmlu_fields(row)
                subj_test.append(
                    MMLUItem(
                        item_id=f"{subj}__test_{idx}",
                        subject=subj,
                        question=q,
                        choices=ch,
                        answer_idx=ans,
                    )
                )
            except ValueError:
                continue

        if cfg.max_per_subject is not None and len(subj_test) > cfg.max_per_subject:
            chosen_indices = sorted(rng.sample(range(len(subj_test)), cfg.max_per_subject))
            subj_test = [subj_test[i] for i in chosen_indices]

        test_items.extend(subj_test)

    meta = {
        "dataset_id": cfg.dataset_id,
        "n_subjects": len(configs),
        "n_test": len(test_items),
        "max_per_subject": cfg.max_per_subject,
        "dataset_sha256": compute_dataset_sha256(test_items),
    }
    return test_items, dev_by_subject, meta


def _build_synthetic_gsm8k_tr(seed: int, n_test: int = 60) -> tuple[list[GSM8KItem], list[GSM8KItem]]:
    rng = random.Random(seed + 17)
    dev_items: list[GSM8KItem] = []
    for i in range(5):
        a = rng.randint(5, 25)
        b = rng.randint(2, 10)
        total = a * b
        dev_items.append(
            GSM8KItem(
                item_id=f"gsm8k_dev_{i}",
                question=f"Ali her gün {a} sayfa kitap okuyor. {b} günde toplam kaç sayfa okur?",
                reference_solution=f"Ali günde {a} sayfa okuduğu için {b} günde {a} × {b} = {total} sayfa okur.\nCevap: {total}",
                reference_number=float(total),
            )
        )

    test_items: list[GSM8KItem] = []
    for i in range(n_test):
        a = rng.randint(10, 80)
        b = rng.randint(2, 9)
        c = rng.randint(1, 20)
        ans = a * b + c
        test_items.append(
            GSM8KItem(
                item_id=f"gsm8k_test_{i}",
                question=f"Bir kırtasiyede {b} kutuda her biri {a} adet kalem vardır. Rafta ayrıca {c} kalem daha bulunuyor. Toplam kaç kalem vardır?",
                reference_solution=f"Kutularda {b} × {a} = {a * b} kalem vardır. Raftaki {c} kalem eklenince toplam {ans} kalem olur.\nCevap: {ans}",
                reference_number=float(ans),
            )
        )
    return test_items, dev_items


def load_gsm8k_tr(
    cfg: GSM8KTRConfig,
    seed: int,
    dry_run: bool = False,
) -> tuple[list[GSM8KItem], list[GSM8KItem], dict[str, Any]]:
    """Load GSM8K-TR test items and disjoint 5-shot exemplars deterministically."""
    if dry_run:
        test_items, dev_items = _build_synthetic_gsm8k_tr(seed, n_test=60)
        meta = {
            "dataset_id": "synthetic://gsm8k_tr",
            "n_fewshot_pool": len(dev_items),
            "n_test": len(test_items),
            "dataset_sha256": compute_dataset_sha256(test_items),
        }
        return test_items, dev_items, meta

    from datasets import load_dataset

    ds_dict = load_dataset(cfg.dataset_id)
    split_name = cfg.split if cfg.split in ds_dict else list(ds_dict.keys())[0]
    raw_ds = ds_dict[split_name]

    valid_items: list[GSM8KItem] = []
    for idx, row in enumerate(raw_ds):
        q = str(row.get("question") or row.get("soru") or "").strip()
        a_text = str(row.get("answer") or row.get("cevap") or "").strip()
        ref_num = extract_reference_number(a_text)
        if not q or ref_num is None:
            continue
        valid_items.append(
            GSM8KItem(
                item_id=f"gsm8k_{idx}",
                question=q,
                reference_solution=a_text,
                reference_number=ref_num,
            )
        )

    rng = random.Random(seed)
    indices = list(range(len(valid_items)))
    rng.shuffle(indices)

    needed = cfg.n_fewshot_pool + cfg.n_test
    if len(indices) < needed:
        raise ValueError(f"Dataset has only {len(indices)} valid GSM8K-TR rows, need {needed}.")

    dev_items = [valid_items[i] for i in indices[: cfg.n_fewshot_pool]]
    test_items = [valid_items[i] for i in indices[cfg.n_fewshot_pool : needed]]

    meta = {
        "dataset_id": cfg.dataset_id,
        "split_used": split_name,
        "total_valid_rows": len(valid_items),
        "n_fewshot_pool": len(dev_items),
        "n_test": len(test_items),
        "dataset_sha256": compute_dataset_sha256(test_items),
    }
    return test_items, dev_items, meta
