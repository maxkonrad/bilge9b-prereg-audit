from __future__ import annotations

import re

from .datasets_tr import CHOICE_LETTERS, GSM8KItem, MMLUItem

MMLU_HEADER = (
    "Aşağıdaki çoktan seçmeli soruyu okuyun ve doğru şıkkın harfini (A, B, C veya D) yazın."
)

GSM8K_HEADER = (
    'Aşağıdaki matematik problemini adım adım çözün ve en son satırda '
    '"Cevap: <sayı>" biçiminde nihai sonucu yazın.'
)


def _format_mmlu_question(item: MMLUItem, include_answer: bool) -> str:
    lines = [
        f"Soru: {item.question}",
        f"A) {item.choices[0]}",
        f"B) {item.choices[1]}",
        f"C) {item.choices[2]}",
        f"D) {item.choices[3]}",
    ]
    if include_answer:
        lines.append(f"Cevap: {CHOICE_LETTERS[item.answer_idx]}")
    else:
        lines.append("Cevap:")
    return "\n".join(lines)


def build_tr_mmlu_prompt(item: MMLUItem, dev_exemplars: list[MMLUItem], n_shots: int) -> str:
    """Build a raw base-model prompt for TR-MMLU (no chat template)."""
    blocks = [MMLU_HEADER]
    if n_shots > 0:
        for ex in dev_exemplars[:n_shots]:
            blocks.append(_format_mmlu_question(ex, include_answer=True))
    blocks.append(_format_mmlu_question(item, include_answer=False))
    return "\n\n".join(blocks)


def _format_number_clean(val: float) -> str:
    if abs(val - round(val)) < 1e-9:
        return str(int(round(val)))
    return f"{val:g}"


def _normalize_gsm8k_demo_solution(item: GSM8KItem) -> str:
    """Ensure every few-shot demonstration cleanly ends with `Cevap: <sayı>`."""
    sol = item.reference_solution.strip()
    # Replace #### marker with explicit Turkish "Cevap:" line
    sol = re.sub(r"####\s*[^\n]+", "", sol).strip()
    ans_str = _format_number_clean(item.reference_number)
    if not re.search(r"(?:^|\n)\s*Cevap\s*:", sol, re.IGNORECASE):
        sol = f"{sol}\nCevap: {ans_str}"
    return sol


def build_gsm8k_tr_prompt(item: GSM8KItem, dev_exemplars: list[GSM8KItem], n_shots: int) -> str:
    """Build a raw base-model prompt for GSM8K-TR (no chat template)."""
    blocks = [GSM8K_HEADER]
    if n_shots > 0:
        for ex in dev_exemplars[:n_shots]:
            demo_sol = _normalize_gsm8k_demo_solution(ex)
            blocks.append(f"Soru: {ex.question}\nÇözüm:\n{demo_sol}")
    blocks.append(f"Soru: {item.question}\nÇözüm:\n")
    return "\n\n".join(blocks)
