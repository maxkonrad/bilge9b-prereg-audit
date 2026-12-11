from __future__ import annotations

import math
import re
from dataclasses import dataclass

# Matches numbers such as:
# -1.250,50 | 1,250.50 | 1.250 | 3,14 | 42 | 3/4
_NUMBER_TOKEN_RE = re.compile(
    r"[-+]?(?:\d{1,3}(?:[.,]\d{3})+|\d+)(?:[.,]\d+)?(?:/\d+)?"
)

_STRICT_PATTERNS = [
    re.compile(r"####\s*([^\n]+)", re.IGNORECASE),
    re.compile(r"(?:^|\n)\s*(?:nihai\s+)?(?:cevap|sonuç|yanıt)\s*[:=]\s*([^\n]+)", re.IGNORECASE),
    re.compile(r"\\boxed\{([^}]+)\}", re.IGNORECASE),
]


@dataclass(frozen=True)
class ParsedAnswer:
    value: float | None
    raw_match: str | None
    mode: str  # "strict", "fallback", or "none"


def normalize_turkish_number(token: str) -> float | None:
    """Parse Turkish and international numeric formats into a float.

    Examples:
        "1.250"      -> 1250.0  (Turkish thousand separator)
        "1.250,75"   -> 1250.75 (Turkish thousand + decimal)
        "1,250.75"   -> 1250.75 (English thousand + decimal)
        "1,250"      -> 1250.0  (English thousand separator)
        "3,5"        -> 3.5     (Turkish decimal comma)
        "3/4"        -> 0.75
    """
    s = token.strip().replace(" ", "").replace("\u00a0", "")
    if not s:
        return None

    # Handle simple fractions like "3/4"
    if "/" in s:
        parts = s.split("/")
        if len(parts) == 2:
            num = normalize_turkish_number(parts[0])
            den = normalize_turkish_number(parts[1])
            if num is not None and den is not None and den != 0:
                return num / den
        return None

    sign = 1.0
    if s.startswith("-"):
        sign = -1.0
        s = s[1:]
    elif s.startswith("+"):
        s = s[1:]

    has_dot = "." in s
    has_comma = "," in s

    if has_dot and has_comma:
        # Whichever appears last is the decimal separator
        if s.rfind(",") > s.rfind("."):
            # Turkish style: 1.234,56
            s = s.replace(".", "").replace(",", ".")
        else:
            # English style: 1,234.56
            s = s.replace(",", "")
    elif has_comma:
        # Check if comma is a thousand separator (e.g., 1,250 or 1,250,000)
        parts = s.split(",")
        if len(parts) > 1 and all(len(p) == 3 for p in parts[1:]) and 1 <= len(parts[0]) <= 3:
            s = "".join(parts)
        else:
            # Turkish decimal comma (e.g., 3,5 or 12,25)
            s = s.replace(",", ".")
    elif has_dot:
        # Check if dot is a Turkish thousand separator (e.g., 1.250 or 1.250.000)
        parts = s.split(".")
        if len(parts) > 1 and all(len(p) == 3 for p in parts[1:]) and 1 <= len(parts[0]) <= 3:
            # Ambiguous for 1.250 vs 1.250 (3 decimals): in GSM8K grade-school math,
            # integer totals like 1.200 / 2.500 TL are vastly more common in Turkish text.
            # Keep as integer thousand separator if parts[0] != "0".
            if parts[0] != "0":
                s = "".join(parts)

    try:
        val = float(s) * sign
        return val if math.isfinite(val) else None
    except ValueError:
        return None


def _extract_last_number(segment: str) -> tuple[float | None, str | None]:
    matches = _NUMBER_TOKEN_RE.findall(segment)
    for raw in reversed(matches):
        val = normalize_turkish_number(raw)
        if val is not None:
            return val, raw
    return None, None


def extract_gsm8k_answer(text: str) -> ParsedAnswer:
    """Extract the final numerical answer from a Turkish GSM8K generation."""
    if not text or not text.strip():
        return ParsedAnswer(value=None, raw_match=None, mode="none")

    # 1. Strict extraction (Cevap:, ####, \boxed{})
    for pattern in _STRICT_PATTERNS:
        matches = list(pattern.finditer(text))
        if matches:
            candidate_line = matches[-1].group(1)
            # First try the first number right after "Cevap:" (handles "Cevap: 42 TL (toplam)")
            nums = _NUMBER_TOKEN_RE.findall(candidate_line)
            if nums:
                val = normalize_turkish_number(nums[0])
                if val is not None:
                    return ParsedAnswer(value=val, raw_match=nums[0], mode="strict")

    # 2. Fallback: last numeric token in the entire completion
    val, raw = _extract_last_number(text)
    if val is not None:
        return ParsedAnswer(value=val, raw_match=raw, mode="fallback")

    return ParsedAnswer(value=None, raw_match=None, mode="none")


def extract_reference_number(answer_text: str) -> float | None:
    """Extract the ground-truth numerical answer from a GSM8K-TR dataset reference string."""
    parsed = extract_gsm8k_answer(answer_text)
    return parsed.value


def numbers_match(pred: float | None, ref: float | None, tol: float = 1e-4) -> bool:
    if pred is None or ref is None:
        return False
    return math.isclose(pred, ref, rel_tol=0.0, abs_tol=tol)


def detect_repetition_loop(text: str, ngram_size: int = 8, min_repeats: int = 3) -> bool:
    """Detect degenerate repetitive loops common in quantized or base-model generations."""
    if not text:
        return False

    # Line-level repetition check
    lines = [ln.strip() for ln in text.splitlines() if len(ln.strip()) >= 12]
    if len(lines) >= min_repeats:
        counts: dict[str, int] = {}
        for ln in lines:
            counts[ln] = counts.get(ln, 0) + 1
            if counts[ln] >= min_repeats:
                return True

    # Word n-gram repetition check
    words = text.split()
    if len(words) < ngram_size * min_repeats:
        return False
    ngram_counts: dict[tuple[str, ...], int] = {}
    for i in range(len(words) - ngram_size + 1):
        ng = tuple(words[i : i + ngram_size])
        ngram_counts[ng] = ngram_counts.get(ng, 0) + 1
        if ngram_counts[ng] >= min_repeats:
            return True
    return False
