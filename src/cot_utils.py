"""Shared utilities for CoT formatting, type normalization, and answer evaluation."""

from __future__ import annotations

import math
import re
from typing import Any

import pandas as pd

PROMPT_SUFFIX = (
    "\nPlease put your final answer inside `\\boxed{}`. "
    "For example: `\\boxed{your answer}`"
)


def safe_str(value: Any) -> str:
    """Convert any scalar value (including NaN) safely to string."""
    if pd.isna(value):
        return ""
    return str(value)


def normalize_type(value: Any) -> str:
    """Normalize puzzle type names into snake_case identifiers."""
    if pd.isna(value):
        return "unknown"
    text = str(value).strip().lower()
    text = text.replace(" ", "_").replace("-", "_")
    text = text.replace("(", "").replace(")", "")
    return re.sub(r"_+", "_", text)


def strip_boxed_balanced(text: str) -> str:
    """Remove all `\\boxed{...}` spans cleanly, respecting nested braces."""
    marker = "\\boxed{"
    out: list[str] = []
    i = 0
    n = len(text)
    while i < n:
        if text.startswith(marker, i):
            j = i + len(marker)
            depth = 1
            while j < n and depth > 0:
                if text[j] == "{":
                    depth += 1
                elif text[j] == "}":
                    depth -= 1
                j += 1
            i = j
        else:
            out.append(text[i])
            i += 1
    return "".join(out)


def format_assistant_cot(cot: str, answer: str) -> str:
    """Normalize mixed Tong-style and V3-style CoTs into unified SFT assistant targets.

    Handles both:
    - Tong-style traces that already end with `</think>\\n\\boxed{...}`
    - DeepSeek V3 structured traces that end with `[Final Answer]\\n...`
    """
    text = str(cot).rstrip()
    if "</think>" in text:
        think_body = text.rsplit("</think>", 1)[0].rstrip()
    else:
        think_body = re.sub(r"\n*\[Final Answer\][\s\S]*$", "", text).rstrip()

    think_body = strip_boxed_balanced(think_body).rstrip()
    return f"{think_body}\n</think>\n\\boxed{{{answer}}}"


def extract_final_answer(text: str | None) -> str:
    """Extract the final answer from model output using competition priority rules."""
    if text is None:
        return "NOT_FOUND"

    # Match Kaggle evaluation metric logic: extract \boxed{...} (or unclosed tail)
    matches = re.findall(r"\\boxed\{([^}]*)(?:\}|$)", text)
    if matches:
        non_empty = [m.strip() for m in matches if m.strip()]
        return non_empty[-1] if non_empty else matches[-1].strip()

    fallback_patterns = [
        r"The final answer is:\s*([^\n]+)",
        r"Final answer is:\s*([^\n]+)",
        r"Final answer\s*[:：]\s*([^\n]+)",
        r"final answer\s*[:：]\s*([^\n]+)",
    ]
    for pattern in fallback_patterns:
        found = re.findall(pattern, text, re.IGNORECASE)
        if found:
            return found[-1].strip()

    num_matches = re.findall(r"-?\d+(?:\.\d+)?", text)
    if num_matches:
        return num_matches[-1]

    lines = [line.strip() for line in text.splitlines() if line.strip()]
    return lines[-1] if lines else "NOT_FOUND"


def verify_answer(stored_answer: str, predicted: str) -> bool:
    """Verify prediction against ground truth (exact string or 1e-2 relative tolerance)."""
    stored_clean = str(stored_answer).strip()
    pred_clean = str(predicted).strip()

    try:
        stored_num = float(stored_clean)
        pred_num = float(pred_clean)
        return math.isclose(stored_num, pred_num, rel_tol=1e-2, abs_tol=1e-5)
    except Exception:
        return pred_clean.lower() == stored_clean.lower()
