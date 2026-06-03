# make_deepseek_cot_v2_pro_max.py
# ------------------------------------------------------------
# V2 goal:
# 1) Use BOTH problem_ids_matched.csv and train.csv.
# 2) Focus on hard/low-solved types:
#    - bit_manipulation
#    - equation_numeric_deduce
#    - equation_numeric_guess
#    - cryptarithm_deduce
#    - cryptarithm_guess
# 3) Use deepseek-v4-pro only, with reasoning_effort="max" and thinking enabled.
# 4) First distill per-type universal "calculator-like" reasoning templates
#    from problem_ids_matched.csv, whose generated_cot already has useful style.
# 5) Then generate new structured CoT for target train.csv problems using:
#    problem type + distilled template + nearest reference examples + gold answer.
# 6) Export:
#    - v2_type_templates.json
#    - v2_hard_cot.csv
#    - v2_hard_cot.jsonl
#    - v2_sft_messages.jsonl
#    - v2_api_cache.jsonl
# ------------------------------------------------------------

import os
import re
import json
import time
import random
import hashlib
from pathlib import Path
from typing import Dict, List, Any, Optional

import pandas as pd
from tqdm import tqdm
from openai import OpenAI


# =========================
# 0. Paths and global config
# =========================

BASE_DIR = Path(r"E:\kaggle\NVIDIA\deepseekCot\v2")
PROBLEM_CSV = BASE_DIR / "problem_ids_matched.csv"
TRAIN_CSV = BASE_DIR / "train.csv"

# Use separate output files so this script can run in parallel with the old script safely.
OUT_TEMPLATE_JSON = BASE_DIR / "v3_focus_type_templates.json"
OUT_HARD_COT_CSV = BASE_DIR / "v3_focus_hard_cot.csv"
OUT_HARD_COT_JSONL = BASE_DIR / "v3_focus_hard_cot.jsonl"
OUT_SFT_JSONL = BASE_DIR / "v3_focus_sft_messages.jsonl"
CACHE_JSONL = BASE_DIR / "v3_focus_api_cache.jsonl"
CLASSIFY_CACHE_JSONL = BASE_DIR / "v3_focus_classify_cache.jsonl"
LABELED_TRAIN_CSV = BASE_DIR / "v3_focus_labeled_train.csv"

# Cheap model for classification / expensive model for template distillation and final CoT generation.
MODEL_PRO = os.environ.get("DEEPSEEK_PRO_MODEL", "deepseek-v4-pro")
MODEL_FLASH = os.environ.get("DEEPSEEK_FLASH_MODEL", "deepseek-v4-flash")
RANDOM_SEED = 42
SLEEP_SECONDS = 0.8
MAX_RETRIES = 6

# IMPORTANT:
# Start small to test cost and quality.
# After verifying output quality, increase TARGET_PER_TYPE.
# V3 focus: spend money on the least-solved / least-rule-found categories first.
# Bit manipulation is kept as optional and small because it is cheaper to solve/verify and the old run already covered many.
TARGET_PER_TYPE = {
    "cryptarithm_guess": 80,
    "cryptarithm_deduce": 180,
    "equation_numeric_guess": 100,
    "bit_manipulation": 40,
}

FOCUS_TYPES = {"cryptarithm_guess", "cryptarithm_deduce", "equation_numeric_guess"}
OPTIONAL_TYPES = {"bit_manipulation"}

# How many reference examples from problem_ids_matched.csv are used to distill one type template.
REFERENCE_EXAMPLES_PER_TYPE_FOR_TEMPLATE = {
    "cryptarithm_guess": 35,
    "cryptarithm_deduce": 35,
    "equation_numeric_guess": 30,
    "bit_manipulation": 16,
}

# How many reference examples are included when generating CoT for one target problem.
REFERENCE_EXAMPLES_PER_PROBLEM = {
    "cryptarithm_guess": 6,
    "cryptarithm_deduce": 6,
    "equation_numeric_guess": 5,
    "bit_manipulation": 3,
}

HARD_TYPES = set(TARGET_PER_TYPE.keys())
SUSPECT_GENERATED_OUTPUT_COLUMNS = {
    "v2_generated_cot",
    "v3_generated_cot",
    "answer_in_v2_cot",
    "answer_in_v3_cot",
    "old_generated_cot",
}

if not os.environ.get("DEEPSEEK_API_KEY"):
    raise RuntimeError('DEEPSEEK_API_KEY is not set. In PowerShell: $env:DEEPSEEK_API_KEY="sk-..."')

client = OpenAI(
    api_key=os.environ.get("DEEPSEEK_API_KEY"),
    base_url="https://api.deepseek.com",
)


# =========================
# 1. Utility functions
# =========================

def safe_str(x: Any) -> str:
    if pd.isna(x):
        return ""
    return str(x)


def normalize_type(x: Any) -> str:
    if pd.isna(x):
        return "unknown"
    s = str(x).strip().lower()
    s = s.replace(" ", "_").replace("-", "_")
    s = s.replace("(", "").replace(")", "")
    s = re.sub(r"_+", "_", s)
    return s


def save_jsonl(records: List[Dict[str, Any]], path: Path) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def append_jsonl(record: Dict[str, Any], path: Path) -> None:
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


def stable_hash(text: str) -> str:
    return hashlib.md5(text.encode("utf-8")).hexdigest()


def normalize_answer_text(x: Any) -> str:
    s = safe_str(x).strip()
    s = s.strip("`")
    if s.startswith(r"\boxed{") and s.endswith("}"):
        s = s[len(r"\boxed{"):-1]
    return s.strip()


def answer_match_candidates(x: Any) -> set[str]:
    s = normalize_answer_text(x)
    variants = {s}
    if s.endswith("}"):
        variants.add(s[:-1].strip())
    if s.endswith(r"\}"):
        variants.add(s[:-1].strip())
    return {v for v in variants if v}


def answer_text_matches(expected: Any, candidate: Any) -> bool:
    expected_variants = answer_match_candidates(expected)
    candidate_variants = answer_match_candidates(candidate)
    return bool(expected_variants & candidate_variants)


def extract_boxed_answers(text: str) -> List[str]:
    """Extract LaTeX boxed answers, tolerating answers that end with a backslash."""
    answers = []
    marker = r"\boxed{"
    start = 0
    while True:
        idx = text.find(marker, start)
        if idx < 0:
            break
        i = idx + len(marker)
        depth = 1
        buf = []
        while i < len(text):
            ch = text[i]
            if ch == "{":
                depth += 1
                buf.append(ch)
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    break
                buf.append(ch)
            else:
                buf.append(ch)
            i += 1

        if buf:
            answers.append("".join(buf).strip())
        start = max(i + 1, idx + len(marker))

    return answers


def extract_final_answer_candidates(cot: str) -> List[str]:
    candidates = []

    boxed = extract_boxed_answers(cot)
    if boxed:
        candidates.append(boxed[-1])

    final_sections = re.findall(
        r"\[Final Answer\]\s*(.*?)(?=\n\s*\[|$)",
        cot,
        flags=re.S | re.I,
    )
    if final_sections:
        candidates.append(final_sections[-1].strip().splitlines()[0].strip())

    answer_phrases = re.findall(
        r"(?im)^\s*the answer(?:[^\n]{0,120})?(?:is|:)\s*(.+?)\s*$",
        cot,
    )
    if answer_phrases:
        candidates.append(answer_phrases[-1].strip())

    non_empty_lines = [line.strip() for line in cot.splitlines() if line.strip()]
    if non_empty_lines:
        candidates.append(non_empty_lines[-1])

    return [c for c in candidates if c]


def answer_in_generated_cot(row: pd.Series) -> bool:
    answer = normalize_answer_text(row.get("answer", ""))
    cot = safe_str(row.get("generated_cot", ""))
    return bool(answer and answer in cot)


def cot_final_answer_matches(row: pd.Series) -> bool:
    answer = row.get("answer", "")
    cot = safe_str(row.get("generated_cot", ""))
    if not answer_in_generated_cot(row):
        return False
    if any(answer_text_matches(answer, c) for c in extract_final_answer_candidates(cot)):
        return True

    # Some cryptarithm answers contain literal braces, so \boxed{...} can be
    # syntactically unbalanced. In that case, require the expected answer to
    # appear immediately after the final boxed marker.
    marker = r"\boxed{"
    idx = cot.rfind(marker)
    expected = normalize_answer_text(answer)
    if idx >= 0 and expected:
        final_box_tail = cot[idx + len(marker):].strip()
        return expected in final_box_tail[:len(expected) + 8]

    return False


def extract_json(text: str) -> Any:
    """Best-effort JSON extraction for model outputs."""
    text = text.strip()
    try:
        return json.loads(text)
    except Exception:
        pass

    m = re.search(r"```json\s*(.*?)```", text, flags=re.S | re.I)
    if m:
        return json.loads(m.group(1).strip())

    # Try object first, then array.
    for pattern in [r"(\{.*\})", r"(\[.*\])"]:
        m = re.search(pattern, text, flags=re.S)
        if m:
            return json.loads(m.group(1).strip())

    raise ValueError(f"Cannot extract JSON from response prefix: {text[:500]}")

def call_deepseek_pro_max(
    messages: List[Dict[str, str]],
    max_tokens: int = 4096,
    cache_key: Optional[str] = None,
    stage: str = "unknown",
    meta: Optional[Dict[str, Any]] = None,
    thinking_enabled: bool = True,
    reasoning_effort: str = "max",
    response_format: Optional[Dict[str, str]] = None,
    model_name: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Unified DeepSeek caller.

    Important:
    - distill_template / classify_train_unknown can disable thinking to save cost and stabilize JSON.
    - generate_hard_cot can keep thinking enabled with reasoning_effort=max for quality.
    """
    meta = meta or {}
    last_error = None

    for attempt in range(MAX_RETRIES):
        try:
            kwargs = {
                "model": model_name or MODEL_PRO,
                "messages": messages,
                "stream": False,
                "max_tokens": max_tokens,
            }

            if thinking_enabled:
                kwargs["reasoning_effort"] = reasoning_effort
                kwargs["extra_body"] = {"thinking": {"type": "enabled"}}
            else:
                kwargs["extra_body"] = {"thinking": {"type": "disabled"}}

            if response_format is not None:
                kwargs["response_format"] = response_format

            response = client.chat.completions.create(**kwargs)

            msg = response.choices[0].message
            result = {
                "content": msg.content or "",
                "reasoning_content": getattr(msg, "reasoning_content", None),
                "model": response.model,
                "usage": response.usage.model_dump() if response.usage else None,
            }

            append_jsonl({
                "stage": stage,
                "cache_key": cache_key,
                "meta": meta,
                "result": result,
            }, CACHE_JSONL)

            return result

        except Exception as e:
            last_error = e
            wait = min(90, 2 ** attempt)
            print(f"[API ERROR] stage={stage}, attempt={attempt + 1}, wait={wait}s, error={e}")
            time.sleep(wait)

    raise RuntimeError(last_error)
# =========================
# 2. Load and merge data
# =========================
#distill_type_templates
def load_data() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    if not PROBLEM_CSV.exists():
        raise FileNotFoundError(f"Missing {PROBLEM_CSV}")
    if not TRAIN_CSV.exists():
        raise FileNotFoundError(f"Missing {TRAIN_CSV}")

    problem = pd.read_csv(PROBLEM_CSV)
    train = pd.read_csv(TRAIN_CSV)

    suspect_cols = sorted(SUSPECT_GENERATED_OUTPUT_COLUMNS & set(problem.columns))
    if suspect_cols:
        print("\n" + "=" * 72)
        print("[WARNING] problem_ids_matched.csv contains generated-output columns:")
        print(", ".join(suspect_cols))
        print("This may mean generated CoT was fed back as the reference source.")
        print("The script will continue, but please confirm the input file is intentional.")
        print("=" * 72 + "\n")

    required_problem = {"id", "prompt", "answer", "type", "generated_cot"}
    required_train = {"id", "prompt", "answer"}

    missing_problem = required_problem - set(problem.columns)
    missing_train = required_train - set(train.columns)
    if missing_problem:
        raise ValueError(f"problem_ids_matched.csv missing columns: {missing_problem}")
    if missing_train:
        raise ValueError(f"train.csv missing columns: {missing_train}")

    problem["id"] = problem["id"].astype(str)
    train["id"] = train["id"].astype(str)
    problem["type_norm"] = problem["type"].apply(normalize_type)
    problem["answer_in_generated_cot"] = problem.apply(answer_in_generated_cot, axis=1)
    problem["cot_final_answer_matches"] = problem.apply(cot_final_answer_matches, axis=1)

    # Merge type/generated_cot into train when IDs match.
    ref_cols = problem[["id", "type", "type_norm", "generated_cot"]].drop_duplicates("id")
    merged = train.merge(ref_cols, on="id", how="left")

    print("problem_ids_matched type distribution:")
    print(problem["type_norm"].value_counts())
    print("\ntrain total:", len(train))
    print("train rows with known type from problem_ids_matched:", merged["type_norm"].notna().sum())
    print_reference_pool_stats(problem)

    return problem, train, merged


# =========================
# 3. Reference selection
# =========================

def cot_style_score(row: pd.Series) -> float:
    """Find examples whose generated_cot looks like useful calculator-style templates."""
    cot = safe_str(row.get("generated_cot", ""))
    prompt = safe_str(row.get("prompt", ""))
    ans = safe_str(row.get("answer", ""))
    cot_l = cot.lower()

    score = 0.0

    # Good COT length: not empty, not insanely long.
    if 400 <= len(cot) <= 3500:
        score += 3.0
    elif 200 <= len(cot) < 400:
        score += 1.3
    elif 3500 < len(cot) <= 7000:
        score += 1.0

    # Calculator-like signals.
    signals = [
        "parse", "parsed", "step", "rule", "apply", "check", "verify",
        "therefore", "answer", "input", "output", "operator", "mapping",
        "hypothesis", "deduce", "pattern", "table", "convert", "binary",
    ]
    score += sum(0.25 for s in signals if s in cot_l)

    # Prefer medium-to-hard prompts.
    if 800 <= len(prompt) <= 5000:
        score += 1.5
    elif 400 <= len(prompt) < 800:
        score += 0.8

    # Ensure answer appears in cot when possible.
    if ans and ans in cot:
        score += 1.0

    return score


def print_reference_pool_stats(problem: pd.DataFrame) -> None:
    print("\nHard-type reference CoT quality stats:")
    for type_name in sorted(HARD_TYPES):
        sub = problem[problem["type_norm"] == type_name]
        if len(sub) == 0:
            print(f"  {type_name}: total=0")
            continue
        lens = sub["generated_cot"].fillna("").astype(str).str.len()
        answer_seen = int(sub["answer_in_generated_cot"].sum())
        final_match = int(sub["cot_final_answer_matches"].sum())
        print(
            f"  {type_name}: total={len(sub)}, "
            f"answer_in_cot={answer_seen}, "
            f"final_answer_match={final_match}, "
            f"filtered_out={len(sub) - final_match}, "
            f"cot_len_gt_1800={int((lens > 1800).sum())}"
        )


def choose_reference_examples(problem: pd.DataFrame, type_name: str, n: int) -> pd.DataFrame:
    sub = problem[problem["type_norm"] == type_name].copy()
    if len(sub) == 0:
        return sub
    if "cot_final_answer_matches" not in sub.columns:
        sub["cot_final_answer_matches"] = sub.apply(cot_final_answer_matches, axis=1)
    total = len(sub)
    sub = sub[sub["cot_final_answer_matches"]].copy()
    if len(sub) == 0:
        print(f"[WARN] No correct reference CoT for type {type_name}; using 0 / {total}.")
        return sub
    if len(sub) < n:
        print(f"[WARN] Only {len(sub)} correct reference CoT for type {type_name}; requested {n}.")
    sub["cot_style_score"] = sub.apply(cot_style_score, axis=1)
    sub = sub.sort_values("cot_style_score", ascending=False)
    return sub.head(min(n, len(sub))).copy()


def compact_reference(row: pd.Series, max_prompt: int = 1000, max_cot: Optional[int] = None) -> Dict[str, str]:
    # Keep the legacy key name for prompt compatibility, but do not truncate CoT.
    return {
        "id": safe_str(row["id"]),
        "type": safe_str(row.get("type_norm", row.get("type", ""))),
        "prompt_excerpt": safe_str(row["prompt"])[:max_prompt],
        "answer": safe_str(row["answer"]),
        "generated_cot_excerpt": safe_str(row.get("generated_cot", "")),
    }


# =========================
# 4. Distill universal templates
# =========================

def build_template_distill_prompt(type_name: str, examples: List[Dict[str, str]]) -> str:
    type_notes = {
        "bit_manipulation": "Infer reusable bit-level transformation procedures over 8-bit strings. Prefer table-like bit positions, masks, shifts, flips, rotations, XOR/NOT/AND/OR hypotheses, and verification on examples.",
        "equation_numeric_deduce": "Infer reusable equation transformation procedures. Parse left/right operands and operator, map symbols/numbers, deduce hidden operation patterns, then apply the same algorithm.",
        "equation_numeric_guess": "Infer robust hypothesis-generation procedures for numeric equation puzzles. Avoid fragile one-off formulas; emphasize candidate operations, consistency checks, and answer-conditioned verification.",
        "cryptarithm_deduce": "Infer symbolic cryptarithm procedures. Parse symbol equations into canonical variables, build symbol mappings, deduce hidden operations, test candidate rules against examples, then apply.",
        "cryptarithm_guess": "Infer conservative but useful hypothesis templates for hard cryptarithm guess puzzles. Focus on systematic search/check style, not unsupported stories.",
    }
    note = type_notes.get(type_name, "Infer reusable problem-solving templates.")

    return f"""
You are designing a reusable calculator-like reasoning template for a small model.

Problem type: {type_name}
Type-specific goal:
{note}

You are given several solved examples from an existing dataset. Their generated_cot is NOT traditional free-form chain-of-thought. It is closer to a calculator/program trace: parse fields, infer a reusable rule, plug in the current instance, verify, and output answer.

Your task:
Distill a UNIVERSAL SOLVING TEMPLATE for this problem type.
It should teach a small model how to act like a calculator for this type.

Important requirements:
1. Do NOT summarize individual examples only.
2. Find common reusable steps across the examples.
3. Write the template as structured procedural language.
4. Include placeholders such as <input>, <left>, <operator>, <right>, <mapping>, <rule>, <query>, <answer>.
5. Include verification checks against examples.
6. For hard types, include a "Hypothesis Search" section.
7. For uncertain rules, include a "Hypothesis Status" field, but still provide the best reusable procedure.
8. The output must be JSON only.

JSON format:
{{
  "problem_type": "{type_name}",
  "template_name": "...",
  "core_intuition": "...",
  "canonical_parse": ["...", "..."],
  "hypothesis_search": ["...", "..."],
  "calculator_trace_format": "...",
  "verification_checks": ["...", "..."],
  "failure_modes": ["...", "..."],
  "recommended_cot_style": "..."
}}

Solved reference examples:
{json.dumps(examples, ensure_ascii=False)}
""".strip()


def distill_type_templates(problem: pd.DataFrame) -> Dict[str, Dict[str, Any]]:
    templates = {}

    for type_name in HARD_TYPES:
        n = REFERENCE_EXAMPLES_PER_TYPE_FOR_TEMPLATE.get(type_name, 20)
        ref_df = choose_reference_examples(problem, type_name, n)
        examples = [compact_reference(row) for _, row in ref_df.iterrows()]

        print(f"\nDistilling template for {type_name}: {len(examples)} reference examples")

        prompt = build_template_distill_prompt(type_name, examples)
        messages = [
            {"role": "system", "content": "You are an expert at distilling reusable algorithmic reasoning templates. Return valid JSON only."},
            {"role": "user", "content": prompt},
        ]
        result = call_deepseek_pro_max(
            messages,
            max_tokens=2500,
            stage="distill_template",
            meta={"type": type_name, "num_examples": len(examples)},
            thinking_enabled=False,
            response_format={"type": "json_object"},
            model_name=MODEL_PRO,
        )

        try:
            parsed = extract_json(result["content"])
        except Exception as e:
            print(f"[TEMPLATE PARSE ERROR] type={type_name}, error={e}")
            parsed = {
                "problem_type": type_name,
                "template_name": "fallback_template",
                "core_intuition": result["content"][:2000],
                "canonical_parse": [],
                "hypothesis_search": [],
                "calculator_trace_format": "[Parse]\n...\n[Rule/Hypothesis]\n...\n[Apply]\n...\n[Verify]\n...\n[Final Answer]\n...",
                "verification_checks": [],
                "failure_modes": ["JSON parse failed"],
                "recommended_cot_style": "calculator-like structured trace",
            }

        templates[type_name] = parsed

        with open(OUT_TEMPLATE_JSON, "w", encoding="utf-8") as f:
            json.dump(templates, f, ensure_ascii=False, indent=2)

        time.sleep(SLEEP_SECONDS)

    return templates


# =========================
# 5. Classify train rows not matched by reference, only if needed
# =========================

def heuristic_type_from_prompt(prompt: str) -> str:
    p = prompt.lower()
    if "8-bit" in p or "binary" in p or "bit manipulation" in p:
        return "bit_manipulation"
    if "cryptarithm" in p:
        if "guess" in p:
            return "cryptarithm_guess"
        return "cryptarithm_deduce"
    if "secret set of transformation rules is applied to equations" in p:
        # Could be cryptarithm or equation numeric. If many symbol chars appear, prefer cryptarithm_deduce.
        symbol_chars = len(re.findall(r"[^a-zA-Z0-9\s.,:;!?()\[\]{}]", prompt))
        if symbol_chars > 30:
            return "cryptarithm_deduce"
        return "equation_numeric_deduce"
    if "equation" in p and "alice" in p:
        return "equation_numeric_deduce"
    return "unknown"


def build_type_classifier_prompt(items: List[Dict[str, str]]) -> str:
    return f"""
Classify each puzzle into one of the target hard types if possible.

Target hard types:
- bit_manipulation
- equation_numeric_deduce
- equation_numeric_guess
- cryptarithm_deduce
- cryptarithm_guess
- unknown

Definitions:
- bit_manipulation: binary strings, often 8-bit input/output transformations.
- cryptarithm_deduce: symbolic equations where characters/symbols stand for hidden values or operations; examples support deduction.
- cryptarithm_guess: symbolic cryptarithm-like puzzle where the exact rule is hard and may require hypothesis.
- equation_numeric_deduce: numeric/equation transformations where a rule can be deduced from examples.
- equation_numeric_guess: numeric/equation transformations where the rule is underdetermined and requires guessing/hypothesis.

Return valid JSON only.

JSON format:
{{
  "items": [
    {{"id": "...", "type_norm": "...", "confidence": "high/medium/low", "evidence": "short"}}
  ]
}}

Items:
{json.dumps(items, ensure_ascii=False)}
""".strip()



def load_classify_cache(path: Path) -> Dict[str, Dict[str, Any]]:
    """Load already finished classification results so the classification stage can resume."""
    out: Dict[str, Dict[str, Any]] = {}
    if not path.exists():
        return out
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            try:
                rec = json.loads(line)
                for item in rec.get("items", []):
                    item_id = safe_str(item.get("id"))
                    if item_id:
                        out[item_id] = item
            except Exception:
                pass
    return out

def classify_unknown_train_rows(merged: pd.DataFrame) -> pd.DataFrame:
    """
    Resume-friendly labeling step.
    - Existing matched types are used directly.
    - Cheap heuristic labels obvious rows.
    - Remaining unknown rows are classified with MODEL_FLASH, and each batch is appended to CLASSIFY_CACHE_JSONL.
    - The labeled merged table is saved to LABELED_TRAIN_CSV after every batch.
    """
    if LABELED_TRAIN_CSV.exists():
        print(f"\nLoading existing labeled train cache: {LABELED_TRAIN_CSV}")
        cached = pd.read_csv(LABELED_TRAIN_CSV)
        cached["id"] = cached["id"].astype(str)
        return cached

    merged = merged.copy()
    merged["type_norm"] = merged["type_norm"].fillna("unknown")

    # 1) Cheap heuristic pass.
    mask_unknown = merged["type_norm"].eq("unknown")
    merged.loc[mask_unknown, "type_norm"] = merged.loc[mask_unknown, "prompt"].apply(lambda x: heuristic_type_from_prompt(safe_str(x)))

    # 2) Load previous flash classification cache, if any.
    cached_items = load_classify_cache(CLASSIFY_CACHE_JSONL)
    if cached_items:
        print(f"Loaded cached classification items: {len(cached_items)}")
        cdf = pd.DataFrame(list(cached_items.values()))
        cdf["id"] = cdf["id"].astype(str)
        cdf["type_norm_pred"] = cdf["type_norm"].apply(normalize_type)
        merged = merged.merge(cdf[["id", "type_norm_pred", "confidence", "evidence"]], on="id", how="left")
        pred_mask = merged["type_norm"].eq("unknown") & merged["type_norm_pred"].notna()
        merged.loc[pred_mask, "type_norm"] = merged.loc[pred_mask, "type_norm_pred"]

    still_unknown = merged[merged["type_norm"].eq("unknown")].copy()
    if len(still_unknown) == 0:
        merged.to_csv(LABELED_TRAIN_CSV, index=False, encoding="utf-8-sig")
        return merged

    print(f"Need FLASH classification for still-unknown rows: {len(still_unknown)}")

    rows = still_unknown[["id", "prompt", "answer"]].to_dict("records")
    batch_size = 30

    for i in tqdm(range(0, len(rows), batch_size), desc="Classify unknown train rows with flash"):
        batch = rows[i:i + batch_size]
        compact = []
        for r in batch:
            compact.append({
                "id": safe_str(r["id"]),
                "prompt_excerpt": safe_str(r["prompt"])[:1200],
                "answer": safe_str(r["answer"]),
            })
        messages = [
            {"role": "system", "content": "You classify puzzles cheaply and reliably. Return valid JSON only."},
            {"role": "user", "content": build_type_classifier_prompt(compact)},
        ]
        result = call_deepseek_pro_max(
            messages,
            max_tokens=1800,
            stage="classify_train_unknown_flash",
            meta={"start": i, "count": len(batch)},
            thinking_enabled=False,
            response_format={"type": "json_object"},
            model_name=MODEL_FLASH,
        )
        try:
            parsed = extract_json(result["content"])
            items = parsed.get("items", [])
            append_jsonl({"stage": "classify_train_unknown_flash", "start": i, "items": items}, CLASSIFY_CACHE_JSONL)

            cdf = pd.DataFrame(items)
            if len(cdf):
                cdf["id"] = cdf["id"].astype(str)
                cdf["type_norm_pred"] = cdf["type_norm"].apply(normalize_type)
                # Merge/update without multiplying columns repeatedly.
                pred_map = dict(zip(cdf["id"], cdf["type_norm_pred"]))
                conf_map = dict(zip(cdf["id"], cdf.get("confidence", pd.Series([""] * len(cdf)))))
                ev_map = dict(zip(cdf["id"], cdf.get("evidence", pd.Series([""] * len(cdf)))))
                for idx, rr in merged[merged["type_norm"].eq("unknown")].iterrows():
                    rid = safe_str(rr["id"])
                    if rid in pred_map:
                        merged.at[idx, "type_norm"] = pred_map[rid]
                        merged.at[idx, "confidence"] = conf_map.get(rid, "")
                        merged.at[idx, "evidence"] = ev_map.get(rid, "")

            merged.to_csv(LABELED_TRAIN_CSV, index=False, encoding="utf-8-sig")

        except Exception as e:
            print(f"[CLASSIFY PARSE ERROR] batch_start={i}, error={e}")
        time.sleep(SLEEP_SECONDS)

    merged.to_csv(LABELED_TRAIN_CSV, index=False, encoding="utf-8-sig")
    return merged


# =========================
# 6. Target selection from train.csv
# =========================

def target_selection_score(row: pd.Series) -> float:
    prompt = safe_str(row["prompt"])
    answer = safe_str(row["answer"])
    t = safe_str(row["type_norm"])
    cot = safe_str(row.get("generated_cot", ""))

    score = 0.0
    if 700 <= len(prompt) <= 4500:
        score += 2.0
    elif 300 <= len(prompt) < 700:
        score += 0.8
    elif 4500 < len(prompt) <= 8000:
        score += 0.8

    if answer and 1 <= len(answer) <= 120:
        score += 1.0

    # Prefer rows with existing generated_cot because it can serve as anchor.
    if len(cot) >= 200:
        score += 1.5

    # V3 focus bonus. Spend most budget on low-rule-found categories.
    if t == "cryptarithm_guess":
        score += 4.0
    elif t == "cryptarithm_deduce":
        score += 3.6
    elif t == "equation_numeric_guess":
        score += 3.2
    elif t == "bit_manipulation":
        score += 0.8

    return score


def select_train_targets(merged: pd.DataFrame) -> pd.DataFrame:
    parts = []
    for t, n in TARGET_PER_TYPE.items():
        sub = merged[merged["type_norm"] == t].copy()
        if len(sub) == 0:
            print(f"[WARN] No train rows for type {t}")
            continue
        sub["target_score"] = sub.apply(target_selection_score, axis=1)
        sub = sub.sort_values("target_score", ascending=False)
        chosen = sub.head(min(n, len(sub))).copy()
        parts.append(chosen)
        print(f"Target {t}: choose {len(chosen)} / {len(sub)}")

    if not parts:
        raise RuntimeError("No target rows selected. Check type labels and CSV files.")

    out = pd.concat(parts, ignore_index=True).drop_duplicates("id")
    return out.reset_index(drop=True)


# =========================
# 7. Nearest reference examples
# =========================

def tokenize_for_overlap(text: str) -> set:
    # Simple cheap lexical overlap. Good enough for picking few references.
    toks = re.findall(r"[A-Za-z0-9_]+|[^\w\s]", text.lower())
    return set(toks)


def pick_nearest_references(problem: pd.DataFrame, row: pd.Series, k: int) -> List[Dict[str, str]]:
    t = safe_str(row["type_norm"])
    sub = problem[problem["type_norm"] == t].copy()
    if len(sub) == 0:
        return []
    if "cot_final_answer_matches" not in sub.columns:
        sub["cot_final_answer_matches"] = sub.apply(cot_final_answer_matches, axis=1)
    sub = sub[sub["cot_final_answer_matches"]].copy()
    if len(sub) == 0:
        return []

    query_toks = tokenize_for_overlap(safe_str(row["prompt"])[:4000])

    def overlap_score(r: pd.Series) -> float:
        pt = tokenize_for_overlap(safe_str(r["prompt"])[:4000])
        if not pt:
            return 0.0
        inter = len(query_toks & pt)
        union = len(query_toks | pt)
        return inter / max(1, union) + 0.15 * cot_style_score(r)

    sub["near_score"] = sub.apply(overlap_score, axis=1)
    sub = sub.sort_values("near_score", ascending=False).head(k)
    return [compact_reference(r, max_prompt=900) for _, r in sub.iterrows()]


# =========================
# 8. Generate calculator-like CoT for targets
# =========================

def build_cot_generation_prompt(
    row: pd.Series,
    type_template: Dict[str, Any],
    references: List[Dict[str, str]],
) -> str:
    type_name = safe_str(row["type_norm"])
    prompt = safe_str(row["prompt"])
    answer = safe_str(row["answer"])
    old_cot = safe_str(row.get("generated_cot", ""))

    hard_priority = ""
    if type_name in {"cryptarithm_guess", "cryptarithm_deduce", "equation_numeric_guess"}:
        hard_priority = """
SPECIAL PRIORITY FOR THIS TYPE:
This is one of the least solved categories. Spend extra effort forming a reusable hypothesis, but be honest about hypothesis status.
You MUST try to infer a general solving procedure from the references and the current examples.
Do not write vague filler. Build a calculator-like trace with parse tables, mappings, candidate rule, checks, and application.
""".strip()
    elif type_name == "bit_manipulation":
        hard_priority = """
SPECIAL PRIORITY FOR BIT MANIPULATION:
Think in bit positions and transformations, but do NOT enumerate all possible Boolean formulas.
Use this short candidate order only: identity, NOT, shift left/right by 1, rotate left/right by 1 or 2, reverse bits, XOR constant mask, AND/OR constant mask, fixed bit permutation.
If none fits exactly, choose the simplest checked hypothesis and keep the final trace concise.
""".strip()
    else:
        hard_priority = """
SPECIAL PRIORITY:
Infer a reusable equation/numeric transformation procedure, not a one-off explanation.
""".strip()

    return f"""
You are generating calculator-like CoT training data for a small reasoning model.
Use DeepSeek's internal thinking to solve, but put the TRAINING TRACE in the final content.

CRITICAL OUTPUT BUDGET:
Do not spend all output budget on hidden reasoning. The visible final content is what will be used for training.
Keep the visible training trace concise but complete, usually 600-1400 words.
If search is long, summarize failed candidates instead of enumerating every failed path.
Always output all required sections, especially [Final Answer].

Known problem type: {type_name}

{hard_priority}

The desired style is NOT traditional free-form chain-of-thought.
It should look like a procedural calculator/program trace:
- parse the problem into canonical fields,
- infer or state a reusable rule/hypothesis,
- apply the rule to the query,
- verify against examples when possible,
- output the final answer exactly.

You are given:
1. a distilled universal template for this type,
2. several reference examples from the refined dataset,
3. the current puzzle,
4. the gold answer.

Important rules:
1. The final answer MUST exactly match the gold answer.
2. Do NOT mention "gold answer", "provided answer", or "label".
3. Do NOT fabricate certainty. If the rule is a hypothesis, mark it as Hypothesis Status: plausible / weak / checked.
4. But do try hard to find a reusable general rule, especially for cryptarithm_guess, cryptarithm_deduce, and equation_numeric_guess.
5. Avoid vague filler such as "the examples define a pattern" alone. You need a useful template-like trace.
6. Preserve exact symbols, slashes, backslashes, quotes, and spacing in the final answer.
7. Return only the training trace. No JSON. No markdown code fence.

Required output format:
[Problem Type]
{type_name}

[Template Used]
Briefly state the reusable solving template.

[Parse]
Write a canonical parse of the current puzzle. Use tables/lists if helpful.

[Rule / Hypothesis]
State the inferred reusable rule or hypothesis. For hard cases, include candidate rule and confidence.

[Verification]
Check the rule/hypothesis against the visible examples as much as possible.

[Apply]
Apply the rule/hypothesis to the query step by step in a calculator-like way.

[Final Answer]
{answer}

Distilled universal template:
{json.dumps(type_template, ensure_ascii=False)}

Reference examples:
{json.dumps(references, ensure_ascii=False)}

Current puzzle:
{prompt}

Existing generated_cot from refined data if available:
{old_cot[:3000]}

Final answer to preserve exactly:
{answer}
""".strip()


def generate_cot_for_row(problem: pd.DataFrame, templates: Dict[str, Dict[str, Any]], row: pd.Series) -> Dict[str, Any]:
    type_name = safe_str(row["type_norm"])
    k = REFERENCE_EXAMPLES_PER_PROBLEM.get(type_name, 4)
    refs = pick_nearest_references(problem, row, k)
    template = templates.get(type_name, {})

    messages = [
        {
            "role": "system",
            "content": (
                "You are an expert puzzle solver and data generator. "
                "You produce calculator-like supervised reasoning traces, not vague prose. "
                "Use careful internal reasoning, but the final content must be a clean training trace."
            ),
        },
        {
            "role": "user",
            "content": build_cot_generation_prompt(row, template, refs),
        },
    ]

    cache_key = stable_hash(type_name + "\n" + safe_str(row["id"]) + "\n" + safe_str(row["prompt"]))
    # Use pro for true reasoning/generation.
    # The three focus types get pro+max; optional bit manipulation is cheaper and constrained to avoid empty content.
    if type_name in FOCUS_TYPES:
        max_tokens = 12000
        thinking_enabled = True
        reasoning_effort = "max"
    elif type_name == "bit_manipulation":
        max_tokens = 4500
        thinking_enabled = False
        reasoning_effort = "high"
    else:
        max_tokens = 8000
        thinking_enabled = True
        reasoning_effort = "high"

    result = call_deepseek_pro_max(
        messages,
        max_tokens=max_tokens,
        cache_key=cache_key,
        stage="generate_hard_cot_pro",
        meta={"id": safe_str(row["id"]), "type": type_name},
        thinking_enabled=thinking_enabled,
        reasoning_effort=reasoning_effort,
        model_name=MODEL_PRO,
    )
    content = result["content"]
    answer = safe_str(row["answer"])

    return {
        "id": safe_str(row["id"]),
        "prompt": safe_str(row["prompt"]),
        "answer": answer,
        "type_norm": type_name,
        "source_type": safe_str(row.get("type", "")),
        "old_generated_cot": safe_str(row.get("generated_cot", "")),
        "v2_generated_cot": content,
        "answer_in_v2_cot": answer in content if answer else False,
        "model": result.get("model", MODEL_PRO),
        "usage": result.get("usage"),
    }


# =========================
# 9. Export SFT messages
# =========================

def export_sft_messages(records: List[Dict[str, Any]]) -> None:
    system_prompt = (
        "You are a careful puzzle-solving assistant. "
        "For hard hidden-rule puzzles, use a calculator-like structured trace: "
        "parse, infer rule/hypothesis, verify, apply, and provide the final answer."
    )

    with open(OUT_SFT_JSONL, "w", encoding="utf-8") as f:
        for r in records:
            if not safe_str(r.get("prompt")) or not safe_str(r.get("v2_generated_cot")):
                continue
            item = {
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": safe_str(r["prompt"])},
                    {"role": "assistant", "content": safe_str(r["v2_generated_cot"])},
                ],
                "metadata": {
                    "id": safe_str(r.get("id")),
                    "type": safe_str(r.get("type_norm")),
                    "answer": safe_str(r.get("answer")),
                },
            }
            f.write(json.dumps(item, ensure_ascii=False) + "\n")


# =========================
# 10. Main
# =========================

def main() -> None:
    random.seed(RANDOM_SEED)
    BASE_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Using MODEL_FLASH for classification: {MODEL_FLASH}")
    print(f"Using MODEL_PRO for template/generation: {MODEL_PRO}")
    print(f"Focused target types: {TARGET_PER_TYPE}")

    problem, train, merged = load_data()

    # Keep only hard types in reference problem data.
    problem_hard = problem[problem["type_norm"].isin(HARD_TYPES)].copy()
    if len(problem_hard) == 0:
        raise RuntimeError("No hard-type examples found in problem_ids_matched.csv")

    # 1) Distill/reuse type templates.
    if OUT_TEMPLATE_JSON.exists():
        print(f"\nLoading existing templates: {OUT_TEMPLATE_JSON}")
        with open(OUT_TEMPLATE_JSON, "r", encoding="utf-8") as f:
            templates = json.load(f)
    else:
        templates = distill_type_templates(problem_hard)

    # 2) Bring type labels into train. Classify unknown if necessary.
    merged = classify_unknown_train_rows(merged)

    print("\nMerged train type distribution after labeling:")
    print(merged["type_norm"].value_counts())

    # 3) Select target rows from train for focused hard-type COT generation.
    targets = select_train_targets(merged)
    print("\nSelected target distribution:")
    print(targets["type_norm"].value_counts())

    # 4) Generate V2 calculator-like CoT.
    # 4) Generate V2 calculator-like CoT.
    records = []
    done_ids = set()

    # Resume from existing output if available, to avoid paying twice.
    if OUT_HARD_COT_JSONL.exists():
        print(f"\nResuming from existing file: {OUT_HARD_COT_JSONL}")
        with open(OUT_HARD_COT_JSONL, "r", encoding="utf-8") as f:
            for line in f:
                try:
                    old = json.loads(line)
                    if safe_str(old.get("v2_generated_cot")):
                        records.append(old)
                        done_ids.add(safe_str(old.get("id")))
                except Exception:
                    pass

        print(f"Already generated rows: {len(done_ids)}")

    todo_targets = targets[~targets["id"].astype(str).isin(done_ids)].copy()
    print(f"Remaining rows to generate: {len(todo_targets)}")

    for _, row in tqdm(todo_targets.iterrows(), total=len(todo_targets), desc="Generate V2 hard CoT"):
        try:
            rec = generate_cot_for_row(problem_hard, templates, row)
        except Exception as e:
            print(f"[GENERATE ERROR] id={safe_str(row.get('id'))}, type={safe_str(row.get('type_norm'))}, error={e}")
            rec = {
                "id": safe_str(row.get("id")),
                "prompt": safe_str(row.get("prompt")),
                "answer": safe_str(row.get("answer")),
                "type_norm": safe_str(row.get("type_norm")),
                "source_type": safe_str(row.get("type", "")),
                "old_generated_cot": safe_str(row.get("generated_cot", "")),
                "v2_generated_cot": "",
                "answer_in_v2_cot": False,
                "error": str(e),
            }
        records.append(rec)
#max_tokens=6000
        # Save incrementally so an interruption does not lose everything.
        pd.DataFrame(records).to_csv(OUT_HARD_COT_CSV, index=False, encoding="utf-8-sig")
        save_jsonl(records, OUT_HARD_COT_JSONL)
        export_sft_messages(records)

        time.sleep(SLEEP_SECONDS)

    # 5) Final save and quick report.
    out_df = pd.DataFrame(records)
    out_df.to_csv(OUT_HARD_COT_CSV, index=False, encoding="utf-8-sig")
    save_jsonl(records, OUT_HARD_COT_JSONL)
    export_sft_messages(records)

    print(f"\nSaved: {OUT_TEMPLATE_JSON}")
    print(f"Saved: {OUT_HARD_COT_CSV}")
    print(f"Saved: {OUT_HARD_COT_JSONL}")
    print(f"Saved: {OUT_SFT_JSONL}")

    print("\nAnswer check:")
    print(out_df["answer_in_v2_cot"].value_counts(dropna=False))

    bad = out_df[~out_df["answer_in_v2_cot"].fillna(False)]
    if len(bad) > 0:
        print("\nRows where answer is not found in generated CoT, inspect these:")
        print(bad[["id", "type_norm", "answer"]].head(30).to_string(index=False))


if __name__ == "__main__":
    main()
