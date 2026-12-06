"""Generate structured calculator-like CoT traces for hard puzzle categories using DeepSeek.

Pipeline:
1. Load reference CoT dataset and competition `train.csv`.
2. Distill per-type universal calculator-style reasoning templates using DeepSeek Pro.
3. Classify unmatched `train.csv` rows via heuristics + DeepSeek Flash.
4. Select high-value hard-type targets (`cryptarithm_guess`, `cryptarithm_deduce`,
   `equation_numeric_guess`, `bit_manipulation`).
5. Generate structured CoT traces with DeepSeek Pro (`reasoning_effort="max"`)
   and export CSV/JSONL/SFT artifacts incrementally with resume support.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd
from openai import OpenAI
from tqdm import tqdm

from cot_utils import normalize_type, safe_str

DEFAULT_TARGET_PER_TYPE = {
    "cryptarithm_guess": 80,
    "cryptarithm_deduce": 180,
    "equation_numeric_guess": 100,
    "bit_manipulation": 40,
}

FOCUS_TYPES = {"cryptarithm_guess", "cryptarithm_deduce", "equation_numeric_guess"}

REFERENCE_EXAMPLES_PER_TYPE_FOR_TEMPLATE = {
    "cryptarithm_guess": 35,
    "cryptarithm_deduce": 35,
    "equation_numeric_guess": 30,
    "bit_manipulation": 16,
}

REFERENCE_EXAMPLES_PER_PROBLEM = {
    "cryptarithm_guess": 6,
    "cryptarithm_deduce": 6,
    "equation_numeric_guess": 5,
    "bit_manipulation": 3,
}

RANDOM_SEED = 42
SLEEP_SECONDS = 0.8
MAX_RETRIES = 6


def get_client() -> OpenAI:
    """Create DeepSeek OpenAI-compatible client from environment variable."""
    api_key = os.environ.get("DEEPSEEK_API_KEY")
    if not api_key:
        raise RuntimeError(
            "DEEPSEEK_API_KEY is not set. Export it in your shell before running."
        )
    return OpenAI(api_key=api_key, base_url="https://api.deepseek.com")


def save_jsonl(records: List[Dict[str, Any]], path: Path) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def append_jsonl(record: Dict[str, Any], path: Path) -> None:
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


def stable_hash(text: str) -> str:
    return hashlib.md5(text.encode("utf-8")).hexdigest()


def extract_json(text: str) -> Any:
    """Best-effort JSON extraction for model outputs."""
    text = text.strip()
    try:
        return json.loads(text)
    except Exception:
        pass

    match = re.search(r"```json\s*(.*?)```", text, flags=re.S | re.I)
    if match:
        return json.loads(match.group(1).strip())

    for pattern in (r"(\{.*\})", r"(\[.*\])"):
        match = re.search(pattern, text, flags=re.S)
        if match:
            return json.loads(match.group(1).strip())

    raise ValueError(f"Cannot extract JSON from response prefix: {text[:500]}")


def call_deepseek(
    client: OpenAI,
    cache_jsonl: Path,
    messages: List[Dict[str, str]],
    model_name: str,
    max_tokens: int = 4096,
    cache_key: Optional[str] = None,
    stage: str = "unknown",
    meta: Optional[Dict[str, Any]] = None,
    thinking_enabled: bool = True,
    reasoning_effort: str = "max",
    response_format: Optional[Dict[str, str]] = None,
) -> Dict[str, Any]:
    """Unified DeepSeek chat completion wrapper with retry and JSONL caching."""
    meta = meta or {}
    last_error: Optional[Exception] = None

    for attempt in range(MAX_RETRIES):
        try:
            kwargs: Dict[str, Any] = {
                "model": model_name,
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
            append_jsonl(
                {
                    "stage": stage,
                    "cache_key": cache_key,
                    "meta": meta,
                    "result": result,
                },
                cache_jsonl,
            )
            return result
        except Exception as exc:
            last_error = exc
            wait = min(90, 2**attempt)
            print(f"[API ERROR] stage={stage}, attempt={attempt + 1}, wait={wait}s, error={exc}")
            time.sleep(wait)

    raise RuntimeError(last_error)


def load_data(problem_csv: Path, train_csv: Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load reference CoT table and raw competition train.csv, then left-join on ID."""
    if not problem_csv.exists():
        raise FileNotFoundError(f"Missing reference CoT CSV: {problem_csv}")
    if not train_csv.exists():
        raise FileNotFoundError(f"Missing train CSV: {train_csv}")

    problem = pd.read_csv(problem_csv)
    train = pd.read_csv(train_csv)

    required_problem = {"id", "prompt", "answer", "type", "generated_cot"}
    required_train = {"id", "prompt", "answer"}
    if missing := required_problem - set(problem.columns):
        raise ValueError(f"{problem_csv.name} missing columns: {missing}")
    if missing := required_train - set(train.columns):
        raise ValueError(f"{train_csv.name} missing columns: {missing}")

    problem["id"] = problem["id"].astype(str)
    train["id"] = train["id"].astype(str)
    problem["type_norm"] = problem["type"].apply(normalize_type)

    ref_cols = problem[["id", "type", "type_norm", "generated_cot"]].drop_duplicates("id")
    merged = train.merge(ref_cols, on="id", how="left")

    print("Reference CoT type distribution:")
    print(problem["type_norm"].value_counts())
    print(f"\nTrain total: {len(train)}")
    print("Train rows matched in reference CoT:", merged["type_norm"].notna().sum())

    return problem, train, merged


def cot_style_score(row: pd.Series) -> float:
    """Score reference examples whose `generated_cot` resembles structured calculator traces."""
    cot = safe_str(row.get("generated_cot", ""))
    prompt = safe_str(row.get("prompt", ""))
    ans = safe_str(row.get("answer", ""))
    cot_l = cot.lower()

    score = 0.0
    if 400 <= len(cot) <= 3500:
        score += 3.0
    elif 200 <= len(cot) < 400:
        score += 1.3
    elif 3500 < len(cot) <= 7000:
        score += 1.0

    signals = [
        "parse", "parsed", "step", "rule", "apply", "check", "verify",
        "therefore", "answer", "input", "output", "operator", "mapping",
        "hypothesis", "deduce", "pattern", "table", "convert", "binary",
    ]
    score += sum(0.25 for s in signals if s in cot_l)

    if 800 <= len(prompt) <= 5000:
        score += 1.5
    elif 400 <= len(prompt) < 800:
        score += 0.8

    if ans and ans in cot:
        score += 1.0
    return score


def choose_reference_examples(problem: pd.DataFrame, type_name: str, n: int) -> pd.DataFrame:
    sub = problem[problem["type_norm"] == type_name].copy()
    if len(sub) == 0:
        return sub
    sub["cot_style_score"] = sub.apply(cot_style_score, axis=1)
    return sub.sort_values("cot_style_score", ascending=False).head(min(n, len(sub))).copy()


def compact_reference(row: pd.Series, max_prompt: int = 1000, max_cot: int = 1800) -> Dict[str, str]:
    return {
        "id": safe_str(row["id"]),
        "type": safe_str(row.get("type_norm", row.get("type", ""))),
        "prompt_excerpt": safe_str(row["prompt"])[:max_prompt],
        "answer": safe_str(row["answer"]),
        "generated_cot_excerpt": safe_str(row.get("generated_cot", ""))[:max_cot],
    }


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

You are given several solved examples from an existing dataset. Their generated_cot is closer to a calculator/program trace: parse fields, infer a reusable rule, plug in the current instance, verify, and output answer.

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


def distill_type_templates(
    client: OpenAI,
    problem: pd.DataFrame,
    hard_types: set[str],
    model_pro: str,
    out_template_json: Path,
    cache_jsonl: Path,
) -> Dict[str, Dict[str, Any]]:
    templates: Dict[str, Dict[str, Any]] = {}
    for type_name in sorted(hard_types):
        n = REFERENCE_EXAMPLES_PER_TYPE_FOR_TEMPLATE.get(type_name, 20)
        ref_df = choose_reference_examples(problem, type_name, n)
        examples = [compact_reference(row) for _, row in ref_df.iterrows()]
        print(f"\nDistilling template for {type_name}: {len(examples)} reference examples")

        prompt = build_template_distill_prompt(type_name, examples)
        messages = [
            {"role": "system", "content": "You are an expert at distilling reusable algorithmic reasoning templates. Return valid JSON only."},
            {"role": "user", "content": prompt},
        ]
        result = call_deepseek(
            client,
            cache_jsonl,
            messages,
            model_name=model_pro,
            max_tokens=2500,
            stage="distill_template",
            meta={"type": type_name, "num_examples": len(examples)},
            thinking_enabled=False,
            response_format={"type": "json_object"},
        )
        try:
            parsed = extract_json(result["content"])
        except Exception as exc:
            print(f"[TEMPLATE PARSE ERROR] type={type_name}, error={exc}")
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
        with open(out_template_json, "w", encoding="utf-8") as f:
            json.dump(templates, f, ensure_ascii=False, indent=2)
        time.sleep(SLEEP_SECONDS)
    return templates


def heuristic_type_from_prompt(prompt: str) -> str:
    p = prompt.lower()
    if "8-bit" in p or "binary" in p or "bit manipulation" in p:
        return "bit_manipulation"
    if "cryptarithm" in p:
        return "cryptarithm_guess" if "guess" in p else "cryptarithm_deduce"
    if "secret set of transformation rules is applied to equations" in p:
        symbol_chars = len(re.findall(r"[^a-zA-Z0-9\s.,:;!?()\[\]{}]", prompt))
        return "cryptarithm_deduce" if symbol_chars > 30 else "equation_numeric_deduce"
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

Return valid JSON only:
{{
  "items": [
    {{"id": "...", "type_norm": "...", "confidence": "high/medium/low", "evidence": "short"}}
  ]
}}

Items:
{json.dumps(items, ensure_ascii=False)}
""".strip()


def load_classify_cache(path: Path) -> Dict[str, Dict[str, Any]]:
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


def classify_unknown_train_rows(
    client: OpenAI,
    merged: pd.DataFrame,
    model_flash: str,
    labeled_train_csv: Path,
    classify_cache_jsonl: Path,
    cache_jsonl: Path,
) -> pd.DataFrame:
    """Label unmatched train rows via cheap heuristic + resume-friendly DeepSeek Flash pass."""
    if labeled_train_csv.exists():
        print(f"\nLoading existing labeled train cache: {labeled_train_csv}")
        cached = pd.read_csv(labeled_train_csv)
        cached["id"] = cached["id"].astype(str)
        return cached

    merged = merged.copy()
    merged["type_norm"] = merged["type_norm"].fillna("unknown")
    mask_unknown = merged["type_norm"].eq("unknown")
    merged.loc[mask_unknown, "type_norm"] = merged.loc[mask_unknown, "prompt"].apply(
        lambda x: heuristic_type_from_prompt(safe_str(x))
    )

    cached_items = load_classify_cache(classify_cache_jsonl)
    if cached_items:
        cdf = pd.DataFrame(list(cached_items.values()))
        cdf["id"] = cdf["id"].astype(str)
        cdf["type_norm_pred"] = cdf["type_norm"].apply(normalize_type)
        merged = merged.merge(cdf[["id", "type_norm_pred", "confidence", "evidence"]], on="id", how="left")
        pred_mask = merged["type_norm"].eq("unknown") & merged["type_norm_pred"].notna()
        merged.loc[pred_mask, "type_norm"] = merged.loc[pred_mask, "type_norm_pred"]

    still_unknown = merged[merged["type_norm"].eq("unknown")].copy()
    if len(still_unknown) == 0:
        merged.to_csv(labeled_train_csv, index=False, encoding="utf-8-sig")
        return merged

    rows = still_unknown[["id", "prompt", "answer"]].to_dict("records")
    batch_size = 30
    for i in tqdm(range(0, len(rows), batch_size), desc="Classify unknown train rows with flash"):
        batch = rows[i : i + batch_size]
        compact = [
            {
                "id": safe_str(r["id"]),
                "prompt_excerpt": safe_str(r["prompt"])[:1200],
                "answer": safe_str(r["answer"]),
            }
            for r in batch
        ]
        messages = [
            {"role": "system", "content": "You classify puzzles cheaply and reliably. Return valid JSON only."},
            {"role": "user", "content": build_type_classifier_prompt(compact)},
        ]
        result = call_deepseek(
            client,
            cache_jsonl,
            messages,
            model_name=model_flash,
            max_tokens=1800,
            stage="classify_train_unknown_flash",
            meta={"start": i, "count": len(batch)},
            thinking_enabled=False,
            response_format={"type": "json_object"},
        )
        try:
            items = extract_json(result["content"]).get("items", [])
            append_jsonl({"stage": "classify_train_unknown_flash", "start": i, "items": items}, classify_cache_jsonl)
            cdf = pd.DataFrame(items)
            if len(cdf):
                cdf["id"] = cdf["id"].astype(str)
                cdf["type_norm_pred"] = cdf["type_norm"].apply(normalize_type)
                pred_map = dict(zip(cdf["id"], cdf["type_norm_pred"]))
                conf_map = dict(zip(cdf["id"], cdf.get("confidence", pd.Series([""] * len(cdf)))))
                ev_map = dict(zip(cdf["id"], cdf.get("evidence", pd.Series([""] * len(cdf)))))
                for idx, rr in merged[merged["type_norm"].eq("unknown")].iterrows():
                    rid = safe_str(rr["id"])
                    if rid in pred_map:
                        merged.at[idx, "type_norm"] = pred_map[rid]
                        merged.at[idx, "confidence"] = conf_map.get(rid, "")
                        merged.at[idx, "evidence"] = ev_map.get(rid, "")
            merged.to_csv(labeled_train_csv, index=False, encoding="utf-8-sig")
        except Exception as exc:
            print(f"[CLASSIFY PARSE ERROR] batch_start={i}, error={exc}")
        time.sleep(SLEEP_SECONDS)

    merged.to_csv(labeled_train_csv, index=False, encoding="utf-8-sig")
    return merged


def target_selection_score(row: pd.Series) -> float:
    prompt = safe_str(row["prompt"])
    answer = safe_str(row["answer"])
    t = safe_str(row["type_norm"])
    cot = safe_str(row.get("generated_cot", ""))

    score = 0.0
    if 700 <= len(prompt) <= 4500:
        score += 2.0
    elif 300 <= len(prompt) < 700 or 4500 < len(prompt) <= 8000:
        score += 0.8

    if answer and 1 <= len(answer) <= 120:
        score += 1.0
    if len(cot) >= 200:
        score += 1.5

    type_bonus = {
        "cryptarithm_guess": 4.0,
        "cryptarithm_deduce": 3.6,
        "equation_numeric_guess": 3.2,
        "bit_manipulation": 0.8,
    }
    return score + type_bonus.get(t, 0.0)


def select_train_targets(merged: pd.DataFrame, target_per_type: Dict[str, int]) -> pd.DataFrame:
    parts = []
    for t, n in target_per_type.items():
        sub = merged[merged["type_norm"] == t].copy()
        if len(sub) == 0:
            print(f"[WARN] No train rows for type {t}")
            continue
        sub["target_score"] = sub.apply(target_selection_score, axis=1)
        chosen = sub.sort_values("target_score", ascending=False).head(min(n, len(sub))).copy()
        parts.append(chosen)
        print(f"Target {t}: choose {len(chosen)} / {len(sub)}")

    if not parts:
        raise RuntimeError("No target rows selected. Check type labels and CSV files.")
    return pd.concat(parts, ignore_index=True).drop_duplicates("id").reset_index(drop=True)


def tokenize_for_overlap(text: str) -> set[str]:
    return set(re.findall(r"[A-Za-z0-9_]+|[^\w\s]", text.lower()))


def pick_nearest_references(problem: pd.DataFrame, row: pd.Series, k: int) -> List[Dict[str, str]]:
    t = safe_str(row["type_norm"])
    sub = problem[problem["type_norm"] == t].copy()
    if len(sub) == 0:
        return []

    query_toks = tokenize_for_overlap(safe_str(row["prompt"])[:4000])

    def overlap_score(r: pd.Series) -> float:
        pt = tokenize_for_overlap(safe_str(r["prompt"])[:4000])
        if not pt:
            return 0.0
        return len(query_toks & pt) / max(1, len(query_toks | pt)) + 0.15 * cot_style_score(r)

    sub["near_score"] = sub.apply(overlap_score, axis=1)
    top = sub.sort_values("near_score", ascending=False).head(k)
    return [compact_reference(r, max_prompt=900, max_cot=1800) for _, r in top.iterrows()]


def build_cot_generation_prompt(
    row: pd.Series,
    type_template: Dict[str, Any],
    references: List[Dict[str, str]],
) -> str:
    type_name = safe_str(row["type_norm"])
    prompt = safe_str(row["prompt"])
    answer = safe_str(row["answer"])
    old_cot = safe_str(row.get("generated_cot", ""))

    if type_name in FOCUS_TYPES:
        hard_priority = (
            "SPECIAL PRIORITY FOR THIS TYPE:\n"
            "This is one of the least solved categories. Spend extra effort forming a reusable hypothesis, "
            "and be honest about hypothesis status. Build a calculator-like trace with parse tables, mappings, "
            "candidate rule, checks, and application."
        )
    elif type_name == "bit_manipulation":
        hard_priority = (
            "SPECIAL PRIORITY FOR BIT MANIPULATION:\n"
            "Think in bit positions and transformations using candidate checks: identity, NOT, shift left/right by 1, "
            "rotate left/right by 1 or 2, reverse bits, XOR/AND/OR constant mask, fixed bit permutation."
        )
    else:
        hard_priority = "SPECIAL PRIORITY:\nInfer a reusable equation/numeric transformation procedure."

    return f"""
You are generating calculator-like CoT training data for a small reasoning model.
Use internal thinking to solve, and put the concise, complete TRAINING TRACE (600-1400 words) in the final content.
Always output all required sections, especially [Final Answer].

Known problem type: {type_name}

{hard_priority}

Important rules:
1. The final answer MUST exactly match the gold answer.
2. Do NOT mention "gold answer", "provided answer", or "label".
3. Do NOT fabricate certainty; mark uncertain rules as Hypothesis Status: plausible / weak / checked.
4. Preserve exact symbols, slashes, backslashes, quotes, and spacing in the final answer.
5. Return only the training trace. No JSON. No markdown code fence.

Required output format:
[Problem Type]
{type_name}

[Template Used]
Briefly state the reusable solving template.

[Parse]
Write a canonical parse of the current puzzle.

[Rule / Hypothesis]
State the inferred reusable rule or hypothesis.

[Verification]
Check the rule/hypothesis against the visible examples.

[Apply]
Apply the rule/hypothesis to the query step by step.

[Final Answer]
{answer}

Distilled universal template:
{json.dumps(type_template, ensure_ascii=False)}

Reference examples:
{json.dumps(references, ensure_ascii=False)}

Current puzzle:
{prompt}

Existing generated_cot if available:
{old_cot[:3000]}

Final answer to preserve exactly:
{answer}
""".strip()


def generate_cot_for_row(
    client: OpenAI,
    problem: pd.DataFrame,
    templates: Dict[str, Dict[str, Any]],
    row: pd.Series,
    model_pro: str,
    cache_jsonl: Path,
) -> Dict[str, Any]:
    type_name = safe_str(row["type_norm"])
    k = REFERENCE_EXAMPLES_PER_PROBLEM.get(type_name, 4)
    refs = pick_nearest_references(problem, row, k)
    template = templates.get(type_name, {})

    messages = [
        {
            "role": "system",
            "content": (
                "You are an expert puzzle solver and data generator. "
                "Produce clean, calculator-like supervised reasoning traces."
            ),
        },
        {"role": "user", "content": build_cot_generation_prompt(row, template, refs)},
    ]
    cache_key = stable_hash(type_name + "\n" + safe_str(row["id"]) + "\n" + safe_str(row["prompt"]))

    if type_name in FOCUS_TYPES:
        max_tokens, thinking_enabled, reasoning_effort = 12000, True, "max"
    elif type_name == "bit_manipulation":
        max_tokens, thinking_enabled, reasoning_effort = 4500, False, "high"
    else:
        max_tokens, thinking_enabled, reasoning_effort = 8000, True, "high"

    result = call_deepseek(
        client,
        cache_jsonl,
        messages,
        model_name=model_pro,
        max_tokens=max_tokens,
        cache_key=cache_key,
        stage="generate_hard_cot_pro",
        meta={"id": safe_str(row["id"]), "type": type_name},
        thinking_enabled=thinking_enabled,
        reasoning_effort=reasoning_effort,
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
        "model": result.get("model", model_pro),
        "usage": result.get("usage"),
    }


def export_sft_messages(records: List[Dict[str, Any]], out_sft_jsonl: Path) -> None:
    system_prompt = (
        "You are a careful puzzle-solving assistant. "
        "For hard hidden-rule puzzles, use a calculator-like structured trace: "
        "parse, infer rule/hypothesis, verify, apply, and provide the final answer."
    )
    with open(out_sft_jsonl, "w", encoding="utf-8") as f:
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


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate DeepSeek V3 hard-type CoT traces.")
    parser.add_argument("--problem-csv", type=Path, default=Path("data/merged_tong_v3_cot.csv"))
    parser.add_argument("--train-csv", type=Path, default=Path("data/train.csv"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/cot_v3"))
    parser.add_argument("--pro-model", type=str, default=os.environ.get("DEEPSEEK_PRO_MODEL", "deepseek-v4-pro"))
    parser.add_argument("--flash-model", type=str, default=os.environ.get("DEEPSEEK_FLASH_MODEL", "deepseek-v4-flash"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    random.seed(RANDOM_SEED)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    client = get_client()

    out_template_json = args.output_dir / "v3_focus_type_templates.json"
    out_hard_cot_csv = args.output_dir / "v3_focus_hard_cot.csv"
    out_hard_cot_jsonl = args.output_dir / "v3_focus_hard_cot.jsonl"
    out_sft_jsonl = args.output_dir / "v3_focus_sft_messages.jsonl"
    cache_jsonl = args.output_dir / "v3_focus_api_cache.jsonl"
    classify_cache_jsonl = args.output_dir / "v3_focus_classify_cache.jsonl"
    labeled_train_csv = args.output_dir / "v3_focus_labeled_train.csv"

    problem, _, merged = load_data(args.problem_csv, args.train_csv)
    hard_types = set(DEFAULT_TARGET_PER_TYPE.keys())
    problem_hard = problem[problem["type_norm"].isin(hard_types)].copy()
    if len(problem_hard) == 0:
        raise RuntimeError("No hard-type examples found in reference CoT CSV.")

    if out_template_json.exists():
        with open(out_template_json, "r", encoding="utf-8") as f:
            templates = json.load(f)
    else:
        templates = distill_type_templates(
            client, problem_hard, hard_types, args.pro_model, out_template_json, cache_jsonl
        )

    merged = classify_unknown_train_rows(
        client, merged, args.flash_model, labeled_train_csv, classify_cache_jsonl, cache_jsonl
    )
    targets = select_train_targets(merged, DEFAULT_TARGET_PER_TYPE)

    records: List[Dict[str, Any]] = []
    done_ids: set[str] = set()
    if out_hard_cot_jsonl.exists():
        with open(out_hard_cot_jsonl, "r", encoding="utf-8") as f:
            for line in f:
                try:
                    old = json.loads(line)
                    if safe_str(old.get("v2_generated_cot")):
                        records.append(old)
                        done_ids.add(safe_str(old.get("id")))
                except Exception:
                    pass

    todo = targets[~targets["id"].astype(str).isin(done_ids)].copy()
    print(f"Already generated: {len(done_ids)} | Remaining: {len(todo)}")

    for _, row in tqdm(todo.iterrows(), total=len(todo), desc="Generate V3 hard CoT"):
        try:
            rec = generate_cot_for_row(client, problem_hard, templates, row, args.pro_model, cache_jsonl)
        except Exception as exc:
            print(f"[GENERATE ERROR] id={safe_str(row.get('id'))}, error={exc}")
            rec = {
                "id": safe_str(row.get("id")),
                "prompt": safe_str(row.get("prompt")),
                "answer": safe_str(row.get("answer")),
                "type_norm": safe_str(row.get("type_norm")),
                "source_type": safe_str(row.get("type", "")),
                "old_generated_cot": safe_str(row.get("generated_cot", "")),
                "v2_generated_cot": "",
                "answer_in_v2_cot": False,
                "error": str(exc),
            }
        records.append(rec)
        pd.DataFrame(records).to_csv(out_hard_cot_csv, index=False, encoding="utf-8-sig")
        save_jsonl(records, out_hard_cot_jsonl)
        export_sft_messages(records, out_sft_jsonl)
        time.sleep(SLEEP_SECONDS)

    out_df = pd.DataFrame(records)
    print(f"\nSaved generated CoT outputs to {args.output_dir}")
    if len(out_df) > 0 and "answer_in_v2_cot" in out_df.columns:
        print(out_df["answer_in_v2_cot"].value_counts(dropna=False))


if __name__ == "__main__":
    main()
