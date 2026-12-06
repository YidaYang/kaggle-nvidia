"""Merge generated DeepSeek V3 hard-type CoTs into a base CoT dataset and/or validate it."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from cot_utils import format_assistant_cot, safe_str


def validate_dataset(csv_path: Path) -> None:
    """Validate dataset integrity and mixed CoT normalization."""
    df = pd.read_csv(csv_path)
    required = {"id", "prompt", "answer", "type", "generated_cot"}
    if missing := required - set(df.columns):
        raise ValueError(f"{csv_path} is missing required columns: {missing}")

    nulls = df[list(required)].isna().sum().to_dict()
    v3_mask = df["generated_cot"].astype(str).str.contains("[Problem Type]", regex=False)
    normalized = df.apply(
        lambda r: format_assistant_cot(safe_str(r["generated_cot"]), safe_str(r["answer"])),
        axis=1,
    )
    single_think_ok = (normalized.str.count("</think>") == 1).sum()

    print(f"Dataset: {csv_path}")
    print(f"  Total rows       : {len(df)}")
    print(f"  Unique IDs       : {df['id'].astype(str).nunique()}")
    print(f"  Null counts      : {nulls}")
    print(f"  V3 hard-CoT rows : {int(v3_mask.sum())}")
    print(f"  Base CoT rows    : {int((~v3_mask).sum())}")
    print(f"  Valid single-</think> after normalization: {single_think_ok} / {len(df)}")
    print("\nType distribution:")
    print(df["type"].value_counts().to_string())


def merge_datasets(base_csv: Path, v3_csv: Path, output_csv: Path) -> None:
    """Replace existing CoTs on matched IDs (preserving oversampling) and append new IDs."""
    base_df = pd.read_csv(base_csv)
    v3_df = pd.read_csv(v3_csv)

    base_df["id"] = base_df["id"].astype(str)
    v3_df["id"] = v3_df["id"].astype(str)

    valid_v3 = v3_df[v3_df["v2_generated_cot"].fillna("").str.len() > 20].copy()
    valid_v3 = valid_v3.drop_duplicates("id")

    cot_map = dict(zip(valid_v3["id"], valid_v3["v2_generated_cot"]))
    type_map = dict(zip(valid_v3["id"], valid_v3["type_norm"]))

    merged = base_df.copy()
    replaced_count = 0
    for idx, row in merged.iterrows():
        rid = row["id"]
        if rid in cot_map:
            merged.at[idx, "generated_cot"] = cot_map[rid]
            if pd.notna(type_map.get(rid)) and type_map.get(rid):
                merged.at[idx, "type"] = type_map[rid]
            replaced_count += 1

    existing_ids = set(merged["id"])
    new_rows = valid_v3[~valid_v3["id"].isin(existing_ids)].copy()
    if len(new_rows) > 0:
        append_df = pd.DataFrame(
            {
                "id": new_rows["id"],
                "prompt": new_rows["prompt"],
                "answer": new_rows["answer"],
                "type": new_rows["type_norm"],
                "generated_cot": new_rows["v2_generated_cot"],
            }
        )
        merged = pd.concat([merged, append_df], ignore_index=True)

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    merged.to_csv(output_csv, index=False, encoding="utf-8")
    print(
        f"Merged complete: replaced {replaced_count} rows, appended {len(new_rows)} new rows -> {output_csv}"
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Merge or validate CoT SFT CSV datasets.")
    parser.add_argument("--validate", type=Path, help="Validate a CoT CSV dataset.")
    parser.add_argument("--base-csv", type=Path, help="Base CoT CSV to update.")
    parser.add_argument("--v3-csv", type=Path, help="Generated V3 hard CoT CSV.")
    parser.add_argument("--output-csv", type=Path, default=Path("data/merged_tong_v3_cot.csv"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.validate:
        validate_dataset(args.validate)
        return
    if args.base_csv and args.v3_csv:
        merge_datasets(args.base_csv, args.v3_csv, args.output_csv)
        validate_dataset(args.output_csv)
        return
    raise SystemExit("Pass either --validate <csv> or both --base-csv and --v3-csv.")


if __name__ == "__main__":
    main()
