"""Evaluate a trained LoRA adapter (directory or submission.zip) with vLLM using competition settings."""

from __future__ import annotations

import argparse
import multiprocessing
import os
import tempfile
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd

from cot_utils import PROMPT_SUFFIX, extract_final_answer, verify_answer

DEFAULT_BASE_MODEL = "nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16"

# Optional 163-problem diagnostic subset spanning all puzzle subtypes
HARD_SUBSET_IDS = {
    # bit_manipulation
    "836b85e8", "b20b39bf", "af358750", "3f9bd1e7", "0528d502", "9992bbd0", "812131f1", "84e3f9f7",
    "114a41e3", "585f2ff6", "ea6859d7", "2fa48efe", "5f76ba09", "6a186446", "5d0db0d2", "75898981",
    "c7a37cda", "989dde0a", "d623e937", "100e280a", "f6a95641", "302dc36e", "3c9b8e0e", "b6e4a36d",
    "bd214050", "d50683b4", "f7346f0c", "5dd3345c", "dfc4839c", "0e7a6920", "31a4c9ef", "f8fc43d2",
    "19f4b3d6", "093de4ea", "9bd65991", "c6fa3e3f", "b8e0c853", "cb3317fe", "4ada9150", "c90fa3a6",
    # cipher
    "cf821623", "31c72d27", "73cd9008", "3975d230", "4db54201", "c1ffb3ac", "2a6c343e", "0e46fd1d",
    "49b244e3", "7b8e4432", "3019f44e", "4f8f23d6", "1fcbbb93", "987a223b", "84d10c70", "0dad87bf",
    # cryptarithm_deduce
    "1c7a0091", "ed61a9d6", "02b8d816", "d6c03e21", "2f6531cb", "a4ee9fa6", "02a04b59", "81b6d789",
    "bc83b0a1", "b1b10e83", "dea42835", "2c017f70", "b13d511a", "6897f05e", "64d775e5", "24e1f1d5",
    # cryptarithm_guess
    "c7844441", "0fcf912a", "07b440f0", "25ee72c3", "9dfe5ac9", "deed3497", "258b796b", "0da1841f",
    "e38c423b", "2e9973b7", "55f4fa64",
    # equation_numeric_deduce
    "91488dc9", "7e2e8a95", "35a89469", "a04ecffd", "27cec7a9", "d6a2e332", "04322d27", "8bc6a26c",
    "5c743e8a", "30763ac0", "91b42a45", "fecad63c", "c857a727", "b69391b8", "45df54db", "e5956ffa",
    # equation_numeric_guess
    "662fd21c", "e9e6b620", "8ae8e12a", "dc178d1c", "9c91b226", "c763054a", "66a0856f", "ef1b13ac",
    "8df3daad", "e7b87b82", "5d89a09c", "be877da5", "7c0c5227", "69fe4b0d", "b7ad0671", "4e840a1a",
    # gravity
    "d0dd2df7", "74a50b2c", "f9f20a7a", "ef3c7703", "85bc954c", "8de7d8bc", "22bb13b8", "87eb7ce0",
    "8a24aef9", "3c53c8af", "a6f1b553", "7b47f88d", "c0f6e1b8", "44dbe7d3", "827a6b1b", "6f3a0625",
    # numeral
    "3b4ebafd", "ad6ff612", "5a6ed2bf", "0adca57b", "d79d0cfd", "e6b04620", "f47276a4", "1e2de753",
    "0122d53a", "685bb0b1", "797ae611", "588a4ce8", "f19ffbf1", "8c281ee9", "972ef18a", "5092f0e0",
    # unit_conversion
    "082c1a06", "3dcaf042", "87342969", "8e1cff16", "d566ff0e", "598af975", "51a22965", "d3d82844",
    "e6157d05", "cd1280b0", "bbb61c3a", "740e0460", "be2416ec", "63ec749f", "26e6819a", "99948ad9",
}


def cache_model(path: str | Path, chunk_mb: int = 1024) -> int:
    """Pre-read local safetensors weights into OS page cache to speed up vLLM startup."""
    root = Path(path)
    if not root.exists():
        return 0
    files = sorted(p for p in root.rglob("*.safetensors") if p.is_file())
    if not files:
        return 0

    def warmup(fpath: Path) -> int:
        chunk_size = chunk_mb * 1024 * 1024
        total = 0
        with open(fpath, "rb") as f:
            while data := f.read(chunk_size):
                total += len(data)
        return total

    workers = min(multiprocessing.cpu_count(), 16)
    t0 = time.time()
    total_bytes = 0
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(warmup, f) for f in files]
        for fut in as_completed(futures):
            total_bytes += fut.result()
    print(f"[cache_model] Cached {total_bytes / 1024**3:.2f} GB in {time.time() - t0:.1f}s")
    return total_bytes


def resolve_lora_dir(lora_path: Path, tmp_dir: Path) -> str:
    """Accept either an adapter directory or a submission.zip and return extracted directory path."""
    if lora_path.is_file() and lora_path.suffix == ".zip":
        with zipfile.ZipFile(lora_path, "r") as zf:
            zf.extractall(tmp_dir)
        configs = list(tmp_dir.rglob("adapter_config.json"))
        if not configs:
            raise FileNotFoundError(f"No adapter_config.json found inside {lora_path}")
        return str(configs[0].parent)
    if (lora_path / "adapter_config.json").exists():
        return str(lora_path)
    raise FileNotFoundError(f"Expected adapter directory or submission.zip at {lora_path}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate Nemotron LoRA adapter via vLLM.")
    parser.add_argument("--lora-path", type=Path, default=Path("outputs/submission.zip"))
    parser.add_argument("--model-path", type=str, default=DEFAULT_BASE_MODEL)
    parser.add_argument("--data-path", type=Path, default=Path("data/train.csv"))
    parser.add_argument("--output-csv", type=Path, default=Path("outputs/predictions.csv"))
    parser.add_argument("--only-hard-subset", action="store_true", help="Evaluate on 163-problem diagnostic subset.")
    parser.add_argument("--limit", type=int, default=0, help="Evaluate only the first N rows (0 = all).")
    parser.add_argument("--max-lora-rank", type=int, default=32)
    parser.add_argument("--max-model-len", type=int, default=8192)
    parser.add_argument("--max-tokens", type=int, default=7680)
    parser.add_argument("--max-num-seqs", type=int, default=64)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.85)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    df = pd.read_csv(args.data_path)
    df["id"] = df["id"].astype(str)
    if args.only_hard_subset:
        df = df[df["id"].isin(HARD_SUBSET_IDS)].copy()
    if args.limit > 0:
        df = df.head(args.limit).copy()
    if len(df) == 0:
        raise RuntimeError("No evaluation rows selected.")

    cache_model(args.model_path)

    os.environ.setdefault("TRANSFORMERS_NO_TF", "1")
    os.environ.setdefault("TRANSFORMERS_NO_FLAX", "1")

    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest

    with tempfile.TemporaryDirectory() as tmp_dir:
        resolved_lora = resolve_lora_dir(args.lora_path, Path(tmp_dir))

        llm = LLM(
            model=args.model_path,
            tensor_parallel_size=1,
            max_num_seqs=args.max_num_seqs,
            gpu_memory_utilization=args.gpu_memory_utilization,
            dtype="auto",
            max_model_len=args.max_model_len,
            trust_remote_code=True,
            enable_lora=True,
            max_lora_rank=args.max_lora_rank,
            enable_prefix_caching=True,
            enable_chunked_prefill=True,
        )
        sampling_params = SamplingParams(
            temperature=0.0,
            top_p=1.0,
            max_tokens=args.max_tokens,
        )

        tokenizer = llm.get_tokenizer()
        prompts = []
        for item in df.itertuples(index=False):
            user_content = str(item.prompt) + PROMPT_SUFFIX
            try:
                prompt = tokenizer.apply_chat_template(
                    [{"role": "user", "content": user_content}],
                    tokenize=False,
                    add_generation_prompt=True,
                    enable_thinking=True,
                )
            except Exception:
                prompt = user_content
            prompts.append(prompt)

        outputs = llm.generate(
            prompts,
            sampling_params=sampling_params,
            lora_request=LoRARequest("adapter", 1, resolved_lora),
        )

        df["raw_output"] = [out.outputs[0].text for out in outputs]
        df["predicted"] = df["raw_output"].apply(extract_final_answer)
        if "answer" in df.columns:
            df["correct"] = df.apply(
                lambda row: verify_answer(str(row["answer"]), str(row["predicted"])),
                axis=1,
            )
            acc = float(df["correct"].mean())
            print(f"\nOverall Accuracy: {acc:.4f} ({int(df['correct'].sum())}/{len(df)})")
            if "type" in df.columns:
                print("\nAccuracy by type:")
                print(df.groupby("type")["correct"].agg(["count", "mean"]).to_string())

        args.output_csv.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(args.output_csv, index=False)
        print(f"Saved predictions to {args.output_csv}")


if __name__ == "__main__":
    main()
