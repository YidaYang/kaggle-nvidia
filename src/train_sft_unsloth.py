"""Train a rank-32 LoRA adapter on Nemotron-3-Nano-30B-A3B with Unsloth SFT and package submission.zip."""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import shutil
import time
import zipfile
from collections import defaultdict
from pathlib import Path

import pandas as pd
import torch
from datasets import Dataset as HFDataset
from torch.utils.data import DataLoader, Sampler
from trl import SFTConfig, SFTTrainer
from unsloth import FastLanguageModel

from cot_utils import PROMPT_SUFFIX, format_assistant_cot, safe_str

BASE_MODEL_NAME = "nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16"
TARGET_MODULES = [
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "in_proj",
    "out_proj",
    "up_proj",
    "down_proj",
    "lm_head",
]


def build_stratified_index_order(labels: list[str], batch_size: int, seed: int) -> list[int]:
    """Spread each puzzle category evenly across effective optimization batches."""
    by_label: dict[str, list[int]] = defaultdict(list)
    for idx, label in enumerate(labels):
        by_label[label].append(idx)

    rng = random.Random(seed)
    for idx_list in by_label.values():
        rng.shuffle(idx_list)

    n_batches = max(1, math.ceil(len(labels) / batch_size))
    batches: list[list[int]] = [[] for _ in range(n_batches)]
    batch_order = list(range(n_batches))
    rng.shuffle(batch_order)

    assigned = 0
    for label in sorted(by_label.keys()):
        for idx in by_label[label]:
            batches[batch_order[assigned % n_batches]].append(idx)
            assigned += 1

    order = [idx for batch in batches for idx in batch]
    if len(order) != len(labels):
        raise ValueError("Stratified order size mismatch.")
    return order


class PrecomputedOrderSampler(Sampler[int]):
    """Deterministic sampler yielding precomputed stratified indices."""

    def __init__(self, order: list[int]) -> None:
        self.order = list(order)

    def __iter__(self):
        return iter(self.order)

    def __len__(self) -> int:
        return len(self.order)


class StratifiedSFTTrainer(SFTTrainer):
    """SFTTrainer using a precomputed stratified batching order."""

    def __init__(self, *args, stratified_order: list[int] | None = None, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.stratified_order = stratified_order

    def get_train_dataloader(self) -> DataLoader:
        if self.train_dataset is None:
            raise ValueError("Trainer requires a train_dataset.")
        if self.stratified_order is None:
            return super().get_train_dataloader()
        if len(self.stratified_order) != len(self.train_dataset):
            raise ValueError("Stratified order length does not match train dataset.")

        dataloader_kwargs = {
            "batch_size": self.args.per_device_train_batch_size,
            "sampler": PrecomputedOrderSampler(self.stratified_order),
            "collate_fn": self.data_collator,
            "num_workers": self.args.dataloader_num_workers,
            "pin_memory": self.args.dataloader_pin_memory,
            "persistent_workers": self.args.dataloader_persistent_workers,
            "drop_last": self.args.dataloader_drop_last,
        }
        if self.args.dataloader_num_workers > 0:
            dataloader_kwargs["prefetch_factor"] = self.args.dataloader_prefetch_factor
        return DataLoader(self.train_dataset, **dataloader_kwargs)


def prepare_sft_dataset(dataset_path: Path, tokenizer, seed: int, num_proc: int) -> tuple[HFDataset, list[str]]:
    """Load merged CoT CSV, normalize both Tong & V3 traces, and materialize chat-templated text."""
    df = pd.read_csv(dataset_path)
    print(f"Loaded dataset: {dataset_path} ({len(df)} rows)")
    train_df = df.sample(frac=1, random_state=seed).reset_index(drop=True)

    records: list[dict] = []
    record_types: list[str] = []
    for _, row in train_df.iterrows():
        prompt = safe_str(row["prompt"])
        answer = safe_str(row["answer"])
        cot = safe_str(row.get("generated_cot", ""))
        if not cot or len(cot.strip()) < 5:
            continue
        user_content = prompt + PROMPT_SUFFIX
        assistant_content = format_assistant_cot(cot, answer)
        records.append(
            {
                "messages": [
                    {"role": "user", "content": user_content},
                    {"role": "assistant", "content": assistant_content},
                ]
            }
        )
        record_types.append(safe_str(row.get("type", "unknown")) or "unknown")

    dataset = HFDataset.from_list(records)
    print(f"Prepared SFT records: {len(records)}")

    def formatting_prompts_func(example: dict) -> dict:
        texts = []
        for conversation in example["messages"]:
            try:
                text = tokenizer.apply_chat_template(
                    conversation,
                    tokenize=False,
                    add_generation_prompt=False,
                    enable_thinking=True,
                )
            except TypeError:
                text = tokenizer.apply_chat_template(
                    conversation,
                    tokenize=False,
                    add_generation_prompt=False,
                )
            texts.append(text)
        return {"text": texts}

    dataset = dataset.map(
        formatting_prompts_func,
        batched=True,
        num_proc=num_proc,
        desc="Applying chat template",
    )
    return dataset, record_types


def package_submission(adapter_dir: Path, zip_path: Path) -> None:
    """Fix inference metadata in adapter_config.json and package competition submission.zip."""
    submission_dir = zip_path.parent / "submission_adapter"
    submission_dir.mkdir(parents=True, exist_ok=True)
    required_files = ["adapter_config.json", "adapter_model.safetensors"]

    for fname in required_files:
        src = adapter_dir / fname
        dst = submission_dir / fname
        if not src.exists():
            raise FileNotFoundError(f"Missing required adapter file: {src}")
        shutil.copy2(src, dst)

    config_path = submission_dir / "adapter_config.json"
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = json.load(f)
    cfg["base_model_name_or_path"] = BASE_MODEL_NAME
    cfg["inference_mode"] = True
    cfg["lora_dropout"] = 0.0
    with open(config_path, "w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=2)

    zip_path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for fname in required_files:
            zf.write(submission_dir / fname, fname)

    zip_mb = zip_path.stat().st_size / 1024 / 1024
    print(f"Created {zip_path} ({zip_mb:.1f} MB)")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Unsloth LoRA SFT training for Nemotron-3-Nano-30B.")
    parser.add_argument("--dataset-path", type=Path, default=Path("data/merged_tong_v3_cot.csv"))
    parser.add_argument("--model-path", type=str, default=BASE_MODEL_NAME)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/sft_adapter"))
    parser.add_argument("--zip-path", type=Path, default=Path("outputs/submission.zip"))
    parser.add_argument("--max-seq-len", type=int, default=8192)
    parser.add_argument("--lora-rank", type=int, default=32)
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--grad-accum", type=int, default=32)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-proc", type=int, default=4)
    parser.add_argument("--dataloader-workers", type=int, default=2)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    os.environ.setdefault("PYTHONIOENCODING", "utf-8")

    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=args.model_path,
        max_seq_length=args.max_seq_len,
        load_in_4bit=False,
        load_in_8bit=False,
        full_finetuning=False,
        trust_remote_code=True,
        unsloth_force_compile=False,
        attn_implementation="sdpa",
        dtype=torch.bfloat16,
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = FastLanguageModel.get_peft_model(
        model,
        r=args.lora_rank,
        lora_alpha=args.lora_alpha,
        lora_dropout=0.0,
        target_modules=TARGET_MODULES,
        bias="none",
        use_gradient_checkpointing="unsloth",
        random_state=args.seed,
    )
    model.print_trainable_parameters()

    dataset, record_types = prepare_sft_dataset(args.dataset_path, tokenizer, args.seed, args.num_proc)
    effective_bs = max(1, args.batch_size * args.grad_accum)
    stratified_order = build_stratified_index_order(record_types, effective_bs, args.seed)
    print(f"Effective batch size: {effective_bs}")

    training_args = SFTConfig(
        output_dir=str(args.output_dir.parent / "sft_checkpoints"),
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        lr_scheduler_type="linear",
        warmup_steps=0,
        max_length=args.max_seq_len,
        adam_beta1=0.9,
        adam_beta2=0.95,
        adam_epsilon=1e-8,
        weight_decay=0.0,
        max_grad_norm=1e9,
        logging_steps=10,
        save_strategy="no",
        bf16=True,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        dataloader_num_workers=args.dataloader_workers,
        remove_unused_columns=False,
        seed=args.seed,
        report_to="none",
        packing=False,
        dataset_text_field="text",
    )

    trainer = StratifiedSFTTrainer(
        model=model,
        args=training_args,
        train_dataset=dataset,
        processing_class=tokenizer,
        stratified_order=stratified_order,
    )

    t0 = time.time()
    trainer.train()
    print(f"Training completed in {(time.time() - t0) / 60:.1f} min")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(args.output_dir))
    tokenizer.save_pretrained(str(args.output_dir))
    package_submission(args.output_dir, args.zip_path)


if __name__ == "__main__":
    main()
