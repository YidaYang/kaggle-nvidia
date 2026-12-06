# NVIDIA Nemotron Model Reasoning Challenge — End-to-End Solution

Complete fine-tuning, CoT data synthesis, and evaluation solution for the **NVIDIA Nemotron Model Reasoning Challenge** using `nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16` and **Unsloth** rank-32 LoRA SFT.

## Solution Overview

The competition requires inferring hidden transformation rules from few-shot examples across six puzzle domains (`bit_manipulation`, `gravity`, `unit_conversion`, `cipher`, `numeral`, and symbolic/numeric `equation` transformations) and outputting the final answer inside `\boxed{}` via a submitted LoRA adapter (`rank <= 32`) evaluated under deterministic vLLM decoding (`temperature=0.0`, `max_tokens=7680`, `max_model_len=8192`).

This solution combines three components:

1. **Hybrid CoT Dataset (`data/merged_tong_v3_cot.csv`)**:
   - **7,924 training samples** (**6,265 unique IDs**, with targeted oversampling on harder categories).
   - Combines **7,030** base `</think>` reasoning traces with **894** structured, calculator-style CoT traces (`[Problem Type]`, `[Template Used]`, `[Parse]`, `[Rule / Hypothesis]`, `[Verification]`, `[Apply]`, `[Final Answer]`) generated specifically for the hardest categories (`cryptarithm_deduce`, `cryptarithm_guess`, `equation_numeric_guess`) via `src/generate_hard_cot.py` (template distillation + DeepSeek Flash classification + DeepSeek Pro max-reasoning generation).
2. **Stratified Unsloth LoRA SFT (`src/train_sft_unsloth.py` / `notebooks/nemotron_sft_unsloth_training.ipynb`)**:
   - Full **16-bit BF16 LoRA (`r=32`, `lora_alpha=32`, `lora_dropout=0.0`)** across attention, Mamba mixer (`in_proj`, `out_proj`), MoE experts (`gate_up_proj`, `down_proj` via Unsloth), and `lm_head`.
   - **`StratifiedSFTTrainer`** distributes all puzzle subtypes evenly across each effective optimization batch.
   - Unified CoT normalization cleanly formats both `</think>` traces and DeepSeek V3 `[Final Answer]` traces into single-`</think>` `\boxed{answer}` targets (including answers containing `{` or `}`).
   - Packages competition-compliant `submission.zip` (`adapter_config.json` with `inference_mode=True` + `adapter_model.safetensors`).
3. **vLLM Evaluation (`src/evaluate_vllm.py`)**:
   - Matches competition inference settings (`temperature=0.0`, `top_p=1.0`, `max_tokens=7680`, `max_model_len=8192`, `max_lora_rank=32`) and scoring rules (exact string match or `1e-2` relative numerical tolerance).

---

## Repository Structure

```text
.
├── README.md
├── requirements.txt
├── .gitignore
├── docs/
│   └── competition_overview.md               # Detailed competition rules, dataset EDA, and strategy notes (CN)
├── data/
│   ├── train.csv                             # Official competition training set (9,500 rows)
│   ├── test.csv                              # Official placeholder test set (3 rows)
│   └── merged_tong_v3_cot.csv                # Final hybrid SFT dataset (7,924 rows)
├── notebooks/
│   └── nemotron_sft_unsloth_training.ipynb   # Standalone Kaggle-ready SFT training & submission notebook
└── src/
    ├── cot_utils.py                          # Shared CoT normalization, answer extraction & verification
    ├── generate_hard_cot.py                  # DeepSeek Flash/Pro hard-category CoT synthesis pipeline
    ├── merge_cot_dataset.py                  # Dataset merger & integrity validator
    ├── train_sft_unsloth.py                  # CLI Unsloth SFT trainer & submission.zip packager
    └── evaluate_vllm.py                      # Local/Kaggle vLLM LoRA evaluation script
```

---

## Quick Start

### 1. Environment Setup

Training the 30B BF16 base model with 16-bit LoRA (`max_seq_len=8192`) requires a high-VRAM GPU such as an **NVIDIA RTX PRO 6000 (96 GB)**, **H100 (80 GB+)**, or **A100 (80 GB+)** with CUDA 12.x.

```bash
pip install -r requirements.txt
```

If running on Kaggle's offline environment (RTX PRO 6000 Blackwell), use `notebooks/nemotron_sft_unsloth_training.ipynb`, which includes the offline wheel installation and `ptxas-blackwell` Triton fixes.

### 2. Validate (or Regenerate) the Training Data

Validate the prebuilt hybrid CoT dataset:

```bash
python src/merge_cot_dataset.py --validate data/merged_tong_v3_cot.csv
```

*(Optional)* To regenerate hard-category CoT traces using DeepSeek API:

```bash
export DEEPSEEK_API_KEY="your-api-key"
python src/generate_hard_cot.py --problem-csv data/merged_tong_v3_cot.csv --train-csv data/train.csv --output-dir outputs/cot_v3
python src/merge_cot_dataset.py --base-csv data/merged_tong_v3_cot.csv --v3-csv outputs/cot_v3/v3_focus_hard_cot.csv --output-csv data/merged_tong_v3_cot.csv
```

### 3. Train the LoRA Adapter & Build `submission.zip`

Using the CLI script (default `batch_size=1`, `grad_accum=32`, `max_seq_len=8192`, `lr=2e-4`, `1 epoch`):

```bash
python src/train_sft_unsloth.py \
  --dataset-path data/merged_tong_v3_cot.csv \
  --output-dir outputs/sft_adapter \
  --zip-path outputs/submission.zip
```

> **Speed vs. Quality Note**: Increasing micro-batch size (`--batch-size 2 --grad-accum 16`) cuts training time on a 96 GB GPU from ~7 hours to ~4 hours while keeping the effective batch size at 32, though micro-batch size 1 tends to yield slightly stronger leaderboard generalization.

Or upload `notebooks/nemotron_sft_unsloth_training.ipynb` directly to Kaggle, attach `merged_tong_v3_cot.csv` (and offline Nemotron packages if internet is off), and run all cells to generate `/kaggle/working/submission.zip`.

### 4. Evaluate with vLLM

Run deterministic vLLM evaluation on the 163-problem diagnostic subset (or full `train.csv` split):

```bash
python src/evaluate_vllm.py \
  --lora-path outputs/submission.zip \
  --data-path data/train.csv \
  --only-hard-subset \
  --output-csv outputs/predictions.csv
```

---

## Acknowledgements

- **NVIDIA** for releasing `NVIDIA-Nemotron-3-Nano-30B-A3B-BF16` and hosting the competition benchmark.
- **Unsloth** & **vLLM** for fast hybrid Mamba-MoE fine-tuning and inference support.
- Open-source competition baselines and CoT curation ideas from the Kaggle community (including Tong Hui Kang's Nemotron CoT framework and `konbu17`'s Kaggle SFT setup).
