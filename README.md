# Kaggle NVIDIA Nemotron Training Notes

This branch contains the notebook:

`notebooks/training-with-unsloth-to-achieve-0-85-lb-2365f4.ipynb`

The notebook is an experimental training script for the NVIDIA Nemotron reasoning challenge using Unsloth-based fine-tuning. The current configuration is not intended to be a full-scale final training run. In particular, the number of training epochs is set relatively low, mainly for faster experimentation, debugging, and iteration.

## Data

The training data should still mainly use the original datasets generated with DeepSeek, including the chain-of-thought reasoning data previously prepared for the competition. In addition, a small amount of later expanded data can be included to improve coverage on selected difficult problem types.

In other words, this notebook assumes the following data setting:

1. The original DeepSeek-generated reasoning dataset remains the main training source.
2. The later manually or semi-automatically expanded samples are used as supplementary data.
3. The current notebook does not replace the original data construction pipeline.

## Training Notes

The epoch setting in this notebook is intentionally conservative. It is suitable for quick validation and pipeline testing, but better leaderboard performance may require:

- increasing the number of epochs or training steps;
- checking the quality of the generated reasoning traces;
- balancing different problem categories;
- filtering noisy or overly short chain-of-thought samples;
- validating the model on held-out reasoning tasks before submission.

## Purpose of This Branch

The `sora` branch is mainly used to save and share the current Unsloth training notebook and its related experiment notes. It can serve as a reproducible starting point for further fine-tuning experiments.
