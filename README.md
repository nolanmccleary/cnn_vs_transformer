# CNN vs. Audio Spectrogram Transformer — Google Speech Commands v2


## Overview

This project compares a 5-block CNN and a mini Audio Spectrogram Transformer (AST) for 35-class keyword spotting on the Google Speech Commands v2 dataset. Both models are trained from scratch under identical conditions on mel spectrograms.

**Results:** CNN — 95.92% test accuracy (1.59M params) | AST — 90.43% test accuracy (3.25M params)

## Requirements

Python 3.10+ recommended. Install dependencies:

```bash
pip install -r requirements.txt
```

Key packages: `torch>=2.2.0`, `torchaudio>=2.2.0`, `matplotlib>=3.8`, `scikit-learn>=1.4`, `tqdm`, `wandb`

## Reproduce Results

All scripts must be run from the project root directory. The dataset is downloaded automatically by torchaudio on first run (~2.4 GB).

### 1. Train CNN
```bash
python train.py --model cnn
```
Saves best checkpoint to `checkpoints/cnn_best.pt`. Logs to wandb project `speech-commands`.

### 2. Train AST
```bash
python train.py --model transformer
```
Saves best checkpoint to `checkpoints/transformer_best.pt`.

### 3. Evaluate both models
```bash
python evaluate.py
```
Prints test accuracy and parameter count for both models. Saves `results/confusion_matrices.png`.

### 4. Generate training curves
```bash
python plot_results.py
```
Parses training logs and saves `results/training_curves.png`.

### 5. Generate pipeline diagram
```bash
python plot_pipeline.py
```
Saves `results/pipeline_diagram.png`.

### 6. Compile report (requires tectonic)
```bash
tectonic report.tex
```
Produces `report.pdf`.

## Project Structure

```
355_project/
├── models/
│   ├── cnn.py              # 5-block CNN architecture
│   └── transformer.py      # Mini AST architecture
├── config.py               # All hyperparameters (dataclass)
├── dataset.py              # SpeechCommands dataset + preprocessing pipeline
├── train.py                # Training loop (--model cnn | transformer)
├── evaluate.py             # Test evaluation + confusion matrices
├── plot_results.py         # Training curve plots
├── plot_pipeline.py        # Pipeline diagram for report
├── report.tex              # LaTeX report (NeurIPS 2026 template)
├── references.bib          # BibTeX references
├── requirements.txt
├── results/                # Generated figures + norm_stats.json (auto-created)
├── checkpoints/            # Model checkpoints (auto-created)
└── data/                   # Dataset (auto-downloaded)
```

## Reproducibility Notes

- Random seed is fixed to 67 in `train.py` (`torch`, `numpy`, `random`).
- Normalisation statistics (mean/std) are computed once on the training set and cached to `results/norm_stats.json`. Delete this file to recompute.
- Training was performed on Apple M2 (MPS backend). Results may vary slightly on different hardware due to floating-point non-determinism, but should be within ~0.1% of reported values.
- `--dry-run` flag in `train.py` runs 2 batches per epoch for quick smoke-testing.
