# ECG Deep Learning Project

A deep learning pipeline for ECG (Electrocardiogram) arrhythmia classification and transfer learning, trained on the **MIT-BIH Arrhythmia Database** and the **PTB Diagnostic ECG Database**.

---

## Overview

This project implements a deep learning model to classify cardiac arrhythmias from ECG signals. It features:

- **Arrhythmia classification** using the MIT-BIH dataset
- **Transfer learning** to the PTB diagnostic dataset
- Evaluation with confusion matrices, T-SNE visualizations, and training/loss curves

---

## Project Structure

```
ecg_dl_project/
├── config.py                # Hyperparameters and experiment configuration
├── data.py                  # Data loading and preprocessing
├── model.py                 # Neural network architecture definition
├── loss.py                  # Loss function (CrossEntropyLoss)
├── metrics.py               # Evaluation metrics
├── train.py                 # Training loop
├── evaluate.py              # Model evaluation and inference
├── utils.py                 # Utility / helper functions
├── requirements.txt         # Python dependencies
├── .gitignore               # Git ignore rules
└── README.md
```

---

## Datasets

| Dataset | Description | Task |
|---|---|---|
| [MIT-BIH Arrhythmia Database](https://physionet.org/content/mitdb/1.0.0/) | 48 half-hour ECG recordings, 5 rhythm classes | Primary classification |
| [PTB Diagnostic ECG Database](https://physionet.org/content/ptbdb/1.0.0/) | 549 records from 290 subjects, normal vs. pathological | Transfer learning |

---

## Requirements

```bash
Python >= 3.10
torch
numpy
scikit-learn
matplotlib
```

Install dependencies:

```bash
pip install -r requirements.txt
```

---

## Usage

### 1. Configure the experiment

Edit `src/config.py` to set hyperparameters such as learning rate, batch size, number of epochs, and file paths.

### 2. Train on MIT-BIH (Arrhythmia Classification)

```bash
python train.py
```

The best model checkpoint will be saved to `checkpoints/arrhy_best.pt`.

### 3. Transfer Learning to PTB

After training the arrhythmia model, run transfer learning:

```bash
python train.py --transfer
```

The best transfer model will be saved to `checkpoints/transfer_best.pt`.

### 4. Evaluate the Model

```bash
python evaluate.py
```

This generates confusion matrices, T-SNE plots, and training curves in `src/output/`.

---

## Results

Training outputs are saved in `src/output/`:

- **Confusion Matrix MIT BIH** — per-class classification performance on arrhythmia data
- **Confusion Matrix PTB** — performance after transfer learning to PTB
- **T-SNE** — 2D visualization of learned feature embeddings
- **Training vs. Loss curves** — for both MIT-BIH and PTB experiments

---

## Model

The model is defined in `src/model.py` and trained using `CrossEntropyLoss` (see `src/loss.py`). The architecture is designed for 1D ECG time-series classification.

---

## Checkpoints

Pre-trained model weights are included in the `checkpoints/` directory:

| File | Description |
|---|---|
| `arrhy_best.pt` | Best weights for MIT-BIH arrhythmia classification |
| `transfer_best.pt` | Best weights after PTB transfer learning |
| `*.npy` | Saved test sets and training histories |

---

## License

This project is for academic and research purposes. Please cite the original datasets (MIT-BIH and PTB via PhysioNet) if you use this work.
