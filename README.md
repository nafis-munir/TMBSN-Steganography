# TMBSN-Steganography

A learning-based approach to contextual grayscale pixel prediction using the Transformer-based Masked Blind-Spot Network (TM-BSN). This project investigates the use of pixel prediction residuals in spatial-domain image steganography.

## 1. Project Overview

The objective is to estimate individual grayscale pixel intensities from their surrounding spatial context without directly observing the target pixel.

The difference between the original and predicted pixel intensities represents the prediction residual, which serves as a measure of local pixel unpredictability.

The implementation consists of three main stages:

1. Training TM-BSN using five-fold cross-fitting.
2. Predicting grayscale pixel intensities for held-out images.
3. Calculating and exporting signed prediction residuals.

## 2. Repository Structure

| File | Description |
|---|---|
| `pixel_project.py` | Model training, dataset partitioning and blind-spot verification |
| `predict_residuals.py` | Held-out pixel prediction and residual estimation |
| `setup_repo.sh` | Setup script for the original TM-BSN architecture |
| `requirements.txt` | Required Python dependencies |
| `.gitignore` | Excludes datasets, checkpoints and generated outputs |
| `.gitattributes` | Maintains consistent line endings across operating systems |
| `README.md` | Project documentation |

## 3. Methodology

### 3.1 Blind-Spot Pixel Prediction

TM-BSN estimates the intensity of a target pixel using its surrounding spatial context while excluding the target pixel from the intended receptive field.

The network is trained using the mean squared error (MSE) between the original and predicted pixel intensities.

A numerical blind-spot verification is performed by perturbing the center pixel and measuring the corresponding change in its predicted intensity.

### 3.2 Five-Fold Cross-Fitting

The dataset is divided into five non-overlapping folds. Five independent models are trained, with each model using four folds for training and the remaining fold for prediction.

For a dataset containing 1,000 images:

- Number of folds: 5
- Training images per model: 800
- Held-out images per model: 200
- Total trained models: 5
- Total predicted images: 1,000

Each image is predicted exclusively by a model that has not been trained on that image.

This approach reduces the influence of same-image memorization on the estimated prediction residuals.

### 3.3 Pixel Prediction and Residual Estimation

After training, the corresponding model checkpoint is loaded for each held-out fold.

Full-resolution prediction is performed using overlapping image tiles with additional contextual margins. Zero padding is applied at image boundaries.

The signed prediction residual is calculated as:

`delta = X - mu_hat`

where:

- `X` is the original grayscale image.
- `mu_hat` is the predicted grayscale intensity matrix.
- `delta` is the signed prediction residual matrix.

Predicted intensities and residuals are retained in floating-point format to avoid quantization errors.

## 4. Training Configuration

| Parameter | Value |
|---|---|
| Number of folds | 5 |
| Training iterations per fold | 10,000 |
| Batch size | 8 |
| Training patch size | 128 × 128 |
| Feature channels | 48 |
| Network blocks | 5 |
| Blind-spot hole size | 1 |
| Training border margin | 8 |
| Learning rate | 0.0001 |
| Optimizer | Adam |
| Loss function | Mean squared error |
| Random seed | 42 |
| Prediction tile size | 128 × 128 |
| Prediction context margin | 64 |

## 5. Installation

### Requirements

- Python 3.11
- PyTorch
- NumPy
- Pillow
- SciPy
- CUDA-compatible GPU (recommended)
- Git

Clone the repository:

```bash
git clone https://github.com/nafis-munir/TMBSN-Steganography.git
cd TMBSN-Steganography
```

Install the required dependencies:

```bash
pip install -r requirements.txt
```

Set up the original TM-BSN architecture:

```bash
bash setup_repo.sh
```

For GPU-based training, install a PyTorch version compatible with your CUDA environment.

## 6. Dataset Preparation

The training dataset is not included in this repository. Users should provide their own dataset of 8-bit grayscale PGM images.

The experiments associated with this project use 1,000 grayscale images with a resolution of 512 × 512 pixels.

An example dataset structure is:

```text
covers/
├── 1.pgm
├── 2.pgm
├── 3.pgm
└── ...
```

## 7. Model Training

Execute the following command to train the five TM-BSN models:

```bash
python pixel_project.py \
    --covers covers \
    --repo TM-BSN \
    --out output \
    --folds 5 \
    --steps 10000 \
    --batch 8 \
    --patch 128 \
    --features 48 \
    --blocks 5 \
    --device cuda
```

The training process generates five model checkpoints, a configuration file and the corresponding dataset partition information.

## 8. Pixel Prediction and Residual Estimation

After completing training, execute:

```bash
python predict_residuals.py \
    --covers covers \
    --repo TM-BSN \
    --out output \
    --device cuda
```

The script loads the previously trained checkpoints and performs prediction on the corresponding held-out images.

Retraining is not required when the trained checkpoints and dataset partition files are available.

## 9. Generated Outputs

```text
output/
├── checkpoints/
│   ├── fold_0.pt
│   ├── fold_1.pt
│   ├── fold_2.pt
│   ├── fold_3.pt
│   └── fold_4.pt
├── config.json
├── splits.json
├── predictions/
└── diagnostics/
```

The `predictions` directory contains reconstructed grayscale images.

The `diagnostics` directory contains MATLAB-compatible `.mat` files with the following variables:

| Variable | Description |
|---|---|
| `mu_hat` | Floating-point predicted pixel intensities |
| `delta_hat` | Signed prediction residuals |
| `fold` | Corresponding cross-fitting fold |
| `MAE` | Mean absolute prediction error |
| `RMSE` | Root mean squared prediction error |

## 10. Experimental Prediction Performance

The original experimental implementation was evaluated using 1,000 held-out grayscale image predictions.

| Metric | Result |
|---|---:|
| Mean MAE | 1.9411 |
| Median MAE | 1.6101 |
| Mean per-image RMSE | 3.1233 |
| Median per-image RMSE | 2.4483 |
| Overall pixel RMSE | 3.7069 |
| Standard deviation of MAE | 1.2209 |

All prediction errors are measured on the original 8-bit grayscale intensity scale.

## 11. Limitations

- Zero padding may introduce artificial prediction errors near image boundaries.
- Five-fold cross-fitting prevents direct same-image training overlap but does not constitute evaluation on a completely independent external dataset.
- The numerical blind-spot verification is an empirical spot check rather than a formal proof.
- The prediction residual is a heuristic measure of pixel unpredictability.

## 12. Repository Scope

This repository contains the Python implementation for model training, contextual pixel prediction and residual estimation.

The subsequent embedding cost formulation, stego image generation, feature extraction and steganalysis experiments are handled separately as part of the broader research project.

## 13. Acknowledgments

This implementation uses the original TM-BSN architecture developed by its respective authors and adapts it for contextual grayscale pixel prediction and five-fold cross-fitting.

Original TM-BSN repository:

https://github.com/parkjun210/TM-BSN

Credit for the original network architecture belongs to its respective authors. The training workflow, cross-fitting procedure and reconstruction analysis are adaptations developed for this course research project.
