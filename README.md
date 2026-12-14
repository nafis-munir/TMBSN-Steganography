<<<<<<< HEAD
# TM-BSN grayscale pixel prediction — training only

This package contains the training portion of a course project using the upstream TM-BSN architecture. The original training loop, patch augmentation, MSE objective and numerical blind-spot check are retained. The training entry point has been separated from downstream experiments; checkpoint metadata uses filenames instead of absolute paths.

## Setup

Use Python 3.11 and install PyTorch appropriate for your system from https://pytorch.org/get-started/locally/. The original experiment used PyTorch 2.6.0 with CUDA 12.4.

```bash
pip install -r requirements.txt
bash setup_repo.sh
```

The setup script clones the upstream model from https://github.com/parkjun210/TM-BSN and records its commit. The exact commit used in the original experiment is not bundled; use your original recorded upstream commit for exact reproducibility. Upstream code is not redistributed here; consult its license and cite the original authors.

## Training

Supply your own authorized directory of 8-bit grayscale PGM images. A dataset is not included.

```bash
python pixel_project.py --covers covers --out output --folds 5 --steps 10000 --batch 8 --patch 128 --device cuda
```

Small training smoke test:

```bash
python pixel_project.py --covers covers --out smoke --limit 20 --folds 2 --steps 10 --batch 2 --patch 96
```

Five-fold cross-fitting trains a separate model on four folds and reserves the fifth fold. The script saves model checkpoints, split assignments and training configuration. It does not evaluate held-out images or run downstream experiments. The numerical blind-spot test is a spot check, not a formal proof.

Before public release, confirm course publication permission and review upstream license terms. This training-only adaptation has been syntax checked but not executed with the upstream model.
=======
# TMBSN-Steganography
>>>>>>> ff45fa169b5293b177ab177d2989062eb6a08d50
