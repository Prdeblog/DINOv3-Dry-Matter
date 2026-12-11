# DINOv3-Based Regression for Pasture Botanical Dry-Matter Composition

Official implementation for the manuscript **"DINOv3-Based Regression for Pasture Botanical Dry-Matter Composition"**, submitted to *Agriculture* (MDPI).

This repository trains and evaluates an RGB image-based regression model to estimate pasture dry-matter composition (grass, total clover, and weeds) using a frozen multi-layer DINOv3 encoder, multi-scale hybrid cross blocks, dual-pooling attention, and a composition-constrained regression head.

All commands below assume the working directory is `program/` (PowerShell examples).

## 1. Environment Setup

Python 3.10+ is recommended:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install torch torchvision numpy pillow pyyaml filelock "transformers>=4.56.0" safetensors
```

Install a CUDA-compatible `torch`/`torchvision` build for GPU training. Plotting and statistical analysis scripts additionally require `matplotlib` and `pandas`.

## 2. Data and Pretrained Weights

1. **Dataset**: Download `camera.zip` and `phone.zip` from the [Irish Grass Clover Dataset (Zenodo)](https://zenodo.org/records/14191859) and organize them under `program/data/`:

   ```text
   program/data/
   ├── camera/
   │   ├── images/
   │   ├── train.csv
   │   └── val.csv
   └── phone/
       ├── images/
       ├── phone_gt_train.csv
       └── phone_gt_val.csv
   ```

   Each UTF-8 CSV must contain the columns `Image Name,Grass Dried,Clover Dried,Weeds Dried` (percentages in `[0, 100]` or fractions in `[0, 1]`; leave missing entries blank). To use a different data directory, update `data.root` in `configs/paper.yaml` or pass `--data-root`.

2. **DINOv3 Backbone**: Download the pretrained DINOv3 ViT-L/16 weights from Hugging Face ([`facebook/dinov3-vitl16-pretrain-lvd1689m`](https://huggingface.co/facebook/dinov3-vitl16-pretrain-lvd1689m)) and place the model files (`config.json`, `model.safetensors`, `preprocessor_config.json`) in `program/checkpoints/dinov3/` (or set `model.backbone_name: facebook/dinov3-vitl16-pretrain-lvd1689m` and `model.local_files_only: false` in `configs/paper.yaml` to load directly from Hugging Face).

## 3. Quick Start

### Train

```powershell
# Single run (camera dataset, seed 5; use --source phone for smartphone data)
python train_biomass.py --config configs/paper.yaml --source camera --seed 5 --device auto

# Multi-seed batch run for all configured sources and seeds ([5, 10, 15])
python run_seed.py --config configs/paper.yaml --device auto
```

Outputs are saved to `outputs/biomass_run/seed_{seed}/{source}/` (`best_biomass.pt`, `last_biomass.pt`, `biomass_history.csv`, `best_train_metrics.json`, `best_val_metrics.json`). The best checkpoint is selected by mean MAE on the unaugmented training set. To resume an interrupted run, pass `--resume outputs/biomass_run/seed_5/camera/last_biomass.pt` to `train_biomass.py` (or `--resume` to `run_seed.py`).

### Evaluate

```powershell
python othercode/evaluate_seed5.py --train-source camera --val-source camera --seed 5 --device auto --output-dir outputs/my_camera_validation
```

Change `--train-source` or `--val-source` to `phone` for smartphone or cross-domain evaluation. Results are written to `val_predictions.csv` and `val_metrics.json` inside a fresh `--output-dir`.

### Predict (Single Image)

```powershell
python predict.py --image data/camera/images/example_001.jpg --checkpoint outputs/biomass_run/seed_5/camera/best_biomass.pt --config configs/paper.yaml --device auto --output outputs/example_prediction.json
```

Predicted dry-matter percentages are saved under the `biomass_percent` field in the output JSON.

## 4. Repository Overview

```text
program/
├── train_biomass.py      # Main training and per-epoch validation script
├── run_seed.py           # Multi-seed / multi-source batch runner
├── predict.py            # Single-image inference
├── configs/              # Main (paper.yaml), baseline, and layer-ablation configs
├── clover_dm/            # Data loading, regression loss, metrics, and utilities
├── modelbase/            # DINOv3BiomassNet, multi-scale fusion, dual-pooling attention
├── beasline/             # Pretrained CNN/ViT baseline regressors
├── ablation/             # Component ablation scripts
├── layerablation/        # DINOv3 feature-layer ablation
├── cbamvsdpa/            # Attention mechanism comparison (CBAM vs. DPA)
├── loss_kenels/          # Loss and hyperparameter sensitivity experiments
├── othercode/            # Standalone evaluation and statistical analysis
└── draw/                 # Figure generation scripts (see draw/README.md)
```
