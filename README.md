# DINOv3 Pasture Dry Matter Composition Estimation

This project estimates the dry matter proportions of grass, total clover, and weeds from pasture canopy RGB images. Run the following commands from the project root directory.

## 1. Environment Setup

The following instructions use Python 3.10 and PyTorch with CUDA 11.8, suitable for Windows or Linux environments with a compatible NVIDIA driver. [PyTorch Installation Instructions](https://pytorch.org/get-started/previous-versions/#v251)

```shell
conda create -n pasture-dinov3 python=3.10 -y
conda activate pasture-dinov3
python -m pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu118
python -m pip install transformers==4.56.0 huggingface-hub==0.36.2 numpy==1.26.4 pandas==2.3.3 Pillow==11.3.0 PyYAML==6.0.3
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

When using a CPU, change the index URL in the PyTorch installation command to `https://download.pytorch.org/whl/cpu`, and replace `--device cuda` with `--device cpu` in the training and evaluation commands below.

## 2. Download and Prepare Data

The data comes from VistaMilk's **Irish Grass Clover Dataset**, licensed under CC BY-NC-SA 4.0. Download `camera.zip` and `phone.zip` from Zenodo, corresponding to the labeled camera and phone images, respectively. If training on only one source, download just the corresponding archive. [Zenodo Dataset and Download Page](https://doi.org/10.5281/zenodo.14191859)

Place the downloaded archives in the project root directory and extract them into `data/`. Extraction preserves the training and validation splits provided by the dataset authors.

```shell
python -m zipfile -e camera.zip data
python -m zipfile -e phone.zip data
```

The scripts read the following directories and files:

```text
data/
├── camera/
│   ├── images/
│   ├── train.csv
│   └── val.csv
└── phone/
    ├── images/
    ├── phone_gt_train.csv
    └── phone_gt_val.csv
```

| Source Argument | Training Images | Validation Images |
| --------------- | --------------: | ----------------: |
| `camera`        |             418 |               107 |
| `phone`         |              17 |               107 |

Each CSV row is matched to the original filename under `images/` via `Image Name`. The supervision labels use the three columns `Grass Dried`, `Clover Dried`, and `Weeds Dried`. If the data is stored elsewhere, pass `--data-root <data_root_dir>` in the training and evaluation commands; this directory should directly contain `camera/` or `phone/`.

## 3. Download DINOv3 Pretrained Weights

Training uses Meta's `facebook/dinov3-vitl16-pretrain-lvd1689m`. First, log in to Hugging Face and request access on the model page. Once granted access, log in via the terminal and download the config and weights to `checkpoints/dinov3/`. [DINOv3 Model and Access Request](https://huggingface.co/facebook/dinov3-vitl16-pretrain-lvd1689m)

```shell
hf auth login
hf download facebook/dinov3-vitl16-pretrain-lvd1689m config.json model.safetensors --revision ea8dc2863c51be0a264bab82070e3e8836b02d51 --local-dir checkpoints/dinov3
```

After downloading, the directory should contain `config.json` and `model.safetensors`. If both files are already in this directory, you can proceed directly to training.

## 4. Set Random Seed and Train

Copy [configs/paper.yaml](configs/paper.yaml) to `configs/paper_seed42.yaml`, and set the `experiment` section of the copy as follows so that outputs are written to a separate directory:

```yaml
experiment:
  seed: 42
  output_dir: outputs/reproduction/seed42/{source}
```

Run the corresponding command for your desired source. `--seed` overrides the random seed in the YAML file and initializes the random number generators for Python, NumPy, and PyTorch.

```shell
python train_biomass.py --config configs/paper_seed42.yaml --source camera --seed 42 --device cuda
python train_biomass.py --config configs/paper_seed42.yaml --source phone --seed 42 --device cuda
```

To reproduce multi-seed experiments, use seeds `42`, `46`, and `2026`. Create a separate config copy for each seed with the corresponding `experiment.seed` and an independent `experiment.output_dir`, then launch each training run with the matching `--seed`.

By default, training runs for 100 epochs with an input size of $512 \times 512$ and a batch size of 8. The DINOv3 encoder is frozen, and features are extracted from the 4th, 8th, and 12th Transformer blocks. Training uses AdamW with an initial learning rate of `3e-4`, weight decay of `1e-4`, and cosine annealing.

After each epoch, the model computes the macro-averaged MAE on the full training set in `eval()` mode with random augmentations disabled. The epoch with the lowest training MAE is saved as the best checkpoint, while validation metrics are used to report model performance.

| Output File                                        | Contents                                                     |
| -------------------------------------------------- | ------------------------------------------------------------ |
| `best_biomass.pt`                                  | Model checkpoint with the lowest macro-averaged MAE on the training set |
| `last_biomass.pt`                                  | Checkpoint from the last completed epoch, which can be used to resume training |
| `biomass_history.csv`                              | Per-epoch training and validation logs; model selection metric is `train_eval_mae_percent` |
| `best_train_metrics.json`, `best_val_metrics.json` | Training and validation metrics for the best checkpoint      |

For example, to resume camera training from the most recent saved checkpoint, keep the same config, source, and seed from that run:

```shell
python train_biomass.py --config configs/paper_seed42.yaml --source camera --seed 42 --device cuda --resume outputs/reproduction/seed42/camera/last_biomass.pt
```

## 5. Evaluate Best Weights

Evaluate the trained `best_biomass.pt` on the validation set of the corresponding source. If you already have a complete model checkpoint, point `--checkpoint` directly to that file and pass the corresponding config. `--source` specifies the source of the evaluation images.

```shell
python evaluate_biomass.py --config configs/paper_seed42.yaml --checkpoint outputs/reproduction/seed42/camera/best_biomass.pt --source camera --split val --device cuda --output-dir outputs/reproduction/seed42/eval_camera
python evaluate_biomass.py --config configs/paper_seed42.yaml --checkpoint outputs/reproduction/seed42/phone/best_biomass.pt --source phone --split val --device cuda --output-dir outputs/reproduction/seed42/eval_phone
```

The evaluation directory contains `val_predictions.csv` and `val_metrics.json`, recording per-image predictions and evaluation metrics, respectively. Metrics are computed separately for grass, total clover, and weeds, with `mean` representing the macro-average across the three classes. MAE and RMSE are in percentage points, MAPE is in percent, and $R^2$ is dimensionless.
