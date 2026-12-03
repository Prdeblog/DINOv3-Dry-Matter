# DINOv3 牧草干物质组成估计

本项目从牧草冠层 RGB 图像估计草、总三叶草和杂草的干物质比例。以下命令在项目根目录运行。

## 1. 安装环境

以下使用 Python 3.10 和 CUDA 11.8 版 PyTorch，适用于有兼容 NVIDIA 驱动的 Windows 或 Linux 环境。[PyTorch 安装说明](https://pytorch.org/get-started/previous-versions/#v251)

```shell
conda create -n pasture-dinov3 python=3.10 -y
conda activate pasture-dinov3
python -m pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu118
python -m pip install transformers==4.56.0 huggingface-hub==0.36.2 numpy==1.26.4 pandas==2.3.3 Pillow==11.3.0 PyYAML==6.0.3
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

使用 CPU 时，把 PyTorch 安装命令中的索引改为 `https://download.pytorch.org/whl/cpu`，并将以下训练和评估命令中的 `--device cuda` 改为 `--device cpu`。

## 2. 下载并准备数据

数据来自 VistaMilk 的 **Irish Grass Clover Dataset**，采用 CC BY-NC-SA 4.0 许可。在 Zenodo 下载 `camera.zip` 和 `phone.zip`，分别对应有标签的相机和手机图像。只训练一种来源时，下载对应的压缩包即可。[Zenodo 数据集与下载页](https://doi.org/10.5281/zenodo.14191859)

把下载的压缩包放到项目根目录，然后解压到 `data/`。解压使用数据发布方提供的训练和验证划分。

```shell
python -m zipfile -e camera.zip data
python -m zipfile -e phone.zip data
```

脚本读取以下目录和文件。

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

| 来源参数 | 训练图像 | 验证图像 |
| -------- | -------: | -------: |
| `camera` |      418 |      107 |
| `phone`  |       17 |      107 |

每行 CSV 通过 `Image Name` 与 `images/` 下的原始文件名匹配。监督标签使用 `Grass Dried`、`Clover Dried` 和 `Weeds Dried` 三列。数据放在其他位置时，在训练和评估命令中加上 `--data-root <数据根目录>`，该目录应直接包含 `camera/` 或 `phone/`。

## 3. 下载 DINOv3 预训练权重

训练使用 Meta 的 `facebook/dinov3-vitl16-pretrain-lvd1689m`。先登录 Hugging Face，在模型页申请访问。获得权限后，在终端登录并下载配置和权重到 `checkpoints/dinov3/`。[DINOv3 模型与访问申请](https://huggingface.co/facebook/dinov3-vitl16-pretrain-lvd1689m)

```shell
hf auth login
hf download facebook/dinov3-vitl16-pretrain-lvd1689m config.json model.safetensors --revision ea8dc2863c51be0a264bab82070e3e8836b02d51 --local-dir checkpoints/dinov3
```

下载完成后，目录应包含 `config.json` 和 `model.safetensors`。如果两文件已位于该目录，可直接训练。

## 4. 指定随机种子并训练

复制 [configs/paper.yaml](configs/paper.yaml) 为 `configs/paper_seed42.yaml`，把副本的 `experiment` 段设为以下内容，让本次输出写入独立目录。

```yaml
experiment:
  seed: 42
  output_dir: outputs/reproduction/seed42/{source}
```

选择所需的来源运行对应命令。`--seed` 会覆盖 YAML 中的随机种子，并初始化 Python、NumPy 和 PyTorch 的随机数生成器。

```shell
python train_biomass.py --config configs/paper_seed42.yaml --source camera --seed 42 --device cuda
python train_biomass.py --config configs/paper_seed42.yaml --source phone --seed 42 --device cuda
```

复现多种子实验时，分别使用 `42`、`46` 和 `2026`。为每个种子复制一份配置，设置对应的 `experiment.seed` 和独立的 `experiment.output_dir`，再用相同的 `--seed` 启动各次训练。

默认训练 100 轮，输入为 512 × 512，批量大小为 8。DINOv3 编码器冻结，提取第 4、8、12 个 Transformer 块的特征。训练使用 AdamW，初始学习率为 `3e-4`，权重衰减为 `1e-4`，并使用余弦退火。

每轮结束后，模型在 `eval()` 模式下用关闭随机增强的完整训练集计算宏平均 MAE。训练 MAE 最低的轮次保存为最佳检查点，验证集指标用于报告模型表现。

| 输出文件                                           | 内容                                                    |
| -------------------------------------------------- | ------------------------------------------------------- |
| `best_biomass.pt`                                  | 训练集宏平均 MAE 最低的模型检查点                       |
| `last_biomass.pt`                                  | 最后完成轮次的检查点，可用于继续训练                    |
| `biomass_history.csv`                              | 每轮训练与验证日志，选模指标为 `train_eval_mae_percent` |
| `best_train_metrics.json`、`best_val_metrics.json` | 最佳检查点在训练集和验证集上的指标                      |

例如，从相机训练的最近一次保存点继续训练时，沿用该次运行的配置、来源和种子。

```shell
python train_biomass.py --config configs/paper_seed42.yaml --source camera --seed 42 --device cuda --resume outputs/reproduction/seed42/camera/last_biomass.pt
```

## 5. 评估最佳权重

使用训练得到的 `best_biomass.pt`，在对应来源的验证集上评估。若已有完整的模型检查点，直接将 `--checkpoint` 指向该文件，并传入对应的配置。`--source` 指评估图像的来源。

```shell
python evaluate_biomass.py --config configs/paper_seed42.yaml --checkpoint outputs/reproduction/seed42/camera/best_biomass.pt --source camera --split val --device cuda --output-dir outputs/reproduction/seed42/eval_camera
python evaluate_biomass.py --config configs/paper_seed42.yaml --checkpoint outputs/reproduction/seed42/phone/best_biomass.pt --source phone --split val --device cuda --output-dir outputs/reproduction/seed42/eval_phone
```

评估目录包含 `val_predictions.csv` 和 `val_metrics.json`，分别记录逐图预测和指标。指标按草、总三叶草和杂草分别计算，`mean` 为三类的宏平均。MAE 和 RMSE 的单位为百分点，MAPE 的单位为百分比，R² 无量纲。
