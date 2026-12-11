"""Compare no attention, standard CBAM, and DPA on a frozen DINOv3 baseline.

One minibatch of augmented inputs and its frozen encoder output is shared by
all three independent trainable heads. Each head has its own optimizer,
scheduler, training-only selection and checkpoints. Deterministic train/val
encoder features are cached in RAM for selection and final evaluation.
"""

import argparse
import copy
import csv
import json
import os
import sys
import platform
import random
import statistics
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import torch
import torchvision
import transformers
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader

from clover_dm.constants import TARGET_NAMES
from clover_dm.data import BiomassDataset
from clover_dm.regression import biomass_metrics, masked_mse
from clover_dm.utils import build_biomass_model, load_config, seed_everything
from attention_model import AttentionComparisonBiomassNet, ATTENTION_VARIANTS
from experiment_helpers import atomic_save, load_task_state, sha256, task_state

VARIANTS = ATTENTION_VARIANTS


def feature_cache(dataset, model, device, batch_size):
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0,
                        pin_memory=device.type == "cuda")
    parts = [[], [], []]
    targets, masks, names = [], [], []
    model.eval()
    with torch.inference_mode():
        for images, target, mask, batch_names in loader:
            features = model.encoder(images.to(device, non_blocking=True))
            for chunks, feature in zip(parts, features):
                chunks.append(feature.detach().cpu())
            targets.append(target)
            masks.append(mask)
            names.extend(batch_names)
    return tuple(torch.cat(chunks) for chunks in parts), torch.cat(targets), torch.cat(masks), names


def evaluate_cached(models, data, device, batch_size, want_predictions=False):
    features, target, mask, names = data
    prediction_parts = {name: [] for name in models}
    for model in models.values():
        model.eval()
    with torch.inference_mode():
        for start in range(0, len(names), batch_size):
            end = min(start + batch_size, len(names))
            batch = tuple(feature[start:end].to(device, non_blocking=True) for feature in features)
            for name, model in models.items():
                prediction_parts[name].append(model.forward_from_features(*batch).cpu().numpy())
    metrics, predictions = {}, {}
    for name, pieces in prediction_parts.items():
        prediction = np.concatenate(pieces)
        metrics[name] = biomass_metrics(prediction, target.numpy(), mask.numpy())
        if want_predictions:
            predictions[name] = prediction
    return metrics, predictions


def write_predictions(path, predictions, cached):
    _, target, mask, names = cached
    truth, mask = target.numpy(), mask.numpy()
    frame = pd.DataFrame({"image": names})
    for i, name in enumerate(TARGET_NAMES):
        frame[f"pred_{name}_percent"] = predictions[:, i] * 100
        if np.any(mask[:, i]):
            values = np.full(len(names), np.nan)
            values[mask[:, i]] = truth[mask[:, i], i] * 100
            frame[f"true_{name}_percent"] = values
    frame.to_csv(path, index=False)


def models_for_seed(config, backbone, seed, device):
    seed_everything(seed)
    model_cfg = config["model"]
    models = {}
    common_state = None
    for name in VARIANTS:
        seed_everything(seed)
        models[name] = AttentionComparisonBiomassNet(attention=name,
            backbone=backbone, backbone_name=model_cfg["backbone_name"],
            feature_layers=tuple(model_cfg["feature_layers"]),
            hidden_channels=int(model_cfg["hidden_channels"]), dropout=float(model_cfg["dropout"])).to(device)
        if common_state is None:
            common_state = task_state(models[name])
        else:
            missing, unexpected = models[name].load_state_dict(common_state, strict=False)
            allowed = ("encoder.backbone.", "low_attention.", "mid_attention.", "high_attention.")
            if unexpected or any(not key.startswith(allowed) for key in missing):
                raise RuntimeError("Unexpected mismatch when aligning common initial weights")
    seed_everything(seed)
    return models


def write_summary(output, seeds):
    summaries = {}
    for variant in VARIANTS:
        files = [output / variant / f"seed_{seed}" / "result.json" for seed in seeds]
        if not all(path.exists() for path in files):
            return
        runs = [json.loads(path.read_text(encoding="utf-8")) for path in files]
        summaries[variant] = {"seeds": list(seeds), "n": len(runs), "metrics": {},
                              "attention_module": ATTENTION_VARIANTS[variant],
                              "trainable_params": runs[0]["trainable_params"]}
        for metric in ("mae_percent", "rmse_percent", "r2"):
            values = [run["validation"]["mean"][metric] for run in runs]
            summaries[variant]["metrics"][metric] = {"values": values, "mean": statistics.mean(values),
                "sample_sd": statistics.stdev(values) if len(values) > 1 else None}
    (output / "summary.json").write_text(json.dumps(summaries, indent=2) + "\n", encoding="utf-8")
    rows = ["# DPA 与标准 CBAM 对比实验", "",
            "| Experiment | Attention Module | Trainable Params (M) | MAE (pp) ↓ | RMSE (pp) ↓ | R² ↑ |",
            "|:--|:--|--:|--:|--:|--:|"]
    labels = {"baseline": "Baseline", "cbam": "Baseline + CBAM", "dpa": "Baseline + DPA"}
    for variant, module in VARIANTS.items():
        values = summaries[variant]["metrics"]
        def show(metric):
            item = values[metric]
            return f"{item['mean']:.3f} ± {item['sample_sd']:.3f}" if item['sample_sd'] is not None else f"{item['mean']:.3f} (n=1)"
        params = summaries[variant]["trainable_params"] / 1e6
        rows.append(f"| {labels[variant]} | {module} | {params:.3f} | {show('mae_percent')} | {show('rmse_percent')} | {show('r2')} |")
    epochs = json.loads((output / "provenance.json").read_text(encoding="utf-8"))["epochs"]
    rows += ["", f"随机种子：{', '.join(map(str, seeds))}；SD 使用样本标准差（分母 n−1）。",
             "", f"每组训练 {epochs} 轮；使用无随机增强的训练集宏平均 MAE 选择检查点，仅在训练完成后评价验证集。",
             "", "三组固定 Blocks 8/16/24，全部关闭 Mscale，只改变三路特征图上的注意力。共享模块初始化权重、每批增强图像和 dropout 随机状态保持配对，各组优化器和权重独立。",
             "", "Standard CBAM 使用作者官方实现，保留 ReLU、带偏置的通道 MLP、7×7 空间卷积后的 BatchNorm，无新增残差；DPA 使用本项目原实现。来源与固定版本见 third_party/cbam/source.json。",
             "", "指标为 grass、total clover、weeds 三项的宏平均；MAE 和 RMSE 单位为百分比点。三次仅反映训练随机性，不反映验证样方抽样不确定性。",
             "", "这些值来自新运行，不能视为原先单次点估计的已知重复。"]
    (output / "注意力对比实验结果.md").write_text("\n".join(rows) + "\n", encoding="utf-8")


def run_seed(seed, config, backbone, datasets, cache, device, args, provenance):
    existing = [args.output / variant / f"seed_{seed}" / "result.json" for variant in VARIANTS]
    if all(p.exists() for p in existing):
        if any(json.loads(p.read_text(encoding="utf-8"))["provenance"] != provenance for p in existing):
            raise RuntimeError("Existing completed results have different provenance")
        print(f"Skipping complete seed {seed}", flush=True)
        return
    seed_dir = args.output / f"seed_{seed}"
    seed_dir.mkdir(parents=True, exist_ok=True)
    models = models_for_seed(config, backbone, seed, device)
    opts = {name: AdamW((p for p in model.parameters() if p.requires_grad),
                        lr=float(config["training"]["learning_rate"]),
                        weight_decay=float(config["training"]["weight_decay"])) for name, model in models.items()}
    schedulers = {name: CosineAnnealingLR(opt, T_max=args.epochs) for name, opt in opts.items()}
    loader = DataLoader(datasets["train"], batch_size=args.batch_size, shuffle=True,
                        num_workers=0, pin_memory=device.type == "cuda")
    resume_file = seed_dir / "resume.pt"
    if any(p.exists() for p in existing) and not resume_file.exists():
        raise RuntimeError(f"Partial final outputs with no resume state for seed {seed}")
    best = {name: float("inf") for name in VARIANTS}
    best_epoch = {name: 0 for name in VARIANTS}
    best_state = {}
    history = []
    start_epoch = 0
    if resume_file.exists():
        state = torch.load(resume_file, map_location="cpu", weights_only=False)
        if state["provenance"] != provenance:
            raise RuntimeError("Resume provenance differs from current experiment")
        for name in VARIANTS:
            load_task_state(models[name], state["models"][name])
            opts[name].load_state_dict(state["optimizers"][name])
            schedulers[name].load_state_dict(state["schedulers"][name])
        random.setstate(state["python_rng"])
        np.random.set_state(state["numpy_rng"])
        torch.set_rng_state(state["torch_rng"])
        if device.type == "cuda":
            torch.cuda.set_rng_state_all(state["cuda_rng"])
        start_epoch, best, best_epoch, best_state, history = (state[k] for k in ("epoch", "best", "best_epoch", "best_state", "history"))
        print(f"Resuming seed {seed} after epoch {start_epoch}", flush=True)

    for epoch in range(start_epoch, args.epochs):
        started = time.perf_counter()
        for model in models.values():
            model.train()
        losses = {name: 0.0 for name in VARIANTS}
        for images, target, mask, _ in loader:
            images, target, mask = (x.to(device, non_blocking=True) for x in (images, target, mask))
            with torch.no_grad():
                features = models["baseline"].encoder(images)
            dropout_state = torch.cuda.get_rng_state(device) if device.type == "cuda" else torch.get_rng_state()
            for name, model in models.items():
                if device.type == "cuda":
                    torch.cuda.set_rng_state(dropout_state, device)
                else:
                    torch.set_rng_state(dropout_state)
                opts[name].zero_grad(set_to_none=True)
                prediction = model.forward_from_features(*features)
                loss = masked_mse(prediction, target, mask)
                loss.backward()
                opts[name].step()
                losses[name] += float(loss.detach()) * len(images)
        scores, _ = evaluate_cached(models, cache["train"], device, args.batch_size)
        for name in VARIANTS:
            schedulers[name].step()
            score = scores[name]["mean"]["mae_percent"]
            if not np.isfinite(score):
                raise RuntimeError(f"Nonfinite training selection score: {name}")
            if score < best[name]:
                best[name], best_epoch[name] = score, epoch + 1
                best_state[name] = task_state(models[name])
        row = {"epoch": epoch + 1, "seconds": time.perf_counter() - started}
        for name in VARIANTS:
            row[f"{name}_train_mae"] = scores[name]["mean"]["mae_percent"]
            row[f"{name}_best_epoch"] = best_epoch[name]
            row[f"{name}_train_loss"] = losses[name] / len(datasets["train"])
        history.append(row)
        with (seed_dir / "history.csv").open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=row.keys())
            writer.writeheader()
            writer.writerows(history)
        if (epoch + 1) % args.save_every == 0 or epoch + 1 == args.epochs:
            atomic_save({"epoch": epoch + 1, "models": {n: task_state(m) for n, m in models.items()},
                         "optimizers": {n: o.state_dict() for n, o in opts.items()},
                         "schedulers": {n: s.state_dict() for n, s in schedulers.items()},
                         "best": best, "best_epoch": best_epoch, "best_state": best_state,
                         "history": history, "provenance": provenance, "python_rng": random.getstate(),
                         "numpy_rng": np.random.get_state(), "torch_rng": torch.get_rng_state(),
                         "cuda_rng": torch.cuda.get_rng_state_all() if device.type == "cuda" else None}, resume_file)
        print(f"seed={seed} epoch={epoch+1}/{args.epochs} seconds={row['seconds']:.1f} " +
              " ".join(f"{n}={scores[n]['mean']['mae_percent']:.3f}" for n in VARIANTS), flush=True)

    for name, model in models.items():
        load_task_state(model, best_state[name])
    scores, predictions = evaluate_cached(models, cache["val"], device, args.batch_size, True)
    for name in VARIANTS:
        directory = args.output / name / f"seed_{seed}"
        directory.mkdir(parents=True, exist_ok=True)
        run_config = copy.deepcopy(config)
        run_config["model"].update({"use_mscale": False, "use_dpa": name == "dpa", "attention_module": name})
        checkpoint = {"task_state": best_state[name], "config": run_config, "variant": name,
                      "attention_module": ATTENTION_VARIANTS[name],
                      "seed": seed, "epoch": best_epoch[name], "selection_train_mae": best[name],
                      "provenance": provenance}
        atomic_save(checkpoint, directory / "best_task.pt")
        write_predictions(directory / "val_predictions.csv", predictions[name], cache["val"])
        result = {"variant": name, "seed": seed, "epochs": args.epochs,
                  "attention_module": ATTENTION_VARIANTS[name],
                  "use_mscale": False, "feature_layers": [8, 16, 24],
                  "trainable_params": sum(p.numel() for p in models[name].parameters() if p.requires_grad),
                  "best_epoch": best_epoch[name], "selection_train_mae": best[name],
                  "n_train": len(datasets["train"]), "n_val": len(datasets["val"]),
                  "validation": scores[name], "provenance": provenance}
        (directory / "result.json").write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"Completed seed={seed} {name}: {scores[name]['mean']}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="cbamvsdpa/comparison.yaml")
    parser.add_argument("--device", help="Override training.device")
    parser.add_argument("--seeds", type=int, nargs="+", help="Override configured seeds")
    args = parser.parse_args()
    os.chdir(ROOT)
    config_path = Path(args.config).expanduser().resolve()
    config = load_config(config_path)
    if (config["data"]["source"] != "camera" or not config["model"]["pretrained_backbone"]
            or tuple(config["model"]["feature_layers"]) != (8, 16, 24)
            or config["model"].get("use_mscale", False)):
        raise ValueError("Comparison requires camera, pretrained DINOv3, blocks 8/16/24 and no Mscale")
    args.seeds = args.seeds if args.seeds is not None else config["experiment"]["seeds"]
    args.epochs = int(config["training"]["epochs"])
    args.batch_size = int(config["training"]["batch_size"])
    args.save_every = int(config["training"]["save_every"])
    if (not args.seeds or len(set(args.seeds)) != len(args.seeds) or
            min(args.epochs, args.batch_size, args.save_every) < 1):
        raise ValueError("Seeds must be distinct; training settings must be positive")
    args.output = Path(config["experiment"]["output_dir"]).expanduser().resolve()
    device = torch.device(args.device or config["training"]["device"])
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable")
    data_root = Path(config["data"]["root"]).expanduser().resolve()
    backbone_dir = Path(config["model"]["backbone_name"]).expanduser().resolve()
    provenance = {"config_sha256": sha256(config_path),
                  "backbone_sha256": sha256(backbone_dir / "model.safetensors"),
                  "train_csv_sha256": sha256(data_root / "camera/train.csv"),
                  "val_csv_sha256": sha256(data_root / "camera/val.csv"),
                  "runner_sha256": sha256(Path(__file__)),
                  "model_sha256": sha256(ROOT / "modelbase/DINOv3BiomassNet.py"),
                  "attention_model_sha256": sha256(Path(__file__).with_name("attention_model.py")),
                  "dpa_sha256": sha256(ROOT / "modelbase/DualPoolAttention.py"),
                  "cbam_sha256": sha256(Path(__file__).with_name("cbam_reference.py")),
                  "dataset_sha256": sha256(ROOT / "clover_dm/data.py"),
                  "helper_sha256": sha256(Path(__file__).with_name("experiment_helpers.py")),
                  "epochs": args.epochs, "python": platform.python_version(),
                  "torch": torch.__version__, "torchvision": torchvision.__version__,
                  "transformers": transformers.__version__, "numpy": np.__version__,
                  "device": torch.cuda.get_device_name(device) if device.type == "cuda" else str(device)}
    provenance_file = args.output / "provenance.json"
    if provenance_file.exists() and json.loads(provenance_file.read_text(encoding="utf-8")) != provenance:
        raise RuntimeError("Output directory belongs to a different experiment")
    if args.output.exists() and not provenance_file.exists() and any(args.output.iterdir()):
        raise RuntimeError("Output directory is not empty and has no matching provenance")
    datasets = {"train": BiomassDataset(data_root, "train", int(config["data"]["image_size"]), True, "camera"),
                "train_eval": BiomassDataset(data_root, "train", int(config["data"]["image_size"]), False, "camera"),
                "val": BiomassDataset(data_root, "val", int(config["data"]["image_size"]), False, "camera")}
    seed_everything(0)
    encoder_model = build_biomass_model(copy.deepcopy(config), pretrained=True).to(device).eval()
    backbone = encoder_model.encoder.backbone
    print("Caching frozen train/validation encoder features in RAM", flush=True)
    cache = {"train": feature_cache(datasets["train_eval"], encoder_model, device, args.batch_size),
             "val": feature_cache(datasets["val"], encoder_model, device, args.batch_size)}
    del encoder_model
    args.output.mkdir(parents=True, exist_ok=True)
    provenance_file.write_text(json.dumps(provenance, indent=2) + "\n", encoding="utf-8")
    for seed in args.seeds:
        run_seed(seed, config, backbone, datasets, cache, device, args, provenance)
    write_summary(args.output, args.seeds)
    print("All requested comparisons completed.", flush=True)


if __name__ == "__main__":
    main()
