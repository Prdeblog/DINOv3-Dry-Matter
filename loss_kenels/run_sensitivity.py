"""Paired DPA-width, Mscale-kernel and loss experiments for seed 5."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import random
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import torch
import torch.nn.functional as F
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader
import yaml

from clover_dm.constants import TARGET_NAMES
from clover_dm.data import BiomassDataset
from clover_dm.regression import biomass_metrics
from clover_dm.utils import seed_everything
from modelbase.DINOv3BiomassNet import FrozenDINOv3BiomassNet
from modelbase.HyperparameterSensitivityBiomassNet import HyperparameterSensitivityBiomassNet

SPECS = {
    "dpa32": (32, (3, 5), "mse"), "kernels33": (64, (3, 3), "mse"),
    "kernels37": (64, (3, 7), "mse"),
    "dpa128": (128, (3, 5), "mse"), "smooth_l1": (64, (3, 5), "smooth_l1"),
}
PREFIX = "encoder.backbone."


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def state(model):
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items() if not k.startswith(PREFIX)}


def load_state(model, values):
    missing, unexpected = model.load_state_dict(values, strict=False)
    if unexpected or any(not k.startswith(PREFIX) for k in missing):
        raise ValueError(f"Invalid task weights: {missing}, {unexpected}")


def atomic_save(value, path):
    tmp = path.with_name(path.name + ".tmp")
    torch.save(value, tmp)
    os.replace(tmp, path)


def sensitivity_loss(prediction, target, mask, kind, beta):
    if prediction.shape != target.shape or target.shape != mask.shape:
        raise ValueError("Prediction, target and mask shapes must agree")
    if kind == "mse":
        error = (prediction - target).square()
    elif kind == "smooth_l1":
        error = F.smooth_l1_loss(prediction, target, beta=beta, reduction="none")
    else:
        raise ValueError(f"Unknown loss: {kind}")
    weights = mask.to(dtype=prediction.dtype)
    return (error * weights).sum() / weights.sum().clamp_min(1)


def validate(cfg):
    variants = cfg["variants"]
    found = {name: (spec["dpa_width"], tuple(spec["mscale_kernels"]), spec["loss"])
             for name, spec in variants.items()}
    if found != SPECS:
        raise ValueError("Variant specifications must match the five configured rows")
    if (cfg["experiment"]["seed"] != 5 or cfg["data"]["source"] != "camera" or
            tuple(cfg["model"]["feature_layers"]) != (8, 16, 24) or
            not cfg["model"]["pretrained_backbone"]):
        raise ValueError("Expected seed 5, camera data and pretrained DINOv3 layers 8/16/24")
    train = cfg["training"]
    if min(train["epochs"], train["batch_size"], train["save_every"], train["smooth_l1_beta"]) <= 0:
        raise ValueError("Epochs, batch size, save interval and Smooth L1 beta must be positive")


def feature_cache(dataset, encoder, device, batch_size):
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    features = [[], [], []]
    labels, masks, names = [], [], []
    encoder.eval()
    with torch.inference_mode():
        for images, target, mask, image_names in loader:
            for chunks, value in zip(features, encoder(images.to(device))):
                chunks.append(value.cpu())
            labels.append(target)
            masks.append(mask)
            names.extend(image_names)
    return tuple(torch.cat(x) for x in features), torch.cat(labels), torch.cat(masks), names


def evaluate(models, cache, device, batch_size):
    features, target, mask, names = cache
    predictions = {name: [] for name in models}
    for model in models.values():
        model.eval()
    with torch.inference_mode():
        for start in range(0, len(names), batch_size):
            batch = tuple(x[start:start + batch_size].to(device) for x in features)
            for name, model in models.items():
                predictions[name].append(model.forward_from_features(*batch).cpu().numpy())
    predictions = {name: np.concatenate(parts) for name, parts in predictions.items()}
    metrics = {name: biomass_metrics(pred, target.numpy(), mask.numpy()) for name, pred in predictions.items()}
    return metrics, predictions


def build_models(cfg, backbone, device):
    options = cfg["model"]
    common_args = dict(backbone=backbone, backbone_name=options["backbone_name"],
                       feature_layers=tuple(options["feature_layers"]),
                       hidden_channels=int(options["hidden_channels"]), dropout=float(options["dropout"]))
    seed_everything(5)
    reference = HyperparameterSensitivityBiomassNet(**common_args)
    initial = state(reference)
    del reference
    models = {}
    for name, spec in cfg["variants"].items():
        seed_everything(5)
        model = HyperparameterSensitivityBiomassNet(dpa_width=spec["dpa_width"],
                                                    mscale_kernels=spec["mscale_kernels"], **common_args)
        local = model.state_dict()
        common = {k: v for k, v in initial.items() if k in local and v.shape == local[k].shape}
        missing, unexpected = model.load_state_dict(common, strict=False)
        changed = {k for k in initial if k not in common}
        if unexpected or any(not k.startswith(PREFIX) and k not in changed for k in missing):
            raise RuntimeError("Failed to align shared model initialization")
        models[name] = model.to(device)
    seed_everything(5)
    return models


def write_predictions(path, predictions, cache):
    _, targets, masks, names = cache
    target, mask = targets.numpy(), masks.numpy()
    with path.open("w", encoding="utf-8", newline="") as stream:
        fields = ["image"] + [f"pred_{n}_percent" for n in TARGET_NAMES] + [f"true_{n}_percent" for n in TARGET_NAMES]
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for i, name in enumerate(names):
            row = {"image": name}
            for j, label in enumerate(TARGET_NAMES):
                row[f"pred_{label}_percent"] = float(predictions[i, j] * 100)
                row[f"true_{label}_percent"] = float(target[i, j] * 100) if mask[i, j] else ""
            writer.writerow(row)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="loss_kenels/sensitivity.yaml")
    parser.add_argument("--device", help="Override training.device")
    args = parser.parse_args()
    os.chdir(ROOT)
    config_path = Path(args.config).expanduser().resolve()
    cfg = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    validate(cfg)
    train = cfg["training"]
    device = torch.device(args.device or train["device"])
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable")
    output = Path(cfg["experiment"]["output_dir"]).resolve()
    data_root = Path(cfg["data"]["root"]).resolve()
    model_path = Path(cfg["model"]["backbone_name"]).resolve()
    provenance = {"config_sha256": digest(config_path), "runner_sha256": digest(__file__),
                  "backbone_sha256": digest(model_path / "model.safetensors"),
                  "train_csv_sha256": digest(data_root / "camera/train.csv"),
                  "val_csv_sha256": digest(data_root / "camera/val.csv"),
                  "model_sha256": digest(ROOT / "modelbase/DINOv3BiomassNet.py"),
                  "variant_sha256": digest(ROOT / "modelbase/HyperparameterSensitivityBiomassNet.py"),
                  "mscale_sha256": digest(ROOT / "modelbase/Mscale.py"),
                  "dpa_sha256": digest(ROOT / "modelbase/DualPoolAttention.py"),
                  "data_sha256": digest(ROOT / "clover_dm/data.py"),
                  "torch": torch.__version__, "device": str(device)}
    provenance_file = output / "provenance.json"
    if provenance_file.exists() and json.loads(provenance_file.read_text(encoding="utf-8")) != provenance:
        raise RuntimeError("Output directory belongs to a different experiment")
    if output.exists() and not provenance_file.exists() and any(output.iterdir()):
        raise RuntimeError("Output directory is not empty and lacks matching provenance")
    if (output / "summary.json").exists():
        raise RuntimeError("Experiment is already complete; refusing to overwrite")
    datasets = {"train": BiomassDataset(data_root, "train", cfg["data"]["image_size"], True, "camera"),
                "train_eval": BiomassDataset(data_root, "train", cfg["data"]["image_size"], False, "camera"),
                "val": BiomassDataset(data_root, "val", cfg["data"]["image_size"], False, "camera")}
    seed_everything(0)
    encoder_model = FrozenDINOv3BiomassNet(backbone_name=str(model_path),
                    feature_layers=tuple(cfg["model"]["feature_layers"]), pretrained_backbone=True,
                    local_files_only=cfg["model"]["local_files_only"], use_mscale=False, use_dpa=False).to(device)
    backbone = encoder_model.encoder.backbone
    print("Caching deterministic training features in RAM", flush=True)
    cache = {"train_eval": feature_cache(datasets["train_eval"], encoder_model.encoder,
                                          device, train["batch_size"])}
    del encoder_model
    models = build_models(cfg, backbone, device)
    opts = {name: AdamW((p for p in m.parameters() if p.requires_grad),
                        lr=float(train["learning_rate"]), weight_decay=float(train["weight_decay"]))
            for name, m in models.items()}
    schedulers = {name: CosineAnnealingLR(opt, T_max=train["epochs"]) for name, opt in opts.items()}
    loader = DataLoader(datasets["train"], batch_size=train["batch_size"], shuffle=True,
                        num_workers=cfg["data"]["num_workers"], pin_memory=device.type == "cuda")
    output.mkdir(parents=True, exist_ok=True)
    provenance_file.write_text(json.dumps(provenance, indent=2) + "\n", encoding="utf-8")
    best = {name: float("inf") for name in models}
    best_epoch, best_state, history, start = {name: 0 for name in models}, {}, [], 0
    resume = output / "resume.pt"
    if resume.exists():
        saved = torch.load(resume, map_location="cpu", weights_only=False)
        if saved["provenance"] != provenance:
            raise RuntimeError("Resume provenance differs from current experiment")
        for name in models:
            load_state(models[name], saved["models"][name])
            opts[name].load_state_dict(saved["optimizers"][name])
            schedulers[name].load_state_dict(saved["schedulers"][name])
        random.setstate(saved["python_rng"])
        np.random.set_state(saved["numpy_rng"])
        torch.set_rng_state(saved["torch_rng"])
        if device.type == "cuda":
            torch.cuda.set_rng_state_all(saved["cuda_rng"])
        start, best, best_epoch, best_state, history = (saved[k] for k in ("epoch", "best", "best_epoch", "best_state", "history"))
        del saved
    for epoch in range(start, train["epochs"]):
        started = time.perf_counter()
        for model in models.values():
            model.train()
        losses = {name: 0.0 for name in models}
        for images, target, mask, _ in loader:
            images, target, mask = (x.to(device, non_blocking=True) for x in (images, target, mask))
            with torch.no_grad():
                features = models["dpa32"].encoder(images)
            rng = torch.cuda.get_rng_state(device) if device.type == "cuda" else torch.get_rng_state()
            for name, model in models.items():
                if device.type == "cuda":
                    torch.cuda.set_rng_state(rng, device)
                else:
                    torch.set_rng_state(rng)
                opts[name].zero_grad(set_to_none=True)
                pred = model.forward_from_features(*features)
                loss = sensitivity_loss(pred, target, mask, cfg["variants"][name]["loss"], train["smooth_l1_beta"])
                loss.backward()
                opts[name].step()
                losses[name] += float(loss.detach()) * len(images)
        scores, _ = evaluate(models, cache["train_eval"], device, train["batch_size"])
        row = {"epoch": epoch + 1, "seconds": time.perf_counter() - started}
        for name in models:
            schedulers[name].step()
            score = scores[name]["mean"]["mae_percent"]
            if not np.isfinite(score):
                raise RuntimeError(f"Nonfinite training MAE: {name}")
            if score < best[name]:
                best[name], best_epoch[name], best_state[name] = score, epoch + 1, state(models[name])
            row[f"{name}_train_mae"] = score
            row[f"{name}_best_epoch"] = best_epoch[name]
            row[f"{name}_train_loss"] = losses[name] / len(datasets["train"])
        history.append(row)
        with (output / "history.csv").open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=row.keys())
            writer.writeheader()
            writer.writerows(history)
        if (epoch + 1) % train["save_every"] == 0 or epoch + 1 == train["epochs"]:
            atomic_save({"epoch": epoch + 1, "models": {n: state(m) for n, m in models.items()},
                         "optimizers": {n: o.state_dict() for n, o in opts.items()},
                         "schedulers": {n: s.state_dict() for n, s in schedulers.items()},
                         "best": best, "best_epoch": best_epoch, "best_state": best_state,
                         "history": history, "provenance": provenance, "python_rng": random.getstate(),
                         "numpy_rng": np.random.get_state(), "torch_rng": torch.get_rng_state(),
                         "cuda_rng": torch.cuda.get_rng_state_all() if device.type == "cuda" else None}, resume)
        print(f"seed=5 epoch={epoch+1}/{train['epochs']} seconds={row['seconds']:.1f}", flush=True)
    for name, model in models.items():
        load_state(model, best_state[name])
    print("Training completed; caching validation features for final evaluation", flush=True)
    cache["val"] = feature_cache(datasets["val"], models["dpa32"].encoder,
                                 device, train["batch_size"])
    scores, predictions = evaluate(models, cache["val"], device, train["batch_size"])
    summary = {}
    for name, model in models.items():
        dest = output / name
        dest.mkdir(exist_ok=True)
        result = {"variant": name, "seed": 5, "epochs": train["epochs"], "settings": cfg["variants"][name],
                  "smooth_l1_beta": train["smooth_l1_beta"] if name == "smooth_l1" else None,
                  "trainable_params": sum(p.numel() for p in model.parameters() if p.requires_grad),
                  "best_epoch": best_epoch[name], "selection_train_mae": best[name],
                  "n_train": len(datasets["train"]), "n_val": len(datasets["val"]),
                  "validation": scores[name], "provenance": provenance}
        atomic_save({"task_state": best_state[name], "config": cfg, "result": result}, dest / "best_task.pt")
        write_predictions(dest / "val_predictions.csv", predictions[name], cache["val"])
        (dest / "result.json").write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        summary[name] = result
    (output / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Completed five sensitivity variants: {output}", flush=True)


if __name__ == "__main__":
    main()
