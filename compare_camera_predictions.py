"""Compare biomass predictions from multiple models on camera images."""

import argparse
import csv
import gc
import math
from pathlib import Path
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from PIL import Image

from clover_dm.data import load_image
from clover_dm.utils import get_device, load_biomass_checkpoint


COMPONENTS = ("grass", "clover", "weeds")
COMPONENT_LABELS = ("Grass", "Clover", "Weeds")
COMPONENT_COLORS = ("#009E73", "#E69F00", "#CC79A7")
ARCHITECTURE_LABELS = {
    "frozen_dinov3_vitl16_mscale_dpa": "DINOv3 + Mscale-DPA (ours)",
    "dinov3": "DINOv3 + Mscale-DPA (ours)",
    "vgg16": "VGG16",
    "resnet50": "ResNet50",
    "densenet121": "DenseNet121",
    "efficientnet_b0": "EfficientNet-B0",
    "mobilenet_v3_large": "MobileNetV3-Large",
    "convnext_tiny": "ConvNeXt-Tiny",
    "regnet_y_400mf": "RegNetY-400MF",
    "swin_t": "Swin-T",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--image",
        type=Path,
        nargs="+",
        help=(
            "Camera image(s) to compare. When omitted, representative images "
            "are selected from data/camera/val.csv."
        ),
    )
    parser.add_argument(
        "--checkpoint",
        action="append",
        default=[],
        metavar="NAME=PATH",
        help=(
            "Model label and checkpoint. Repeat for multiple models. When omitted, "
            "all camera checkpoints under outputs/ are discovered automatically."
        ),
    )
    parser.add_argument("--data-root", type=Path, default=Path("data"))
    parser.add_argument("--sample-count", type=int, default=1)
    parser.add_argument(
        "--image-size",
        type=int,
        default=512,
        help="Square inference size used by the checkpoints (default: 512).",
    )
    parser.add_argument("--device", default="auto")
    parser.add_argument(
        "--output-dir", type=Path, default=Path("outputs/figures")
    )
    parser.add_argument("--stem", default="camera_model_prediction_comparison")
    parser.add_argument(
        "--layout",
        choices=("image-grid", "bars"),
        default="image-grid",
        help="Use one image tile per model or the combined stacked-bar layout.",
    )
    parser.add_argument(
        "--columns",
        type=int,
        default=3,
        help="Number of image columns used by the image-grid layout.",
    )
    parser.add_argument(
        "--formats",
        nargs="+",
        choices=("png", "pdf", "svg"),
        default=("png", "pdf"),
    )
    parser.add_argument("--dpi", type=int, default=600)
    return parser.parse_args()


def parse_checkpoint_specs(specs: Sequence[str]) -> List[Tuple[str, Path]]:
    checkpoints: List[Tuple[str, Path]] = []
    labels = set()
    for spec in specs:
        if "=" not in spec:
            raise ValueError(
                "Checkpoint must use NAME=PATH syntax, received: {!r}".format(spec)
            )
        label, raw_path = spec.split("=", 1)
        label, path = label.strip(), Path(raw_path.strip())
        if not label or not raw_path.strip():
            raise ValueError("Checkpoint name and path cannot be empty: {!r}".format(spec))
        if label in labels:
            raise ValueError("Duplicate checkpoint label: {}".format(label))
        if not path.is_file():
            raise FileNotFoundError("Checkpoint not found: {}".format(path))
        labels.add(label)
        checkpoints.append((label, path))
    return checkpoints


def discover_camera_checkpoints(outputs_root: Path = Path("outputs")) -> List[Tuple[str, Path]]:
    discovered: List[Tuple[str, Path]] = []
    proposed = [
        (
            "DINOv3 + Mscale-DPA (ours)",
            outputs_root / "biomass_run" / "camera" / "best_biomass.pt",
        )
    ]
    baseline_root = outputs_root / "baselines"
    for path in sorted(baseline_root.glob("*/camera/best_biomass.pt")):
        architecture = path.parents[1].name
        proposed.append((ARCHITECTURE_LABELS.get(architecture, architecture), path))
    for label, path in proposed:
        if path.is_file():
            discovered.append((label, path))
    if not discovered:
        raise FileNotFoundError(
            "No camera checkpoints found. Pass one or more --checkpoint NAME=PATH options."
        )
    return discovered


def load_camera_labels(data_root: Path) -> pd.DataFrame:
    frames = []
    for split in ("train", "val"):
        csv_path = data_root / "camera" / "{}.csv".format(split)
        if not csv_path.is_file():
            continue
        frame = pd.read_csv(csv_path)
        required = {"Image Name", "Grass Dried", "Clover Dried", "Weeds Dried"}
        missing = required - set(frame.columns)
        if missing:
            raise ValueError("{} is missing columns: {}".format(csv_path, sorted(missing)))
        frame = frame.copy()
        frame["split"] = split
        frames.append(frame)
    if not frames:
        return pd.DataFrame()
    combined = pd.concat(frames, ignore_index=True)
    return combined.drop_duplicates(subset="Image Name", keep="last").set_index("Image Name")


def select_diverse_camera_images(
    data_root: Path, sample_count: int
) -> Tuple[List[Path], pd.DataFrame]:
    if sample_count < 1:
        raise ValueError("--sample-count must be at least 1")
    labels = load_camera_labels(data_root)
    if labels.empty:
        raise FileNotFoundError("No camera label CSV files found under {}".format(data_root))
    validation = labels[labels["split"] == "val"].copy()
    if validation.empty:
        raise ValueError("Camera validation CSV contains no samples")

    columns = ["Grass Dried", "Clover Dried", "Weeds Dried"]
    values = validation[columns].to_numpy(dtype=np.float64)
    count = min(sample_count, len(validation))
    centroid = values.mean(axis=0)
    selected = [int(np.argmin(np.linalg.norm(values - centroid, axis=1)))]
    while len(selected) < count:
        distances = np.stack(
            [np.linalg.norm(values - values[index], axis=1) for index in selected]
        )
        min_distances = distances.min(axis=0)
        min_distances[selected] = -1.0
        selected.append(int(np.argmax(min_distances)))

    image_dir = data_root / "camera" / "images"
    image_paths = [image_dir / str(validation.index[index]) for index in selected]
    missing = [path for path in image_paths if not path.is_file()]
    if missing:
        raise FileNotFoundError("Camera image not found: {}".format(missing[0]))
    return image_paths, labels


def ground_truth_for_images(
    image_paths: Sequence[Path], labels: pd.DataFrame
) -> Dict[str, np.ndarray]:
    if labels.empty:
        return {}
    columns = ["Grass Dried", "Clover Dried", "Weeds Dried"]
    truth = {}
    for path in image_paths:
        if path.name in labels.index:
            row = labels.loc[path.name]
            truth[path.name] = row[columns].to_numpy(dtype=np.float64)
    return truth


def predict_models(
    checkpoints: Sequence[Tuple[str, Path]],
    image_paths: Sequence[Path],
    device: torch.device,
    image_size: int,
) -> Dict[str, np.ndarray]:
    predictions: Dict[str, np.ndarray] = {}
    for model_index, (label, checkpoint_path) in enumerate(checkpoints, start=1):
        print(
            "[{}/{}] Loading {} from {}".format(
                model_index, len(checkpoints), label, checkpoint_path
            ),
            flush=True,
        )
        model = load_biomass_checkpoint(checkpoint_path, device)

        tensors = [load_image(path, image_size)[0] for path in image_paths]
        batch = torch.stack(tensors).to(device)
        with torch.inference_mode():
            raw = model(batch).detach().cpu().numpy() * 100.0
        predictions[label] = raw[:, [0, 1, 4]]
        del batch, model, tensors
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
    return predictions


def configure_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "DejaVu Sans"],
            "font.size": 8.5,
            "axes.labelsize": 9,
            "axes.titlesize": 9.5,
            "axes.linewidth": 0.8,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "legend.fontsize": 8,
            "legend.frameon": False,
            "figure.facecolor": "white",
            "savefig.facecolor": "white",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def _bar_label(label: str, prediction: np.ndarray, truth: Optional[np.ndarray]) -> str:
    if truth is None:
        return label
    mae = float(np.mean(np.abs(prediction - truth)))
    return "{}\nMAE {:.2f} pp".format(label, mae)


def plot_bar_comparison(
    image_paths: Sequence[Path],
    predictions: Mapping[str, np.ndarray],
    truth: Mapping[str, np.ndarray],
) -> plt.Figure:
    model_count = len(predictions)
    row_height = max(2.8, 0.31 * (model_count + 1) + 1.0)
    figure = plt.figure(figsize=(11.0, row_height * len(image_paths)))
    grid = figure.add_gridspec(
        len(image_paths), 2, width_ratios=(1.0, 3.25), hspace=0.42, wspace=0.12
    )
    for image_index, image_path in enumerate(image_paths):
        sample_truth = truth.get(image_path.name)
        rows: List[Tuple[str, np.ndarray, bool]] = []
        if sample_truth is not None:
            rows.append(("Observed", sample_truth, True))
        for label, values in predictions.items():
            prediction = values[image_index]
            rows.append((_bar_label(label, prediction, sample_truth), prediction, False))

        image_axis = figure.add_subplot(grid[image_index, 0])
        with Image.open(image_path) as source:
            image_axis.imshow(source.convert("RGB"))
        image_axis.set_xticks([])
        image_axis.set_yticks([])
        for spine in image_axis.spines.values():
            spine.set_visible(True)
            spine.set_color("#555555")
            spine.set_linewidth(0.7)
        image_axis.set_title(
            "({}) {}".format(chr(ord("a") + image_index * 2), image_path.name),
            loc="left",
            pad=5,
        )

        prediction_grid = grid[image_index, 1].subgridspec(
            1, 2, width_ratios=(1.55, 4.0), wspace=0.04
        )
        label_axis = figure.add_subplot(prediction_grid[0, 0])
        bar_axis = figure.add_subplot(prediction_grid[0, 1])

        y_positions = np.arange(len(rows))
        left = np.zeros(len(rows), dtype=np.float64)
        for component_index, (component, color) in enumerate(
            zip(COMPONENT_LABELS, COMPONENT_COLORS)
        ):
            widths = np.asarray([row[1][component_index] for row in rows])
            bars = bar_axis.barh(
                y_positions,
                widths,
                left=left,
                height=0.68,
                color=color,
                edgecolor="white",
                linewidth=0.5,
                label=component,
            )
            for bar, width in zip(bars, widths):
                if width >= 6.0:
                    bar_axis.text(
                        bar.get_x() + bar.get_width() / 2.0,
                        bar.get_y() + bar.get_height() / 2.0,
                        "{:.1f}".format(width),
                        ha="center",
                        va="center",
                        fontsize=7,
                        color="white" if component_index != 1 else "#222222",
                        fontweight="bold",
                    )
            left += widths

        bar_axis.set_yticks([])
        bar_axis.invert_yaxis()
        bar_axis.set_xlim(0, 100)
        bar_axis.set_xlabel("Biomass composition (%)")
        bar_axis.xaxis.grid(True, color="#D9D9D9", linewidth=0.6)
        bar_axis.set_axisbelow(True)
        bar_axis.set_title(
            "({}) Model predictions".format(chr(ord("a") + image_index * 2 + 1)),
            loc="left",
            pad=5,
        )
        label_axis.set_xlim(0, 1)
        label_axis.set_ylim(-0.5, len(rows) - 0.5)
        label_axis.invert_yaxis()
        label_axis.axis("off")
        for row_index, (row_label, _, is_observed) in enumerate(rows):
            label_axis.text(
                0.98,
                row_index,
                row_label,
                ha="right",
                va="center",
                fontsize=8,
                fontweight="bold" if is_observed else "normal",
            )
        if image_index == 0:
            bar_axis.legend(
                loc="lower right",
                bbox_to_anchor=(1.0, 1.04),
                ncol=len(COMPONENTS),
            )
    return figure


def _compact_model_label(label: str, width: int = 17) -> str:
    replacements = {
        "DINOv3 + Mscale-DPA (ours)": "DINOv3-MDPA (ours)",
        "MobileNetV3-Large": "MobileNetV3",
    }
    compact = replacements.get(label, label)
    if len(compact) <= width:
        return compact
    return compact[: width - 1] + "~"


def _single_prediction_text(
    prediction: np.ndarray, truth: Optional[np.ndarray]
) -> str:
    abbreviations = ("G", "C", "W")
    if truth is None:
        return "\n".join(
            "{}  {:>5.1f}%".format(name, value)
            for name, value in zip(abbreviations, prediction)
        )
    lines = ["      Observed -> Predicted"]
    lines.extend(
        "{}       {:>5.1f} -> {:>5.1f}".format(name, observed, predicted)
        for name, observed, predicted in zip(abbreviations, truth, prediction)
    )
    return "\n".join(lines)


def plot_image_grid_comparison(
    image_paths: Sequence[Path],
    predictions: Mapping[str, np.ndarray],
    truth: Mapping[str, np.ndarray],
    columns: int,
) -> plt.Figure:
    if columns < 1:
        raise ValueError("--columns must be at least 1")
    tile_count = len(image_paths) * len(predictions)
    column_count = min(columns, tile_count)
    row_count = int(math.ceil(tile_count / column_count))
    table_font_size = 7.0
    table_height = 0.62
    figure = plt.figure(
        figsize=(3.15 * column_count, (3.35 + table_height) * row_count)
    )
    grid = figure.add_gridspec(row_count, column_count, hspace=0.28, wspace=0.10)

    rank = 0
    for image_index, image_path in enumerate(image_paths):
        sample_truth = truth.get(image_path.name)
        for label, values in predictions.items():
            rank += 1
            prediction = values[image_index]
            row_index, column_index = divmod(rank - 1, column_count)
            tile_grid = grid[row_index, column_index].subgridspec(
                2, 1, height_ratios=(3.0, table_height), hspace=0.04
            )
            image_axis = figure.add_subplot(tile_grid[0, 0])
            table_axis = figure.add_subplot(tile_grid[1, 0])
            with Image.open(image_path) as source:
                image_axis.imshow(source.convert("RGB"))
            image_axis.set_xticks([])
            image_axis.set_yticks([])
            for spine in image_axis.spines.values():
                spine.set_visible(True)
                spine.set_color("#555555")
                spine.set_linewidth(0.7)

            title = "#{:02d}  {}\n{}".format(
                rank, _compact_model_label(label, width=28), image_path.stem
            )
            if sample_truth is not None:
                mae = float(np.mean(np.abs(prediction - sample_truth)))
                title += "  |error| = {:.2f} pp".format(mae)
            image_axis.set_title(
                title, fontsize=8, fontweight="bold", loc="left", pad=4
            )
            table_axis.set_xlim(0, 1)
            table_axis.set_ylim(0, 1)
            table_axis.axis("off")
            table_axis.text(
                0.015,
                0.98,
                _single_prediction_text(prediction, sample_truth),
                transform=table_axis.transAxes,
                ha="left",
                va="top",
                fontsize=table_font_size,
                family="monospace",
                color="#111111",
                linespacing=1.08,
            )
    for empty_index in range(tile_count, row_count * column_count):
        row_index, column_index = divmod(empty_index, column_count)
        empty_axis = figure.add_subplot(grid[row_index, column_index])
        empty_axis.axis("off")
    return figure


def write_results_csv(
    path: Path,
    image_paths: Sequence[Path],
    checkpoints: Sequence[Tuple[str, Path]],
    predictions: Mapping[str, np.ndarray],
    truth: Mapping[str, np.ndarray],
) -> None:
    checkpoint_by_label = dict(checkpoints)
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "image",
        "model",
        "checkpoint",
        "grass_percent",
        "clover_percent",
        "weeds_percent",
        "mae_percent_points",
    ]
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        for image_index, image_path in enumerate(image_paths):
            sample_truth = truth.get(image_path.name)
            if sample_truth is not None:
                writer.writerow(
                    {
                        "image": image_path.name,
                        "model": "Observed",
                        "checkpoint": "",
                        "grass_percent": sample_truth[0],
                        "clover_percent": sample_truth[1],
                        "weeds_percent": sample_truth[2],
                        "mae_percent_points": "",
                    }
                )
            for label, values in predictions.items():
                prediction = values[image_index]
                mae = (
                    float(np.mean(np.abs(prediction - sample_truth)))
                    if sample_truth is not None
                    else ""
                )
                writer.writerow(
                    {
                        "image": image_path.name,
                        "model": label,
                        "checkpoint": str(checkpoint_by_label[label]),
                        "grass_percent": prediction[0],
                        "clover_percent": prediction[1],
                        "weeds_percent": prediction[2],
                        "mae_percent_points": mae,
                    }
                )


def main() -> None:
    args = parse_args()
    if args.image_size < 1:
        raise ValueError("--image-size must be at least 1")
    if args.columns < 1:
        raise ValueError("--columns must be at least 1")
    checkpoints = (
        parse_checkpoint_specs(args.checkpoint)
        if args.checkpoint
        else discover_camera_checkpoints()
    )
    labels = load_camera_labels(args.data_root)
    if args.image:
        image_paths = [path.resolve() for path in args.image]
        missing = [path for path in image_paths if not path.is_file()]
        if missing:
            raise FileNotFoundError("Image not found: {}".format(missing[0]))
    else:
        image_paths, labels = select_diverse_camera_images(
            args.data_root, args.sample_count
        )

    device = get_device(args.device)
    print(
        "Comparing {} models on {} camera images using {}".format(
            len(checkpoints), len(image_paths), device
        )
    )
    predictions = predict_models(
        checkpoints, image_paths, device, image_size=args.image_size
    )
    truth = ground_truth_for_images(image_paths, labels)

    configure_style()
    if args.layout == "image-grid":
        figure = plot_image_grid_comparison(
            image_paths, predictions, truth, columns=args.columns
        )
    else:
        figure = plot_bar_comparison(image_paths, predictions, truth)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for extension in args.formats:
        output_path = args.output_dir / "{}.{}".format(args.stem, extension)
        figure.savefig(output_path, dpi=args.dpi, bbox_inches="tight", pad_inches=0.08)
        print("Wrote {}".format(output_path))
    plt.close(figure)

    csv_path = args.output_dir / "{}_predictions.csv".format(args.stem)
    write_results_csv(csv_path, image_paths, checkpoints, predictions, truth)
    print("Wrote {}".format(csv_path))


if __name__ == "__main__":
    main()
