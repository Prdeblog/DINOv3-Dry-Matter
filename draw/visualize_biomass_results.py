"""Create publication-ready figures for biomass training and evaluation results."""

import argparse
import json
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd


SOURCE_COLORS = {
    "camera": "#0072B2",
    "phone": "#D55E00",
}
COMPONENT_COLORS = {
    "grass": "#009E73",
    "clover": "#E69F00",
    "weeds": "#CC79A7",
}
DISPLAY_NAMES = {
    "grass": "Grass",
    "clover": "Total clover",
    "weeds": "Weeds",
    "mean": "Macro mean",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--outputs-root",
        type=Path,
        default=Path("outputs"),
        help="Root containing biomass_run and biomass_eval.",
    )
    parser.add_argument(
        "--predictions",
        type=Path,
        default=Path("outputs/biomass_eval/val_predictions.csv"),
        help="Prediction CSV containing paired pred_* and true_* columns.",
    )
    parser.add_argument(
        "--prediction-source",
        default="camera",
        help="Source label associated with --predictions.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs/figures"),
    )
    parser.add_argument(
        "--image-dir",
        type=Path,
        help="Image directory for the worst-case sample panel; defaults to data/<source>/images.",
    )
    parser.add_argument("--worst-samples", type=int, default=12)
    parser.add_argument("--dpi", type=int, default=600)
    parser.add_argument(
        "--formats",
        nargs="+",
        choices=("png", "pdf", "svg"),
        default=("png", "pdf"),
    )
    return parser.parse_args()


def configure_style() -> None:
    """Apply a compact, colorblind-safe journal figure style."""
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "DejaVu Sans"],
            "font.size": 8.5,
            "axes.labelsize": 9,
            "axes.titlesize": 9.5,
            "axes.titleweight": "bold",
            "axes.linewidth": 0.8,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "xtick.direction": "out",
            "ytick.direction": "out",
            "xtick.major.width": 0.8,
            "ytick.major.width": 0.8,
            "legend.fontsize": 8,
            "legend.frameon": False,
            "lines.linewidth": 1.5,
            "savefig.transparent": False,
            "savefig.facecolor": "white",
            "figure.facecolor": "white",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def add_panel_label(
    axis: plt.Axes, label: str, x_position: float = -0.15, y_position: float = 1.06
) -> None:
    axis.text(
        x_position,
        y_position,
        label,
        transform=axis.transAxes,
        fontsize=10,
        fontweight="bold",
        va="top",
    )


def save_figure(
    figure: plt.Figure,
    output_dir: Path,
    stem: str,
    formats: Sequence[str],
    dpi: int,
) -> List[Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for extension in formats:
        path = output_dir / "{}.{}".format(stem, extension)
        figure.savefig(path, dpi=dpi, bbox_inches="tight", pad_inches=0.04)
        paths.append(path)
    plt.close(figure)
    return paths


def load_histories(outputs_root: Path) -> Dict[str, pd.DataFrame]:
    histories = {}
    for path in sorted((outputs_root / "biomass_run").glob("*/biomass_history.csv")):
        frame = pd.read_csv(path)
        required = {
            "epoch",
            "train_loss",
            "val_loss",
            "train_mae_percent",
            "val_mae_percent",
        }
        missing = required - set(frame.columns)
        if missing:
            raise ValueError("{} is missing columns: {}".format(path, sorted(missing)))
        histories[path.parent.name] = frame.sort_values("epoch")
    if not histories:
        raise FileNotFoundError("No biomass_history.csv files found under {}".format(outputs_root))
    return histories


def load_metrics(outputs_root: Path) -> Dict[str, Dict[str, Dict[str, float]]]:
    metrics = {}
    pattern = (outputs_root / "biomass_run").glob("*/best_val_metrics.json")
    for path in sorted(pattern):
        with path.open("r", encoding="utf-8") as stream:
            metrics[path.parent.name] = json.load(stream)
    if not metrics:
        raise FileNotFoundError("No best_val_metrics.json files found under {}".format(outputs_root))
    return metrics


def plot_training_dynamics(histories: Dict[str, pd.DataFrame]) -> plt.Figure:
    sources = list(histories)
    figure, axes = plt.subplots(
        len(sources),
        2,
        figsize=(7.2, 2.45 * len(sources)),
        squeeze=False,
        sharex="col",
    )
    panel_index = 0
    for row, source in enumerate(sources):
        frame = histories[source]
        color = SOURCE_COLORS.get(source, "#4C72B0")
        best_index = frame["val_mae_percent"].idxmin()
        best_epoch = int(frame.loc[best_index, "epoch"])
        best_mae = float(frame.loc[best_index, "val_mae_percent"])

        loss_axis, mae_axis = axes[row]
        loss_axis.plot(frame["epoch"], frame["train_loss"], color=color, label="Training")
        loss_axis.plot(
            frame["epoch"],
            frame["val_loss"],
            color=color,
            linestyle="--",
            alpha=0.78,
            label="Validation",
        )
        loss_axis.axvline(best_epoch, color="#666666", linewidth=0.8, linestyle=":")
        loss_axis.set_yscale("log")
        loss_axis.set_ylabel("Masked MSE")
        loss_axis.set_title("{}: optimization loss".format(source.capitalize()))
        loss_axis.grid(axis="y", color="#D9D9D9", linewidth=0.55, alpha=0.7)

        mae_axis.plot(
            frame["epoch"], frame["train_mae_percent"], color=color, label="Training"
        )
        mae_axis.plot(
            frame["epoch"],
            frame["val_mae_percent"],
            color=color,
            linestyle="--",
            alpha=0.78,
            label="Validation",
        )
        mae_axis.scatter(
            [best_epoch],
            [best_mae],
            s=30,
            color="white",
            edgecolor=color,
            linewidth=1.2,
            zorder=4,
        )
        annotation_offset = (45, 70) if best_epoch <= 20 else (8, 12)
        mae_axis.annotate(
            "Best: {:.2f} pp\nEpoch {}".format(best_mae, best_epoch),
            xy=(best_epoch, best_mae),
            xytext=annotation_offset,
            textcoords="offset points",
            fontsize=7.5,
            color="#333333",
            arrowprops={"arrowstyle": "-", "color": "#777777", "lw": 0.7},
            bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.82, "pad": 1.5},
        )
        mae_axis.set_ylabel("Macro MAE (percentage points)")
        mae_axis.set_title("{}: prediction error".format(source.capitalize()))
        mae_axis.grid(axis="y", color="#D9D9D9", linewidth=0.55, alpha=0.7)

        for axis in (loss_axis, mae_axis):
            axis.set_xlim(frame["epoch"].min(), frame["epoch"].max())
            axis.xaxis.set_major_locator(MaxNLocator(nbins=6, integer=True))
        add_panel_label(loss_axis, chr(ord("a") + panel_index))
        panel_index += 1
        add_panel_label(mae_axis, chr(ord("a") + panel_index), x_position=-0.20)
        panel_index += 1
        if row == 0:
            loss_axis.legend(loc="upper right", ncol=2)
            mae_axis.legend(loc="upper right", ncol=2)

    axes[-1, 0].set_xlabel("Epoch")
    axes[-1, 1].set_xlabel("Epoch")
    figure.subplots_adjust(hspace=0.42, wspace=0.32)
    return figure


def plot_metric_summary(
    metrics: Dict[str, Dict[str, Dict[str, float]]]
) -> plt.Figure:
    preferred_targets = ("grass", "clover", "weeds", "mean")
    targets = [
        target
        for target in preferred_targets
        if all(target in source_metrics for source_metrics in metrics.values())
    ]
    if not targets:
        raise ValueError("Metric files have no common targets")

    specifications = (
        ("mae_percent", "MAE (percentage points)"),
        ("rmse_percent", "RMSE (percentage points)"),
        ("r2", r"$R^2$"),
    )
    sources = list(metrics)
    x = np.arange(len(targets), dtype=np.float64)
    width = 0.76 / max(len(sources), 1)
    figure, axes = plt.subplots(1, 3, figsize=(7.5, 2.65))

    for panel, (axis, (metric_name, ylabel)) in enumerate(zip(axes, specifications)):
        for source_index, source in enumerate(sources):
            offset = (source_index - (len(sources) - 1) / 2.0) * width
            values = [metrics[source][target].get(metric_name, np.nan) for target in targets]
            bars = axis.bar(
                x + offset,
                values,
                width=width * 0.9,
                color=SOURCE_COLORS.get(source, "#4C72B0"),
                edgecolor="white",
                linewidth=0.5,
                label=source.capitalize(),
            )
            axis.bar_label(
                bars,
                fmt="%.2f",
                padding=2,
                fontsize=6.5,
                rotation=0 if metric_name == "r2" else 90,
            )
        axis.set_xticks(x)
        axis.set_xticklabels([DISPLAY_NAMES.get(target, target) for target in targets], rotation=25, ha="right")
        axis.set_ylabel(ylabel)
        axis.grid(axis="y", color="#D9D9D9", linewidth=0.55, alpha=0.7)
        axis.set_axisbelow(True)
        if metric_name == "r2":
            axis.axhline(0.0, color="#555555", linewidth=0.8)
            finite_values = [
                metrics[source][target].get(metric_name, np.nan)
                for source in sources
                for target in targets
            ]
            finite_values = [value for value in finite_values if np.isfinite(value)]
            axis.set_ylim(
                bottom=min(-0.32, min(finite_values) - 0.08),
                top=max(1.0, max(finite_values) + 0.08),
            )
        else:
            axis.set_ylim(bottom=0)
        add_panel_label(axis, chr(ord("a") + panel), y_position=1.11)
    axes[0].legend(loc="upper left")
    figure.subplots_adjust(wspace=0.42, bottom=0.24)
    return figure


def paired_targets(frame: pd.DataFrame) -> List[str]:
    targets = []
    for column in frame.columns:
        if not column.startswith("true_") or not column.endswith("_percent"):
            continue
        target = column[len("true_") : -len("_percent")]
        if "pred_{}_percent".format(target) in frame.columns:
            targets.append(target)
    preferred = [target for target in ("grass", "clover", "weeds") if target in targets]
    return preferred + sorted(set(targets) - set(preferred))


def regression_statistics(truth: np.ndarray, prediction: np.ndarray) -> Tuple[float, float, float]:
    valid = np.isfinite(truth) & np.isfinite(prediction)
    truth, prediction = truth[valid], prediction[valid]
    residual = prediction - truth
    mae = float(np.mean(np.abs(residual)))
    rmse = float(np.sqrt(np.mean(np.square(residual))))
    denominator = float(np.sum(np.square(truth - truth.mean())))
    r2 = float("nan") if denominator <= np.finfo(float).eps else 1.0 - float(
        np.sum(np.square(residual))
    ) / denominator
    return mae, rmse, r2


def plot_prediction_diagnostics(frame: pd.DataFrame, source: str) -> plt.Figure:
    targets = paired_targets(frame)
    if not targets:
        raise ValueError("Prediction CSV has no paired true/pred target columns")
    figure, axes = plt.subplots(2, len(targets), figsize=(2.55 * len(targets), 5.0))
    if len(targets) == 1:
        axes = np.asarray(axes).reshape(2, 1)

    for column, target in enumerate(targets):
        truth = frame["true_{}_percent".format(target)].to_numpy(dtype=np.float64)
        prediction = frame["pred_{}_percent".format(target)].to_numpy(dtype=np.float64)
        valid = np.isfinite(truth) & np.isfinite(prediction)
        truth, prediction = truth[valid], prediction[valid]
        residual = prediction - truth
        mae, rmse, r2 = regression_statistics(truth, prediction)
        color = COMPONENT_COLORS.get(target, "#0072B2")

        scatter_axis = axes[0, column]
        lower = float(min(truth.min(), prediction.min()))
        upper = float(max(truth.max(), prediction.max()))
        padding = max((upper - lower) * 0.08, 0.5)
        limits = (lower - padding, upper + padding)
        scatter_axis.scatter(
            truth,
            prediction,
            s=18,
            color=color,
            alpha=0.68,
            edgecolor="white",
            linewidth=0.35,
        )
        scatter_axis.plot(limits, limits, color="#333333", linestyle="--", linewidth=1.0)
        scatter_axis.set_xlim(limits)
        scatter_axis.set_ylim(limits)
        scatter_axis.set_aspect("equal", adjustable="box")
        scatter_axis.set_xlabel("Observed (percentage points)")
        scatter_axis.set_ylabel("Predicted (percentage points)")
        scatter_axis.set_title(DISPLAY_NAMES.get(target, target.replace("_", " ").title()))
        scatter_axis.text(
            0.04,
            0.96,
            "$n$ = {}\nMAE = {:.2f}\nRMSE = {:.2f}\n$R^2$ = {:.3f}".format(
                len(truth), mae, rmse, r2
            ),
            transform=scatter_axis.transAxes,
            ha="left",
            va="top",
            fontsize=7.5,
        )

        residual_axis = axes[1, column]
        residual_axis.scatter(
            truth,
            residual,
            s=18,
            color=color,
            alpha=0.68,
            edgecolor="white",
            linewidth=0.35,
        )
        residual_axis.axhline(0.0, color="#333333", linestyle="--", linewidth=1.0)
        residual_axis.axhline(
            residual.mean(), color=color, linestyle=":", linewidth=1.0, label="Mean bias"
        )
        residual_limit = max(float(np.max(np.abs(residual))) * 1.08, 0.5)
        residual_axis.set_ylim(-residual_limit, residual_limit)
        residual_axis.set_xlabel("Observed (percentage points)")
        residual_axis.set_ylabel("Residual: predicted − observed")
        residual_axis.grid(axis="y", color="#D9D9D9", linewidth=0.55, alpha=0.7)
        if column == 0:
            residual_axis.legend(loc="lower right")

        add_panel_label(scatter_axis, chr(ord("a") + column))
        add_panel_label(residual_axis, chr(ord("a") + len(targets) + column))

    figure.suptitle(
        "{} validation diagnostics".format(source.capitalize()),
        fontsize=11,
        fontweight="bold",
        y=1.01,
    )
    figure.subplots_adjust(hspace=0.38, wspace=0.38)
    return figure


def plot_composition_comparison(frame: pd.DataFrame, source: str) -> plt.Figure:
    targets = [target for target in ("grass", "clover", "weeds") if target in paired_targets(frame)]
    if len(targets) < 2:
        raise ValueError("At least two labeled composition targets are required")
    true_values = frame[["true_{}_percent".format(target) for target in targets]].to_numpy(
        dtype=np.float64
    )
    predicted_values = frame[
        ["pred_{}_percent".format(target) for target in targets]
    ].to_numpy(dtype=np.float64)
    valid = np.isfinite(true_values).all(axis=1) & np.isfinite(predicted_values).all(axis=1)
    true_values, predicted_values = true_values[valid], predicted_values[valid]
    order = np.argsort(-true_values[:, targets.index("grass")]) if "grass" in targets else np.arange(len(true_values))
    true_values, predicted_values = true_values[order], predicted_values[order]

    figure, axes = plt.subplots(2, 1, figsize=(7.2, 3.7), sharex=True, sharey=True)
    x = np.arange(len(true_values))
    for axis, values, title in zip(
        axes,
        (true_values, predicted_values),
        ("Observed composition", "Predicted composition"),
    ):
        baseline = np.zeros(len(values), dtype=np.float64)
        for target_index, target in enumerate(targets):
            axis.bar(
                x,
                values[:, target_index],
                bottom=baseline,
                width=1.0,
                color=COMPONENT_COLORS.get(target, "#777777"),
                linewidth=0,
                label=DISPLAY_NAMES.get(target, target),
            )
            baseline += values[:, target_index]
        axis.set_ylim(0, 100)
        axis.set_ylabel("Composition (%)")
        axis.set_title(title, loc="left")
        axis.grid(axis="y", color="white", linewidth=0.45, alpha=0.7)
    axes[0].legend(loc="upper center", bbox_to_anchor=(0.5, 1.23), ncol=len(targets))
    axes[-1].set_xlabel("Validation samples ordered by observed grass fraction")
    axes[-1].set_xlim(-0.5, len(x) - 0.5)
    axes[-1].xaxis.set_major_locator(MaxNLocator(nbins=8, integer=True))
    add_panel_label(axes[0], "a")
    add_panel_label(axes[1], "b")
    figure.suptitle(
        "{} composition profiles".format(source.capitalize()),
        fontsize=11,
        fontweight="bold",
        y=1.04,
    )
    figure.subplots_adjust(hspace=0.36)
    return figure


def prediction_arrays(
    frame: pd.DataFrame, targets: Sequence[str]
) -> Tuple[np.ndarray, np.ndarray]:
    true_columns = ["true_{}_percent".format(target) for target in targets]
    pred_columns = ["pred_{}_percent".format(target) for target in targets]
    truth = frame[true_columns].to_numpy(dtype=np.float64)
    prediction = frame[pred_columns].to_numpy(dtype=np.float64)
    valid = np.isfinite(truth).all(axis=1) & np.isfinite(prediction).all(axis=1)
    return truth[valid], prediction[valid]


def plot_error_distributions(frame: pd.DataFrame, source: str) -> plt.Figure:
    targets = paired_targets(frame)
    truth, prediction = prediction_arrays(frame, targets)
    residuals = prediction - truth
    absolute_errors = np.abs(residuals)
    colors = [COMPONENT_COLORS.get(target, "#777777") for target in targets]
    labels = [DISPLAY_NAMES.get(target, target.title()) for target in targets]

    figure, axes = plt.subplots(1, 2, figsize=(7.2, 2.8))
    violin_axis, ecdf_axis = axes
    violins = violin_axis.violinplot(
        [residuals[:, index] for index in range(len(targets))],
        positions=np.arange(1, len(targets) + 1),
        showmeans=False,
        showmedians=True,
        showextrema=False,
        widths=0.78,
    )
    for body, color in zip(violins["bodies"], colors):
        body.set_facecolor(color)
        body.set_edgecolor("white")
        body.set_alpha(0.72)
    violins["cmedians"].set_color("#222222")
    violins["cmedians"].set_linewidth(1.1)
    for index, (values, color) in enumerate(zip(residuals.T, colors), start=1):
        jitter = np.linspace(-0.08, 0.08, len(values))
        violin_axis.scatter(
            np.full(len(values), index) + jitter,
            values,
            s=8,
            color=color,
            alpha=0.22,
            linewidth=0,
        )
        violin_axis.scatter(index, values.mean(), marker="D", s=22, color="#222222", zorder=4)
    violin_axis.axhline(0, color="#444444", linestyle="--", linewidth=0.9)
    violin_axis.set_xticks(np.arange(1, len(targets) + 1))
    violin_axis.set_xticklabels(labels)
    violin_axis.set_ylabel("Signed error (percentage points)")
    violin_axis.set_title("Residual distributions")
    violin_axis.grid(axis="y", color="#D9D9D9", linewidth=0.55, alpha=0.7)

    for index, (target, color) in enumerate(zip(targets, colors)):
        values = np.sort(absolute_errors[:, index])
        probability = np.arange(1, len(values) + 1, dtype=np.float64) / len(values)
        ecdf_axis.step(
            values,
            probability,
            where="post",
            color=color,
            label=DISPLAY_NAMES.get(target, target.title()),
        )
        percentile_90 = float(np.percentile(values, 90))
        ecdf_axis.scatter([percentile_90], [0.9], color=color, s=18, zorder=4)
    ecdf_axis.axhline(0.9, color="#777777", linestyle=":", linewidth=0.8)
    ecdf_axis.set_xlim(left=0)
    ecdf_axis.set_ylim(0, 1.02)
    ecdf_axis.set_xlabel("Absolute error (percentage points)")
    ecdf_axis.set_ylabel("Cumulative probability")
    ecdf_axis.set_title("Absolute-error ECDF")
    ecdf_axis.grid(color="#D9D9D9", linewidth=0.55, alpha=0.7)
    ecdf_axis.legend(loc="lower right")
    add_panel_label(violin_axis, "a")
    add_panel_label(ecdf_axis, "b")
    figure.suptitle(
        "{} error distributions".format(source.capitalize()),
        fontsize=11,
        fontweight="bold",
        y=1.02,
    )
    figure.subplots_adjust(wspace=0.34)
    return figure


def calibration_bins(
    truth: np.ndarray, prediction: np.ndarray, bin_count: int = 6
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    ranks = pd.Series(truth).rank(method="first")
    groups = pd.qcut(ranks, q=min(bin_count, len(truth)), labels=False, duplicates="drop")
    observed_means, predicted_means, predicted_errors, counts = [], [], [], []
    for group in sorted(pd.unique(groups)):
        selected = np.asarray(groups == group)
        observed_means.append(float(np.mean(truth[selected])))
        predicted_means.append(float(np.mean(prediction[selected])))
        counts.append(int(np.sum(selected)))
        if np.sum(selected) > 1:
            predicted_errors.append(float(np.std(prediction[selected], ddof=1) / np.sqrt(np.sum(selected))))
        else:
            predicted_errors.append(0.0)
    return (
        np.asarray(observed_means),
        np.asarray(predicted_means),
        np.asarray(predicted_errors),
        np.asarray(counts),
    )


def plot_calibration(frame: pd.DataFrame, source: str) -> plt.Figure:
    targets = paired_targets(frame)
    figure, axes = plt.subplots(1, len(targets), figsize=(2.55 * len(targets), 2.65))
    axes = np.atleast_1d(axes)
    for panel, (axis, target) in enumerate(zip(axes, targets)):
        truth = frame["true_{}_percent".format(target)].to_numpy(dtype=np.float64)
        prediction = frame["pred_{}_percent".format(target)].to_numpy(dtype=np.float64)
        valid = np.isfinite(truth) & np.isfinite(prediction)
        truth, prediction = truth[valid], prediction[valid]
        observed, predicted, standard_error, counts = calibration_bins(truth, prediction)
        color = COMPONENT_COLORS.get(target, "#0072B2")
        lower = float(min(observed.min(), predicted.min()))
        upper = float(max(observed.max(), predicted.max()))
        padding = max((upper - lower) * 0.1, 0.5)
        limits = (lower - padding, upper + padding)
        axis.plot(limits, limits, color="#333333", linestyle="--", linewidth=1.0)
        axis.errorbar(
            observed,
            predicted,
            yerr=standard_error,
            color=color,
            marker="o",
            markersize=4.5,
            markeredgecolor="white",
            markeredgewidth=0.5,
            capsize=2.5,
            linewidth=1.2,
        )
        axis.text(
            0.04,
            0.96,
            "6 quantile bins\nn = {}–{}/bin".format(counts.min(), counts.max()),
            transform=axis.transAxes,
            ha="left",
            va="top",
            fontsize=6.8,
            color="#555555",
            bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.78, "pad": 1.2},
        )
        axis.set_xlim(limits)
        axis.set_ylim(limits)
        axis.set_aspect("equal", adjustable="box")
        axis.set_xlabel("Mean observed")
        axis.set_ylabel("Mean predicted")
        axis.set_title(DISPLAY_NAMES.get(target, target.title()))
        axis.grid(color="#D9D9D9", linewidth=0.55, alpha=0.7)
        add_panel_label(axis, chr(ord("a") + panel))
    figure.suptitle(
        "{} quantile-binned calibration".format(source.capitalize()),
        fontsize=11,
        fontweight="bold",
        y=1.03,
    )
    figure.subplots_adjust(wspace=0.4)
    return figure


def plot_bland_altman(frame: pd.DataFrame, source: str) -> plt.Figure:
    targets = paired_targets(frame)
    figure, axes = plt.subplots(1, len(targets), figsize=(2.55 * len(targets), 2.65))
    axes = np.atleast_1d(axes)
    for panel, (axis, target) in enumerate(zip(axes, targets)):
        truth = frame["true_{}_percent".format(target)].to_numpy(dtype=np.float64)
        prediction = frame["pred_{}_percent".format(target)].to_numpy(dtype=np.float64)
        valid = np.isfinite(truth) & np.isfinite(prediction)
        truth, prediction = truth[valid], prediction[valid]
        average = (truth + prediction) / 2.0
        difference = prediction - truth
        bias = float(np.mean(difference))
        deviation = float(np.std(difference, ddof=1))
        lower, upper = bias - 1.96 * deviation, bias + 1.96 * deviation
        color = COMPONENT_COLORS.get(target, "#0072B2")
        axis.scatter(
            average,
            difference,
            s=17,
            color=color,
            alpha=0.62,
            edgecolor="white",
            linewidth=0.3,
        )
        axis.axhline(bias, color="#222222", linewidth=1.0, label="Bias")
        axis.axhline(lower, color="#777777", linestyle="--", linewidth=0.9)
        axis.axhline(upper, color="#777777", linestyle="--", linewidth=0.9, label="95% limits")
        axis.text(
            0.98,
            0.96,
            "Bias = {:.2f}\nLoA = [{:.2f}, {:.2f}]".format(bias, lower, upper),
            transform=axis.transAxes,
            ha="right",
            va="top",
            fontsize=7.2,
            bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.78, "pad": 1.2},
        )
        axis.set_xlabel("Mean of observed and predicted")
        axis.set_ylabel("Predicted − observed")
        axis.set_title(DISPLAY_NAMES.get(target, target.title()))
        axis.grid(axis="y", color="#D9D9D9", linewidth=0.55, alpha=0.7)
        add_panel_label(axis, chr(ord("a") + panel))
    axes[0].legend(loc="lower left")
    figure.suptitle(
        "{} Bland–Altman agreement".format(source.capitalize()),
        fontsize=11,
        fontweight="bold",
        y=1.03,
    )
    figure.subplots_adjust(wspace=0.42)
    return figure


def plot_residual_correlation(frame: pd.DataFrame, source: str) -> plt.Figure:
    targets = paired_targets(frame)
    truth, prediction = prediction_arrays(frame, targets)
    residuals = prediction - truth
    signed_correlation = np.corrcoef(residuals, rowvar=False)
    absolute_correlation = np.corrcoef(np.abs(residuals), rowvar=False)
    labels = [DISPLAY_NAMES.get(target, target.title()) for target in targets]
    figure, axes = plt.subplots(1, 2, figsize=(6.4, 2.8))
    for panel, (axis, values, title) in enumerate(
        zip(
            axes,
            (signed_correlation, absolute_correlation),
            ("Signed residual correlation", "Absolute-error correlation"),
        )
    ):
        image = axis.imshow(values, cmap="RdBu_r", vmin=-1, vmax=1)
        axis.set_xticks(np.arange(len(labels)))
        axis.set_yticks(np.arange(len(labels)))
        axis.set_xticklabels(labels, rotation=28, ha="right")
        axis.set_yticklabels(labels)
        axis.set_title(title)
        for row in range(len(labels)):
            for column in range(len(labels)):
                text_color = "white" if abs(values[row, column]) > 0.62 else "#222222"
                axis.text(
                    column,
                    row,
                    "{:.2f}".format(values[row, column]),
                    ha="center",
                    va="center",
                    color=text_color,
                    fontsize=8,
                )
        add_panel_label(axis, chr(ord("a") + panel))
    figure.subplots_adjust(wspace=0.45, right=0.86, bottom=0.22)
    colorbar_axis = figure.add_axes([0.90, 0.23, 0.022, 0.58])
    colorbar = figure.colorbar(image, cax=colorbar_axis)
    colorbar.set_label("Pearson correlation")
    figure.suptitle(
        "{} cross-target error dependence".format(source.capitalize()),
        fontsize=11,
        fontweight="bold",
        y=1.02,
    )
    return figure


def simplex_coordinates(composition: np.ndarray) -> np.ndarray:
    total = composition.sum(axis=1, keepdims=True)
    normalized = composition / np.clip(total, np.finfo(float).eps, None)
    grass, clover, weeds = normalized.T
    x_value = clover + 0.5 * weeds
    y_value = np.sqrt(3.0) * 0.5 * weeds
    return np.column_stack((x_value, y_value))


def plot_composition_simplex(frame: pd.DataFrame, source: str) -> plt.Figure:
    targets = ["grass", "clover", "weeds"]
    if not all(target in paired_targets(frame) for target in targets):
        raise ValueError("Grass, clover and weeds are required for the simplex plot")
    truth, prediction = prediction_arrays(frame, targets)
    true_xy, predicted_xy = simplex_coordinates(truth), simplex_coordinates(prediction)
    figure, axis = plt.subplots(figsize=(4.6, 4.0))
    triangle = np.asarray([[0.0, 0.0], [1.0, 0.0], [0.5, np.sqrt(3.0) / 2.0], [0.0, 0.0]])
    axis.plot(triangle[:, 0], triangle[:, 1], color="#222222", linewidth=1.1)
    for true_point, predicted_point in zip(true_xy, predicted_xy):
        axis.plot(
            [true_point[0], predicted_point[0]],
            [true_point[1], predicted_point[1]],
            color="#999999",
            linewidth=0.45,
            alpha=0.32,
        )
    axis.scatter(
        true_xy[:, 0],
        true_xy[:, 1],
        s=20,
        color="#0072B2",
        alpha=0.72,
        edgecolor="white",
        linewidth=0.35,
        label="Observed",
        zorder=3,
    )
    axis.scatter(
        predicted_xy[:, 0],
        predicted_xy[:, 1],
        s=24,
        marker="x",
        color="#D55E00",
        alpha=0.78,
        linewidth=0.9,
        label="Predicted",
        zorder=4,
    )
    axis.text(-0.035, -0.035, "100% grass", ha="right", va="top")
    axis.text(1.035, -0.035, "100% clover", ha="left", va="top")
    axis.text(0.5, np.sqrt(3.0) / 2.0 + 0.035, "100% weeds", ha="center", va="bottom")
    axis.set_xlim(-0.12, 1.12)
    axis.set_ylim(-0.09, 0.98)
    axis.set_aspect("equal")
    axis.axis("off")
    axis.legend(loc="upper right")
    axis.set_title("{} validation composition simplex".format(source.capitalize()), pad=14)
    return figure


def plot_worst_cases(
    frame: pd.DataFrame,
    source: str,
    image_dir: Path,
    sample_count: int,
) -> plt.Figure:
    targets = paired_targets(frame)
    true_columns = ["true_{}_percent".format(target) for target in targets]
    pred_columns = ["pred_{}_percent".format(target) for target in targets]
    errors = np.abs(
        frame[pred_columns].to_numpy(dtype=np.float64)
        - frame[true_columns].to_numpy(dtype=np.float64)
    )
    scores = np.nanmean(errors, axis=1)
    count = min(max(sample_count, 1), len(frame))
    # Show the most accurate validation examples by sorting the per-image
    # composition error from smallest to largest.
    selected = np.argsort(scores)[:count]
    columns = 4
    rows = int(np.ceil(count / columns))
    figure, axes = plt.subplots(rows, columns, figsize=(8.4, 2.25 * rows))
    axes = np.atleast_1d(axes).reshape(rows, columns)
    abbreviations = {"grass": "G", "clover": "C", "weeds": "W"}
    for rank, (axis, row_index) in enumerate(zip(axes.ravel(), selected), start=1):
        record = frame.iloc[int(row_index)]
        image_path = image_dir / str(record["image"])
        if image_path.is_file():
            image_data = plt.imread(image_path)
            axis.imshow(image_data)
        else:
            axis.text(0.5, 0.5, "Image not found", ha="center", va="center")
        axis.set_xticks([])
        axis.set_yticks([])
        axis.set_title(
            "#{:02d}  {}\nMean |error| = {:.2f} pp".format(
                rank, Path(str(record["image"])).stem, scores[int(row_index)]
            ),
            fontsize=7.5,
            loc="left",
        )
        lines = []
        for target in targets:
            lines.append(
                "{} {:.1f}→{:.1f}".format(
                    abbreviations.get(target, target[:1].upper()),
                    record["true_{}_percent".format(target)],
                    record["pred_{}_percent".format(target)],
                )
            )
        axis.text(
            0.02,
            0.02,
            "\n".join(lines),
            transform=axis.transAxes,
            ha="left",
            va="bottom",
            fontsize=6.5,
            color="white",
            bbox={"facecolor": "black", "edgecolor": "none", "alpha": 0.62, "pad": 2.0},
        )
    for axis in axes.ravel()[count:]:
        axis.axis("off")
    figure.suptitle(
        "{} validation samples with the smallest composition errors".format(source.capitalize()),
        fontsize=11,
        fontweight="bold",
        y=1.0,
    )
    figure.subplots_adjust(hspace=0.32, wspace=0.08)
    return figure


def collect_paths(groups: Iterable[List[Path]]) -> List[Path]:
    return [path for group in groups for path in group]


def main() -> None:
    args = parse_args()
    configure_style()
    histories = load_histories(args.outputs_root)
    metrics = load_metrics(args.outputs_root)
    predictions = pd.read_csv(args.predictions)
    image_dir = args.image_dir or Path("data") / args.prediction_source / "images"

    figure_groups = [
            save_figure(
                plot_training_dynamics(histories),
                args.output_dir,
                "training_dynamics",
                args.formats,
                args.dpi,
            ),
            save_figure(
                plot_metric_summary(metrics),
                args.output_dir,
                "validation_metric_summary",
                args.formats,
                args.dpi,
            ),
            save_figure(
                plot_prediction_diagnostics(predictions, args.prediction_source),
                args.output_dir,
                "{}_validation_diagnostics".format(args.prediction_source),
                args.formats,
                args.dpi,
            ),
            save_figure(
                plot_composition_comparison(predictions, args.prediction_source),
                args.output_dir,
                "{}_composition_profiles".format(args.prediction_source),
                args.formats,
                args.dpi,
            ),
            save_figure(
                plot_error_distributions(predictions, args.prediction_source),
                args.output_dir,
                "{}_error_distributions".format(args.prediction_source),
                args.formats,
                args.dpi,
            ),
            save_figure(
                plot_calibration(predictions, args.prediction_source),
                args.output_dir,
                "{}_calibration".format(args.prediction_source),
                args.formats,
                args.dpi,
            ),
            save_figure(
                plot_bland_altman(predictions, args.prediction_source),
                args.output_dir,
                "{}_bland_altman".format(args.prediction_source),
                args.formats,
                args.dpi,
            ),
            save_figure(
                plot_residual_correlation(predictions, args.prediction_source),
                args.output_dir,
                "{}_residual_correlation".format(args.prediction_source),
                args.formats,
                args.dpi,
            ),
            save_figure(
                plot_composition_simplex(predictions, args.prediction_source),
                args.output_dir,
                "{}_composition_simplex".format(args.prediction_source),
                args.formats,
                args.dpi,
            ),
        ]
    if image_dir.is_dir():
        figure_groups.append(
            save_figure(
                plot_worst_cases(
                    predictions,
                    args.prediction_source,
                    image_dir,
                    args.worst_samples,
                ),
                args.output_dir,
                "{}_worst_cases".format(args.prediction_source),
                args.formats,
                args.dpi,
            )
        )
    else:
        print("Skipped worst-case panel; image directory not found: {}".format(image_dir))

    generated = collect_paths(figure_groups)
    for path in generated:
        print("Wrote {}".format(path))


if __name__ == "__main__":
    main()
