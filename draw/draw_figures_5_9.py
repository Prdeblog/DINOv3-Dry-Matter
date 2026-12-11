"""Recreate manuscript figures 5–9 from seed-5 camera validation predictions."""
import argparse
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from audit_panel_alignment import require_matplotlib_panel_alignment
from visualize_biomass_results import (configure_style, plot_worst_cases,
    plot_prediction_diagnostics, plot_calibration, plot_error_distributions,
    plot_residual_correlation)

ROOT = Path(__file__).resolve().parents[1]
DRAW = Path(__file__).resolve().parent
TARGETS = {'grass': 'Grass Dried', 'clover': 'Clover Dried', 'weeds': 'Weeds Dried'}


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def validate(frame, manifest, metrics, predictions_path, image_dir):
    if frame['image'].duplicated().any() or manifest['Image Name'].duplicated().any():
        raise ValueError('Image identifiers must be unique')
    if set(frame['image']) != set(manifest['Image Name']):
        raise ValueError('Predictions and validation manifest do not contain the same images')
    if len(frame) != 107 or metrics['n_validation'] != len(frame):
        raise ValueError('Expected the complete 107-image validation set')
    if digest(predictions_path) != metrics['prediction_sha256']:
        raise ValueError('Predictions differ from the recorded evaluation')
    truth = manifest.set_index('Image Name').loc[frame['image']]
    for target, column in TARGETS.items():
        actual = frame[f'true_{target}_percent'].to_numpy(dtype=float)
        expected = truth[column].to_numpy(dtype=float)
        predicted = frame[f'pred_{target}_percent'].to_numpy(dtype=float)
        if not np.isfinite(actual).all() or not np.isfinite(predicted).all():
            raise ValueError(f'Missing or non-finite {target} data')
        if not np.allclose(actual, expected, atol=1e-4, rtol=0):
            raise ValueError(f'Labels differ from the validation manifest: {target}')
        if not all((image_dir / name).is_file() for name in frame['image']):
            raise FileNotFoundError('At least one validation image is missing')


def export(figure, output, stem, *, colorbar=False):
    # The original scatter and calibration plots use square axes. Keep the
    # matching residual panels square as well to align the shared grid.
    if stem == 'figure_5_composition_examples':
        for axis in figure.axes:
            axis.set_aspect('equal', adjustable='datalim')
            axis.set_box_aspect(0.8)
            for spine in axis.spines.values():
                spine.set_visible(False)
        figure.canvas.draw()
        for axis in figure.axes:
            image = axis.images[0]
            left, right, bottom, top = image.get_extent()
            pixels = axis.transData.transform([(left, bottom), (right, top)])
            corners = axis.transAxes.inverted().transform(pixels)
            x = max(0.0, min(corners[:, 0])) + 0.015
            y = max(0.0, min(corners[:, 1])) + 0.015
            axis.texts[0].set_position((x, y))
    if stem == 'figure_6_prediction_diagnostics':
        for axis in figure.axes:
            axis.set_box_aspect(1)
    if stem == 'figure_7_calibration':
        for axis in figure.axes:
            for text in axis.texts:
                if text.get_text().startswith('6 quantile bins'):
                    text.set_visible(False)
                elif text.get_text() in ('a', 'b', 'c'):
                    text.set_position((-0.25, 1.14))
        figure.subplots_adjust(bottom=0.25, wspace=0.48)
        figure.text(0.5, 0.01, 'Six quantile bins; n = 17–18 per bin; error bars: SEM',
                    ha='center', va='bottom', fontsize=7)
    if stem == 'figure_8_error_distributions':
        axis = figure.axes[1]
        handles, labels = axis.get_legend_handles_labels()
        axis.get_legend().remove()
        figure.subplots_adjust(bottom=0.25, wspace=0.34)
        figure.legend(handles, labels, loc='lower center', bbox_to_anchor=(0.5, -0.04),
                      ncol=3, frameon=False, fontsize=8)
    figure.canvas.draw()
    kwargs = {'exclude_axes': [figure.axes[-1]]} if colorbar else {}
    require_matplotlib_panel_alignment(figure, json_out=output / f'{stem}.alignment.json',
                                       overlay_svg=output / f'{stem}.alignment.svg',
                                       tolerance_pt=1.5, gutter_tolerance_pt=1.5,
                                       strict=True, **kwargs)
    figure.savefig(output / f'{stem}.pdf', dpi=600, bbox_inches='tight', pad_inches=0.04)
    figure.savefig(output / f'{stem}.svg', dpi=600, bbox_inches='tight', pad_inches=0.04)
    figure.savefig(output / f'{stem}.png', dpi=600, bbox_inches='tight', pad_inches=0.04)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--predictions', type=Path, default=DRAW / 'data/camera_seed5_last_predictions.csv')
    parser.add_argument('--metrics', type=Path, default=DRAW / 'data/camera_seed5_last_metrics.json')
    parser.add_argument('--output-dir', type=Path, default=DRAW / 'figures')
    args = parser.parse_args()
    image_dir = ROOT / 'data/camera/images'
    manifest_path = ROOT / 'data/camera/val.csv'
    frame = pd.read_csv(args.predictions)
    manifest = pd.read_csv(manifest_path)
    metadata = json.loads(args.metrics.read_text(encoding='utf-8'))
    validate(frame, manifest, metadata, args.predictions, image_dir)
    # Camera labels supervise three components; the white/red subtypes have
    # no ground truth and must not be treated as measured targets.
    frame = frame.drop(columns=[f'{prefix}_{target}_percent'
        for target in ('white_clover', 'red_clover') for prefix in ('true', 'pred')
        if f'{prefix}_{target}_percent' in frame.columns])
    configure_style()
    plt.rcParams.update({'font.family': 'sans-serif', 'font.sans-serif': ['Arial', 'DejaVu Sans'],
                         'font.size': 8.5, 'svg.fonttype': 'none', 'pdf.fonttype': 42})
    args.output_dir.mkdir(parents=True, exist_ok=True)
    plots = [
        ('figure_5_composition_examples', lambda: plot_worst_cases(frame, 'camera', image_dir, 12), False),
        ('figure_6_prediction_diagnostics', lambda: plot_prediction_diagnostics(frame, 'camera'), False),
        ('figure_7_calibration', lambda: plot_calibration(frame, 'camera'), False),
        ('figure_8_error_distributions', lambda: plot_error_distributions(frame, 'camera'), False),
        ('figure_9_residual_correlation', lambda: plot_residual_correlation(frame, 'camera'), True),
    ]
    for stem, build, has_colorbar in plots:
        print(f'Drawing {stem}', flush=True)
        export(build(), args.output_dir, stem, colorbar=has_colorbar)
    meta = {'model': 'Proposed', 'seed': 5, 'checkpoint': 'last_biomass.pt',
            'epoch': metadata['epoch'], 'feature_layers': metadata['feature_layers'],
            'n_validation': len(frame), 'checkpoint_sha256': metadata['checkpoint_sha256'],
            'validation_manifest_sha256': digest(manifest_path),
            'prediction_sha256': digest(args.predictions),
            'figure_5_selection': '12 smallest per-image mean absolute errors, ascending',
            'figure_7_error_bars': 'standard error of mean predictions within 6 observed-value quantile groups',
            'figure_8_markers': 'mean signed residual and 90th percentile absolute error',
            'figure_9': 'Pearson correlation across all complete validation samples'}
    (args.output_dir / 'figure_provenance.json').write_text(
        json.dumps(meta, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print('Finished figures 5–9', flush=True)


if __name__ == '__main__':
    main()
