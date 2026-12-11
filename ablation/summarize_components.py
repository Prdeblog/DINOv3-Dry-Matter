"""Summarize camera component ablations; identify swapped attention folders."""
import argparse
import csv
import json
from pathlib import Path
import statistics

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]

SEEDS = (5, 10, 15)
KEYS = ('mae_percent', 'rmse_percent', 'r2')


def validate_predictions(folder, saved):
    manifest_path = ROOT / 'data/camera/val.csv'
    with manifest_path.open(encoding='utf-8-sig', newline='') as stream:
        truth = {r['Image Name']: r for r in csv.DictReader(stream)}
    with (folder / 'val_predictions.csv').open(encoding='utf-8-sig', newline='') as stream:
        rows = list(csv.DictReader(stream))
    if len(rows) != len(truth) or set(r['image'] for r in rows) != set(truth):
        raise ValueError(f'Validation images differ from the manifest: {folder}')
    values = []
    for target, label in (('grass', 'Grass Dried'), ('clover', 'Clover Dried'), ('weeds', 'Weeds Dried')):
        y = np.asarray([float(row[f'true_{target}_percent']) for row in rows])
        observed = np.asarray([float(truth[row['image']][label]) for row in rows])
        pred = np.asarray([float(row[f'pred_{target}_percent']) for row in rows])
        if not np.isfinite(pred).all() or not np.allclose(y, observed, atol=1e-4, rtol=0):
            raise ValueError(f'Invalid predictions or labels: {folder}')
        e = pred - y
        values.append((np.abs(e).mean(), np.sqrt((e * e).mean()), 1 - (e * e).sum() / ((y - y.mean()) ** 2).sum()))
    macro = np.mean(values, axis=0)
    if not np.allclose(macro, [saved[k] for k in KEYS], atol=1e-5, rtol=0):
        raise ValueError(f'Per-image metrics do not match the recorded result: {folder}')


def attention(folder_name, seed, expected_variant):
    folder = ROOT / 'outputs/cbamvsdpa' / folder_name / f'seed_{seed}'
    result = json.loads((folder / 'result.json').read_text(encoding='utf-8'))
    checkpoint = torch.load(folder / 'best_task.pt', map_location='cpu', mmap=True, weights_only=False)
    if checkpoint['variant'] != expected_variant or checkpoint['seed'] != seed:
        raise ValueError(f'Unexpected actual checkpoint variant: {folder}')
    if (checkpoint['epoch'] != result['best_epoch'] or
            abs(checkpoint['selection_train_mae'] - result['selection_train_mae']) > 1e-8):
        raise ValueError(f'Checkpoint selection metadata mismatch: {folder}')
    metric = result['validation']['mean']
    validate_predictions(folder, metric)
    return metric, checkpoint['epoch']


def mscale(seed):
    base = ROOT / 'outputs/ablation/mscale' / f'seed_{seed}' / 'camera'
    folder = base / 'validation_best'
    result = json.loads((folder / 'val_metrics.json').read_text(encoding='utf-8'))
    checkpoint = torch.load(base / 'best_biomass.pt', map_location='cpu', mmap=True, weights_only=False)
    cfg = checkpoint['config']
    if (checkpoint['epoch'] + 1 != result['epoch'] or cfg['experiment']['seed'] != seed or
            not cfg['model']['use_mscale'] or cfg['model']['use_dpa']):
        raise ValueError(f'Unexpected Mscale checkpoint: {base}')
    history = list(csv.DictReader((base / 'biomass_history.csv').open(encoding='utf-8-sig', newline='')))
    best = min(history, key=lambda row: float(row['train_eval_mae_percent']))
    if int(best['epoch']) != result['epoch']:
        raise ValueError(f'Best epoch does not match training history: {base}')
    metric = result['metrics']['mean']
    validate_predictions(folder, metric)
    return metric, result['epoch']


def full_model(seed):
    base = ROOT / 'outputs/biomass_run' / f'seed_{seed}' / 'camera'
    checkpoint = torch.load(base / 'best_biomass.pt', map_location='cpu', mmap=True, weights_only=False)
    cfg = checkpoint['config']
    if (checkpoint.get('selection_metric') != 'train_eval_mae_percent' or
            cfg['experiment']['seed'] != seed or cfg['data']['source'] != 'camera'):
        raise ValueError(f'Unexpected full-model checkpoint: {base}')
    epoch = checkpoint['epoch'] + 1
    history = list(csv.DictReader((base / 'biomass_history.csv').open(encoding='utf-8-sig', newline='')))
    if int(min(history, key=lambda row: float(row['train_eval_mae_percent']))['epoch']) != epoch:
        raise ValueError(f'Unexpected best epoch: {base}')
    metric_path = base / 'best_test_metrics.json'
    if not metric_path.exists():
        metric_path = base / 'best_val_metrics.json'
    metric = json.loads(metric_path.read_text(encoding='utf-8-sig'))['mean']
    if 'val_mae_percent' in history[epoch - 1] and abs(float(history[epoch - 1]['val_mae_percent']) - metric['mae_percent']) > 1e-5:
        raise ValueError(f'Validation metric does not match selected epoch: {base}')
    return metric, epoch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dpa-policy', required=True, choices=('actual', 'directory'))
    args = parser.parse_args()
    raw = {}
    raw['baseline'] = [attention('baseline', seed, 'baseline') for seed in SEEDS]
    raw['mscale'] = [mscale(seed) for seed in SEEDS]
    raw['dpa'] = [attention('cbam', seed, 'dpa') for seed in SEEDS] if args.dpa_policy == 'actual' else [
        attention('dpa', seed, 'cbam') for seed in SEEDS]
    raw['full'] = []
    for seed in SEEDS:
        raw['full'].append(full_model(seed))
    rows = []
    for name in ('baseline', 'mscale', 'dpa', 'full'):
        row = {'variant': name, 'seeds': list(SEEDS), 'epochs': [x[1] for x in raw[name]], 'metrics': {}}
        for key in KEYS:
            vals = [x[0][key] for x in raw[name]]
            row['metrics'][key] = {'values': vals, 'mean': statistics.mean(vals), 'sample_sd': statistics.stdev(vals)}
        rows.append(row)
    labels = {'baseline': ('DINOv3 baseline', '–', '–'), 'mscale': ('+ Mscale †', '✓', '–'),
              'dpa': ('+ DPA ‡', '–', '✓'), 'full': ('Both modules', '✓', '✓')}
    lines = ['# 相机验证集组件消融实验', '',
             '| Variant | DINOv3 | Mscale | DPA | MAE ↓ | RMSE ↓ | R² ↑ |',
             '|:--|:--:|:--:|:--:|--:|--:|--:|']
    for row in rows:
        label, ms, dpa = labels[row['variant']]
        cells = [f"{row['metrics'][key]['mean']:.3f} ± {row['metrics'][key]['sample_sd']:.3f}" for key in KEYS]
        lines.append(f"| {label} | ✓ | {ms} | {dpa} | " + ' | '.join(cells) + ' |')
    lines += ['', '随机种子为 5、10、15；数值为均值 ± 样本标准差。MAE 和 RMSE 单位为百分点；各指标为 Grass、Total Clover、Weeds 的宏平均。', '',
              '† Mscale 的三个训练均在 62/100 轮时中断，使用中断前按训练集 MAE 选出的最佳权重；其余结果记录为 100 轮，训练轮数不一致，因此本行是阶段性结果。', '']
    if args.dpa_policy == 'actual':
        lines += ['‡ DPA 行取自 `cbam` 目录：三个检查点记录的实际模型均为 DPA，且重新推理得到的逐图预测与保存结果一致（最大偏差低于 0.005 个百分点）。目录名称及结果 JSON 标签与权重类型不一致。', '']
    else:
        lines += ['‡ 按用户指定的目录标签取 `dpa` 目录，但该目录的三个检查点实际为 Standard CBAM；因此此行不能解释为 DPA 模块的性能。', '']
    lines += ['Baseline 取自注意力对比实验，Both modules 取自 `biomass_run` 的训练集选模最佳权重；各组并非同一轮同步训练的严格配对比较。', '']
    out = ROOT / 'outputs/ablation'
    out.mkdir(parents=True, exist_ok=True)
    (out / '消融实验结果.md').write_text('\n'.join(lines), encoding='utf-8')
    (out / '消融实验汇总.json').write_text(json.dumps({'dpa_policy': args.dpa_policy, 'rows': rows}, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    print('Saved component ablation summary and JSON.')


if __name__ == '__main__':
    main()
