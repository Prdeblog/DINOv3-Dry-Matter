"""Recompute Table 4 with paired plot-cluster bootstrap for four models."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = Path(__file__).resolve().parent
PRED = OUT / 'results' / 'predictions'
MODELS = {
    'VGG16': PRED / 'baselines/vgg16/phone_to_phone',
    'RegNetY-400MF': PRED / 'baselines/regnet_y_400mf/phone_to_phone',
    'MobileNetV3-Large': PRED / 'baselines/mobilenet_v3_large/phone_to_phone',
    'Proposed': PRED / 'phone_to_phone',
}
TARGETS = ('grass', 'clover', 'weeds')
TRUTH = ('Grass Dried', 'Clover Dried', 'Weeds Dried')


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--replicates', type=int, default=10000)
    parser.add_argument('--bootstrap-seed', type=int, default=20261201)
    args = parser.parse_args()
    if args.replicates < 2:
        raise ValueError('At least two replicates are required')
    manifest_path = ROOT / 'data/phone/phone_gt_val.csv'
    manifest = pd.read_csv(manifest_path)
    if manifest['Image Name'].duplicated().any() or manifest['Plot'].isna().any():
        raise ValueError('Image IDs must be unique and plot IDs nonmissing')
    manifest = manifest.set_index('Image Name')
    truth = manifest[list(TRUTH)].to_numpy(dtype=np.float64)
    if not np.isfinite(truth).all():
        raise ValueError('All three observed labels must be finite')
    errors, run_info = [], {}
    for name, folder in MODELS.items():
        info = json.loads((folder / 'val_metrics.json').read_text(encoding='utf-8'))
        checkpoint = ROOT / info['checkpoint']
        prediction_path = folder / 'val_predictions.csv'
        if (info['seed'] != 5 or info['train_source'] != 'phone' or info['validation_source'] != 'phone'
                or info['selection_metric'] != 'train_eval_mae_percent'
                or digest(checkpoint) != info['checkpoint_sha256']
                or digest(prediction_path) != info['prediction_sha256']
                or digest(manifest_path) != info['manifest_sha256']):
            raise ValueError(f'Invalid or changed provenance: {name}')
        pred = pd.read_csv(prediction_path)
        if pred['image'].duplicated().any() or set(pred['image']) != set(manifest.index):
            raise ValueError(f'Prediction images do not match validation set: {name}')
        pred = pred.set_index('image').loc[manifest.index]
        recorded = pred[[f'true_{target}_percent' for target in TARGETS]].to_numpy(dtype=np.float64)
        predicted = pred[[f'pred_{target}_percent' for target in TARGETS]].to_numpy(dtype=np.float64)
        if not np.isfinite(predicted).all() or not np.allclose(recorded, truth, atol=1e-4, rtol=0):
            raise ValueError(f'Nonfinite predictions or mismatched labels: {name}')
        error = predicted - truth
        point = (np.abs(error).mean(axis=0).mean(), np.sqrt((error**2).mean(axis=0)).mean())
        expected = info['metrics']['mean']
        if not np.allclose(point, (expected['mae_percent'], expected['rmse_percent']), atol=1e-4, rtol=0):
            raise ValueError(f'Recomputed metrics do not match saved metrics: {name}')
        errors.append(error)
        run_info[name] = info
    errors = np.stack(errors, axis=1)
    n, n_models, n_targets = errors.shape
    plots, plot_index = np.unique(manifest['Plot'].to_numpy(), return_inverse=True)
    rng = np.random.default_rng(args.bootstrap_seed)
    distribution = np.empty((args.replicates, n_models, 2), dtype=np.float64)
    for start in range(0, args.replicates, 500):
        end = min(args.replicates, start + 500)
        samples = rng.integers(0, len(plots), size=(end - start, len(plots)))
        counts = np.zeros((end - start, len(plots)), dtype=np.int32)
        np.add.at(counts, (np.arange(end - start)[:, None], samples), 1)
        weights = counts[:, plot_index]
        denominator = weights.sum(axis=1)[:, None, None]
        absolute = (weights @ np.abs(errors).reshape(n, -1)).reshape(-1, n_models, n_targets)
        squared = (weights @ (errors**2).reshape(n, -1)).reshape(-1, n_models, n_targets)
        distribution[start:end, :, 0] = (absolute / denominator).mean(axis=2)
        distribution[start:end, :, 1] = np.sqrt(squared / denominator).mean(axis=2)
    ci = np.quantile(distribution, [.025, .975], axis=0, method='linear')
    point = np.stack((np.abs(errors).mean(axis=0).mean(axis=1),
                      np.sqrt((errors**2).mean(axis=0)).mean(axis=1)), axis=1)
    output = OUT / 'results'
    output.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output / 'table4_bootstrap_distribution.npz', samples=distribution,
                        model_order=np.asarray(list(MODELS)))
    results = {'seed': 5, 'n_quadrats': n, 'n_plots': len(plots),
               'replicates': args.replicates, 'bootstrap_seed': args.bootstrap_seed,
               'method': 'paired plot-cluster bootstrap; image-weighted percentile 95% CI', 'models': {}}
    lines = ['# Table 4. 手机验证集的地块聚类 Bootstrap 区间', '',
             '| Model | Seed | MAE (pp) | MAE 95% CI (pp) | RMSE (pp) | RMSE 95% CI (pp) |',
             '|:--|--:|--:|:--|--:|:--|']
    for i, name in enumerate(MODELS):
        results['models'][name] = {'mae': float(point[i, 0]), 'rmse': float(point[i, 1]),
            'mae_ci': [float(ci[0, i, 0]), float(ci[1, i, 0])],
            'rmse_ci': [float(ci[0, i, 1]), float(ci[1, i, 1])],
            'checkpoint': run_info[name]['checkpoint'], 'checkpoint_sha256': run_info[name]['checkpoint_sha256'],
            'prediction_sha256': run_info[name]['prediction_sha256'], 'best_epoch': run_info[name]['epoch']}
        lines.append(f'| {name} | 5 | {point[i,0]:.3f} | [{ci[0,i,0]:.3f}, {ci[1,i,0]:.3f}] | '
                     f'{point[i,1]:.3f} | [{ci[0,i,1]:.3f}, {ci[1,i,1]:.3f}] |')
    lines += ['', f'手机验证集共 {n} 个样方、{len(plots)} 个地块。对地块有放回重采样 {args.replicates:,} 次，每次抽取 {len(plots)} 个地块并保留其中全部样方；重复地块重复计权，按重采样样方等权计算。四个模型使用完全相同的重采样地块。区间为第 2.5 和 97.5 百分位，bootstrap 随机种子为 {args.bootstrap_seed}。', '',
              'MAE 和 RMSE 分别先对 Grass、Total Clover、Weeds 计算，再对三项算术平均；单位为百分点。区间描述固定种子 5 检查点下的地块抽样变异，不包含训练随机性；地块间是否独立仍取决于田间设计。', '',
              '四个模型均使用手机训练数据和按训练集宏平均 MAE 选出的 `best_biomass.pt`。VGG16 和 Proposed 的原训练过程逐轮记录了验证指标；VGG16 的原运行没有状态文件，但有完整的 100 轮记录和所选权重。未重新训练模型。', '']
    (output / 'table4_bootstrap.json').write_text(json.dumps(results, indent=2, ensure_ascii=False)+'\n', encoding='utf-8')
    (OUT / 'Table4.md').write_text('\n'.join(lines), encoding='utf-8')
    print('Saved Table4.md and paired bootstrap results', flush=True)


if __name__ == '__main__':
    main()
