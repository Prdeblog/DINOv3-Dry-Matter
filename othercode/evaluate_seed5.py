"""Evaluate a selected checkpoint on a camera or phone validation set."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import torch
from torch.utils.data import DataLoader

from clover_dm.constants import TARGET_NAMES
from clover_dm.data import BiomassDataset
from clover_dm.regression import biomass_metrics
from clover_dm.utils import build_biomass_model, get_device


def sha256(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--train-source', required=True, choices=('camera', 'phone'))
    parser.add_argument('--val-source', required=True, choices=('camera', 'phone'))
    parser.add_argument('--seed', type=int, default=5)
    parser.add_argument('--architecture', default='proposed',
                        choices=('proposed', 'vgg16', 'regnet_y_400mf', 'mobilenet_v3_large'))
    parser.add_argument('--checkpoint', type=Path, help='Override the default checkpoint path')
    parser.add_argument('--output-dir', type=Path, help='Override the default result directory')
    parser.add_argument('--label', help='Override the model label recorded in the result')
    parser.add_argument('--device', default='cuda:0')
    args = parser.parse_args()
    if args.architecture == 'proposed':
        checkpoint_path = ROOT / 'outputs' / 'biomass_run' / f'seed_{args.seed}' / args.train_source / 'best_biomass.pt'
        dest = ROOT / 'othercode' / 'results' / 'predictions' / f'{args.train_source}_to_{args.val_source}'
        if args.seed != 5:
            dest = dest / f'seed_{args.seed}'
    else:
        checkpoint_path = ROOT / 'outputs' / 'baselines' / args.architecture / f'seed_{args.seed}' / args.train_source / 'best_biomass.pt'
        dest = ROOT / 'othercode' / 'results' / 'predictions' / 'baselines' / args.architecture / f'{args.train_source}_to_{args.val_source}'
        if args.seed != 5:
            dest = dest / f'seed_{args.seed}'
    if args.checkpoint:
        checkpoint_path = args.checkpoint if args.checkpoint.is_absolute() else ROOT / args.checkpoint
    if args.output_dir:
        dest = args.output_dir if args.output_dir.is_absolute() else ROOT / args.output_dir
    checkpoint_path = checkpoint_path.resolve()
    dest = dest.resolve()
    if (dest / 'val_predictions.csv').exists() or (dest / 'val_metrics.json').exists():
        raise FileExistsError(f'Refusing to overwrite existing validation results: {dest}')
    checkpoint = torch.load(checkpoint_path, map_location='cpu', mmap=True, weights_only=False)
    cfg = checkpoint['config']
    if (int(cfg['experiment']['seed']) != args.seed or cfg['data']['source'] != args.train_source or
            checkpoint['model']['regression_head.4.weight'].shape[0] != 4 or
            checkpoint.get('selection_metric') != 'train_eval_mae_percent'):
        raise ValueError('Checkpoint is not the expected training-selected model')
    if args.architecture != 'proposed' and cfg['model']['architecture'] != args.architecture:
        raise ValueError('Checkpoint architecture does not match requested baseline')
    epoch = int(checkpoint['epoch']) + 1
    selected_mae = float(checkpoint['best_mae'])
    model = build_biomass_model(cfg, pretrained=False)
    model.load_state_dict(checkpoint['model'])
    del checkpoint
    device = get_device(args.device)
    model.to(device).eval()
    dataset = BiomassDataset(ROOT / 'data', 'val', image_size=int(cfg['data']['image_size']),
                             train=False, source=args.val_source)
    loader = DataLoader(dataset, batch_size=1, shuffle=False, num_workers=0)
    predictions, targets, masks, names = [], [], [], []
    with torch.inference_mode():
        for images, target, mask, image_names in loader:
            predictions.append(model(images.to(device)).cpu().numpy())
            targets.append(target.numpy())
            masks.append(mask.numpy())
            names.extend(image_names)
    pred, truth, mask = map(np.concatenate, (predictions, targets, masks))
    metrics = biomass_metrics(pred, truth, mask)
    dest.mkdir(parents=True, exist_ok=True)
    csv_path = dest / 'val_predictions.csv'
    fields = ['image'] + [f'pred_{name}_percent' for name in TARGET_NAMES] + [f'true_{name}_percent' for name in TARGET_NAMES]
    with csv_path.open('x', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for i, name in enumerate(names):
            row = {'image': name}
            for j, target_name in enumerate(TARGET_NAMES):
                row[f'pred_{target_name}_percent'] = float(pred[i, j] * 100)
                row[f'true_{target_name}_percent'] = float(truth[i, j] * 100) if mask[i, j] else ''
            writer.writerow(row)
    manifest = ROOT / 'data' / args.val_source / ('val.csv' if args.val_source == 'camera' else 'phone_gt_val.csv')
    result = {'model': args.label or ('Proposed' if args.architecture == 'proposed' else args.architecture),
              'seed': args.seed, 'train_source': args.train_source,
              'validation_source': args.val_source, 'epoch': epoch,
              'checkpoint': str(checkpoint_path.relative_to(ROOT)), 'checkpoint_sha256': sha256(checkpoint_path),
              'selection_metric': 'train_eval_mae_percent', 'selection_train_mae': selected_mae,
              'n_validation': len(dataset), 'manifest_sha256': sha256(manifest),
              'prediction_sha256': sha256(csv_path), 'metrics': metrics}
    (dest / 'val_metrics.json').write_text(json.dumps(result, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    print(f'{args.train_source} -> {args.val_source}, seed={args.seed}, epoch={epoch}, n={len(dataset)}: {metrics["mean"]}', flush=True)


if __name__ == '__main__':
    main()
