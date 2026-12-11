"""Generate seed-5 camera validation predictions from the final checkpoint."""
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
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--checkpoint', type=Path, default=ROOT / 'outputs/biomass_run/seed_5/camera/last_biomass.pt')
    parser.add_argument('--output-dir', type=Path, default=ROOT / 'draw/data')
    args = parser.parse_args()
    checkpoint_path = args.checkpoint.resolve()
    checkpoint = torch.load(checkpoint_path, map_location='cpu', mmap=True, weights_only=False)
    config = checkpoint['config']
    if (int(config['experiment']['seed']) != 5 or config['data']['source'] != 'camera' or
            checkpoint['model']['regression_head.4.weight'].shape[0] != 4):
        raise ValueError('Expected the seed-5 camera four-logit checkpoint')
    model = build_biomass_model(config, pretrained=False)
    model.load_state_dict(checkpoint['model'])
    epoch = int(checkpoint['epoch']) + 1
    del checkpoint
    device = get_device(args.device)
    model.to(device).eval()
    data_root = ROOT / 'data'
    dataset = BiomassDataset(data_root, 'val', image_size=int(config['data']['image_size']),
                             train=False, source='camera')
    loader = DataLoader(dataset, batch_size=1, shuffle=False, num_workers=0)
    predictions, targets, masks, names = [], [], [], []
    with torch.inference_mode():
        for images, target, mask, image_names in loader:
            predictions.append(model(images.to(device)).cpu().numpy())
            targets.append(target.numpy())
            masks.append(mask.numpy())
            names.extend(image_names)
    pred, truth, mask = map(np.concatenate, (predictions, targets, masks))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    out = args.output_dir / 'camera_seed5_last_predictions.csv'
    fields = ['image'] + [f'pred_{name}_percent' for name in TARGET_NAMES] + [f'true_{name}_percent' for name in TARGET_NAMES]
    with out.open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for i, name in enumerate(names):
            row = {'image': name}
            for j, target_name in enumerate(TARGET_NAMES):
                row[f'pred_{target_name}_percent'] = float(pred[i, j] * 100)
                row[f'true_{target_name}_percent'] = float(truth[i, j] * 100) if mask[i, j] else ''
            writer.writerow(row)
    manifest = data_root / 'camera/val.csv'
    metrics = {'model': 'Proposed', 'source': 'camera', 'seed': 5, 'epoch': epoch,
               'feature_layers': config['model']['feature_layers'], 'n_validation': len(dataset),
               'checkpoint_sha256': sha256(checkpoint_path), 'manifest_sha256': sha256(manifest),
               'prediction_sha256': sha256(out), 'metrics': biomass_metrics(pred, truth, mask)}
    (args.output_dir / 'camera_seed5_last_metrics.json').write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(f'Validated {len(dataset)} images from epoch {epoch}: {metrics["metrics"]["mean"]}', flush=True)


if __name__ == '__main__':
    main()
