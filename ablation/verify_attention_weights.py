"""Check stored compact attention weights against their prediction CSVs."""
import csv
import hashlib
from pathlib import Path
import sys

import numpy as np
import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'cbamvsdpa'))

from attention_model import AttentionComparisonBiomassNet
from clover_dm.data import BiomassDataset


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def main():
    device = torch.device('cuda:0')
    dataset = BiomassDataset(ROOT / 'data', 'val', image_size=512, train=False, source='camera')
    loader = DataLoader(dataset, batch_size=1, shuffle=False, num_workers=0)
    model = AttentionComparisonBiomassNet(attention='dpa', backbone_name=str(ROOT / 'checkpoints/dinov3'),
        feature_layers=(8, 16, 24), pretrained_backbone=True, local_files_only=True).to(device).eval()
    for seed in (5, 10, 15):
        folder = ROOT / 'outputs/cbamvsdpa/cbam' / f'seed_{seed}'
        checkpoint = torch.load(folder / 'best_task.pt', map_location='cpu', mmap=True, weights_only=False)
        if checkpoint['variant'] != 'dpa' or checkpoint['seed'] != seed:
            raise ValueError('Checkpoint does not contain the expected DPA variant')
        if checkpoint['provenance']['backbone_sha256'] != digest(ROOT / 'checkpoints/dinov3/model.safetensors'):
            raise ValueError('Backbone differs from the one recorded by the checkpoint')
        missing, unexpected = model.load_state_dict(checkpoint['task_state'], strict=False)
        if unexpected or any(not key.startswith('encoder.backbone.') for key in missing):
            raise ValueError('Unexpected DPA checkpoint state')
        with (folder / 'val_predictions.csv').open(encoding='utf-8-sig', newline='') as stream:
            expected = {row['image']: row for row in csv.DictReader(stream)}
        differences = []
        with torch.inference_mode():
            for images, _, _, names in loader:
                pred = model(images.to(device)).cpu().numpy()[0]
                row = expected[names[0]]
                for idx, label in ((0, 'grass'), (1, 'clover'), (4, 'weeds')):
                    differences.append(abs(float(pred[idx]) * 100 - float(row[f'pred_{label}_percent'])))
        max_diff = max(differences)
        if len(expected) != len(dataset) or max_diff > 0.02:
            raise ValueError(f'DPA seed {seed} predictions differ from checkpoint: {max_diff}')
        print(f'DPA seed {seed}: checkpoint matches saved predictions; max difference={max_diff:.6f} pp', flush=True)


if __name__ == '__main__':
    main()
