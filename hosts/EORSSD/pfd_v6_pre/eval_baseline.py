"""Evaluate a baseline host checkpoint on the new ORSSD test split.

Coarse flow only: frozen host features -> classifier -> bilinear to original
size -> softmax[:,1].  Same metric definitions as ``eval_pfd_v6_pre.py``
(mIoU at p>=0.5; S_alpha / maxF_beta / E_phi_max / MAE on the probability).
"""

import argparse
import json
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import torch
import yaml
from PIL import Image

from dataset.transform import normalize
from pfd_v6_pre.eval_pfd_v6_pre import (
    Metrics,
    foreground_probability,
    load_baseline,
)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', default='configs/ORSSD_r50.yaml')
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--split', default='splits/orssd_pre/test.txt')
    parser.add_argument('--data-root', default='.')
    parser.add_argument('--gt-threshold', type=int, default=0,
                        help='Binarise GT at raw >= N (0 = raw > 0). '
                             'EORSSD test masks are antialiased: use 128.')
    parser.add_argument('--output', required=True,
                        help='Directory for summary.json and per-image rows')
    parser.add_argument('--limit', type=int, default=0)
    parser.add_argument('--device', default='cuda')
    args = parser.parse_args()

    cfg = yaml.safe_load(open(args.config))
    device = torch.device(args.device)
    root = Path(args.data_root)

    rows = [r for r in Path(args.split).read_text().splitlines() if r.strip()]
    if args.limit:
        rows = rows[:args.limit]

    model = load_baseline(cfg, args.checkpoint, device)

    metrics = Metrics()
    records = []
    started = time.time()

    with torch.inference_mode():
        for row in rows:
            img_rel, gt_rel = row.split()[:2]
            image = Image.open(root / img_rel).convert('RGB')
            size = (image.height, image.width)
            gt = np.asarray(Image.open(root / gt_rel).convert('L'))
            cutoff = args.gt_threshold if args.gt_threshold > 0 else 1
            gt = (gt >= cutoff).astype(np.uint8)

            x = normalize(image).unsqueeze(0).to(device)
            features = model.extract_features(x)
            prob = foreground_probability(
                model.classifier, features, size
            )[0].float().cpu().numpy()

            if not np.isfinite(prob).all():
                raise RuntimeError('Non-finite probability for {}'.format(row))

            metrics.update(prob, gt)
            pred = (prob >= 0.5).astype(np.uint8)
            records.append({
                'id': img_rel,
                'fg_pixels_pred': int(pred.sum()),
                'fg_pixels_gt': int(gt.sum()),
                'pixels': int(gt.size),
            })

    results = metrics.results()
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)

    summary = {
        'checkpoint': args.checkpoint,
        'split': args.split,
        'images': len(rows),
        'metrics': results,
        'elapsed_seconds': time.time() - started,
    }
    with open(out / 'summary.json', 'w') as handle:
        json.dump(summary, handle, indent=2)
    with open(out / 'per_image.json', 'w') as handle:
        json.dump(records, handle, indent=2)

    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
