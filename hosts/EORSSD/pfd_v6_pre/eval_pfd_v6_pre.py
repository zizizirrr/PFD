"""Evaluate a PFD v6 checkpoint on the new ``dataset/ORSSD`` split.

Same inference flow as ``scripts/repro_pfd_v6.py``:

  image -> frozen host features -> PFD.refine -> classifier
        -> bilinear to original size -> softmax[:,1] = P(foreground)

Reports 2-class mIoU and SOD metrics (S_alpha, maxF_beta, E_phi_max, MAE)
for both the refined probability and the unrefined coarse baseline, using the
continuous probability for SOD metrics and ``prob >= 0.5`` for mIoU.

No training, no checkpoint writes.
"""

import argparse
import csv
import json
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import torch
import torch.nn.functional as F
import yaml
from PIL import Image

from dataset.transform import normalize
from model.pfd import PFD
from model.semseg.deeplabv3plus import DeepLabV3Plus

try:
    from py_sod_metrics import Smeasure, Fmeasure, Emeasure, MAE
except ImportError:
    Smeasure = Fmeasure = Emeasure = MAE = None


def load_baseline(cfg, checkpoint, device):
    """Load a host from any UniMatch-family checkpoint (see train_pfd)."""
    model = DeepLabV3Plus(cfg)
    ckpt = torch.load(checkpoint, map_location='cpu')
    state = {
        (k[7:] if k.startswith('module.') else k): v
        for k, v in ckpt['model'].items()
    }
    host = model.state_dict()
    filtered = {k: v for k, v in state.items() if k in host}
    dropped = sorted(set(state) - set(host))
    missing = sorted(set(host) - set(filtered))
    if missing:
        raise RuntimeError(
            'Checkpoint is missing host tensors: {}'.format(missing[:10])
        )
    bad_shape = [k for k, v in filtered.items() if v.shape != host[k].shape]
    if bad_shape:
        raise RuntimeError(
            'Host tensor shape mismatch: {}'.format(bad_shape[:10])
        )
    if dropped:
        print('load_baseline | dropped {:.0f} method-specific tensors ({}...)'
              .format(len(dropped), ', '.join(dropped[:4])), flush=True)
    model.load_state_dict(filtered, strict=True)
    model.to(device).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model


def load_pfd(checkpoint, device, fixed_gate=0.16):
    pfd = PFD(fixed_gate=fixed_gate)
    ckpt = torch.load(checkpoint, map_location='cpu')
    state = {
        (k[7:] if k.startswith('module.') else k): v
        for k, v in ckpt['pfd'].items()
    }
    pfd.load_state_dict(state, strict=True)
    pfd.to(device).eval()
    for p in pfd.parameters():
        p.requires_grad_(False)
    return pfd, ckpt


def foreground_probability(classifier, features, size):
    logits = classifier(features)
    logits = F.interpolate(
        logits, size=size, mode='bilinear', align_corners=True
    )
    return logits.softmax(dim=1)[:, 1]


class Metrics:
    def __init__(self):
        self.available = Smeasure is not None
        if self.available:
            self.sm = Smeasure()
            self.fm = Fmeasure()
            self.em = Emeasure()
            self.mae = MAE()
        self.intersection = np.zeros(2, dtype=np.int64)
        self.union = np.zeros(2, dtype=np.int64)
        self.count = 0

    def update(self, prob, gt):
        target = (gt > 0).astype(np.uint8)
        pred = (prob >= 0.5).astype(np.uint8)

        for cls in (0, 1):
            p = pred == cls
            t = target == cls
            self.intersection[cls] += int((p & t).sum())
            self.union[cls] += int((p | t).sum())

        if self.available:
            pred_u8 = np.clip(
                np.rint(prob * 255.0), 0, 255
            ).astype(np.uint8)
            target_u8 = target * 255
            self.sm.step(pred_u8, target_u8)
            self.fm.step(pred_u8, target_u8)
            self.em.step(pred_u8, target_u8)
            self.mae.step(pred_u8, target_u8)
        self.count += 1

    def results(self):
        iou = self.intersection / np.maximum(self.union, 1)
        out = {
            'mIoU': float(iou.mean() * 100),
            'IoU_bg': float(iou[0] * 100),
            'IoU_fg': float(iou[1] * 100),
        }
        if self.available and self.count:
            out.update({
                'S_alpha': float(self.sm.get_results()['sm']),
                'maxF_beta': float(
                    self.fm.get_results()['fm']['curve'].max()
                ),
                'E_phi_max': float(
                    self.em.get_results()['em']['curve'].max()
                ),
                'MAE': float(self.mae.get_results()['mae']),
            })
        return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', default='configs/ORSSD.yaml')
    parser.add_argument(
        '--baseline', default='exp/ORSSD_UniMatch_Baseline/best.pth'
    )
    parser.add_argument(
        '--checkpoint', default='exp/PFD_v6_ORSSD_pre/best_pfd.pth'
    )
    parser.add_argument('--split', default='splits/orssd_pre/test.txt')
    parser.add_argument(
        '--data-root', default='.',
        help='Prefix for split rows; new rows start with dataset/ORSSD/...'
    )
    parser.add_argument(
        '--gt-threshold', type=int, default=0,
        help='Binarise GT at raw >= N (0 = raw > 0). '
             'EORSSD test masks are antialiased: use 128.'
    )
    parser.add_argument(
        '--output', default='exp/PFD_v6_ORSSD_pre/test'
    )
    parser.add_argument('--limit', type=int, default=0)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--fixed-gate', type=float, default=0.16,
                        help='Effective residual coefficient at inference (default 0.16)')
    args = parser.parse_args()

    cfg = yaml.safe_load(open(args.config))
    device = torch.device(args.device)
    root = Path(args.data_root)

    rows = [
        r for r in Path(args.split).read_text().splitlines() if r.strip()
    ]
    if args.limit:
        rows = rows[:args.limit]

    baseline = load_baseline(cfg, args.baseline, device)
    pfd, pfd_ckpt = load_pfd(args.checkpoint, device, fixed_gate=args.fixed_gate)

    out = Path(args.output)
    prob_dir = out / 'prob'
    mask_dir = out / 'mask'
    prob_dir.mkdir(parents=True, exist_ok=True)
    mask_dir.mkdir(parents=True, exist_ok=True)

    refined_metrics = Metrics()
    coarse_metrics = Metrics()
    records = []
    started = time.time()

    with torch.inference_mode():
        for i, row in enumerate(rows):
            img_rel, gt_rel = row.split()[:2]
            image = Image.open(root / img_rel).convert('RGB')
            size = (image.height, image.width)

            gt = np.asarray(
                Image.open(root / gt_rel).convert('L')
            )
            cutoff = args.gt_threshold if args.gt_threshold > 0 else 1
            gt = (gt >= cutoff).astype(np.uint8)

            x = normalize(image).unsqueeze(0).to(device)
            features = baseline.extract_features(x)

            refined = pfd.refine(
                features, classifier=baseline.classifier
            )
            prob = foreground_probability(
                baseline.classifier, refined, size
            )[0].float().cpu().numpy()
            coarse = foreground_probability(
                baseline.classifier, features, size
            )[0].float().cpu().numpy()

            for name, arr in (('refined', prob), ('coarse', coarse)):
                if not np.isfinite(arr).all():
                    raise RuntimeError(
                        'Non-finite {} probability: {}'.format(name, img_rel)
                    )

            refined_metrics.update(prob, gt)
            coarse_metrics.update(coarse, gt)

            stem = Path(img_rel).stem
            np.save(prob_dir / (stem + '.npy'), prob.astype(np.float32))
            Image.fromarray(
                ((prob >= 0.5) * 255).astype(np.uint8)
            ).save(mask_dir / (stem + '.png'))

            def _iou(p):
                b = (p >= 0.5).astype(np.uint8)
                vals = []
                for cls in (0, 1):
                    pp, tt = b == cls, gt == cls
                    vals.append(
                        (pp & tt).sum() / max((pp | tt).sum(), 1)
                    )
                return float(np.mean(vals) * 100)

            records.append({
                'image': img_rel,
                'refined_iou': _iou(prob),
                'coarse_iou': _iou(coarse),
                'fg_ratio_refined': float((prob >= 0.5).mean()),
                'fg_ratio_coarse': float((coarse >= 0.5).mean()),
                'fg_ratio_gt': float(gt.mean()),
            })
            print(
                '[{}/{}] {} refined IoU {:.2f} | coarse IoU {:.2f}'.format(
                    i + 1, len(rows), stem,
                    records[-1]['refined_iou'],
                    records[-1]['coarse_iou']
                ),
                flush=True,
            )

    elapsed = time.time() - started
    refined_results = refined_metrics.results()
    coarse_results = coarse_metrics.results()

    with open(out / 'per_image.csv', 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0].keys()))
        writer.writeheader()
        writer.writerows(records)

    manifest = {
        'split': args.split,
        'images': len(rows),
        'checkpoint': args.checkpoint,
        'checkpoint_epoch': pfd_ckpt.get('epoch'),
        'checkpoint_val_miou': pfd_ckpt.get('val_miou'),
        'baseline': args.baseline,
        'alpha': float(pfd.fixed_gate),
        'ddim_steps': list(pfd.ddim_steps),
        'timesteps': int(pfd.timesteps),
        'refined': refined_results,
        'coarse': coarse_results,
        'elapsed_seconds': elapsed,
        'metric_protocol': (
            'mIoU on prob>=0.5; SOD on pred=round(prob*255), '
            'gt=(mask>0)*255 via py_sod_metrics'
        ),
    }
    with open(out / 'metrics.json', 'w') as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)

    print('\n===== REFINED ({} images) ====='.format(len(rows)))
    for k, v in refined_results.items():
        print('{:<10} {:.6f}'.format(k, v))
    print('\n===== COARSE BASELINE =====')
    for k, v in coarse_results.items():
        print('{:<10} {:.6f}'.format(k, v))
    print('\nElapsed {:.1f}s ({:.3f}s/image)'.format(
        elapsed, elapsed / max(len(rows), 1)
    ))
    print('Saved:', out.resolve())


if __name__ == '__main__':
    main()
