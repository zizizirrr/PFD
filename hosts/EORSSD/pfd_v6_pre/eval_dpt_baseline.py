"""Evaluate a UniMatch-V2 DPT checkpoint at the original image resolution.

The repo's ``eval_dpt.py`` resizes every image to a fixed 512 frame, which
would make its numbers incomparable with the DeepLabV3+ matrix (evaluated at
the original resolution).  This keeps the official "stretch to a multiple of
the 14-pixel patch, forward, interpolate logits back" path but interpolates to
the image's own size, and reuses the metric accumulator of
``eval_pfd_v6_pre.py``.
"""

import argparse
import json
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

V2_DIR = Path('/mnt/0C02D5D83B2F1942/UniMatch-main-/uni_match_v2')
if str(V2_DIR) not in sys.path:
    sys.path.insert(0, str(V2_DIR))

import numpy as np
import torch
import torch.nn.functional as F
import yaml
from PIL import Image

from model.semseg.dpt import DPT  # noqa: E402

try:
    from py_sod_metrics import Smeasure, Fmeasure, Emeasure, MAE
except ImportError:
    Smeasure = Fmeasure = Emeasure = MAE = None


class Metrics:
    """Same accumulator as eval_pfd_v6_pre.Metrics (kept local because the
    V2 repo owns the ``model`` package on sys.path here)."""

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
            pred_u8 = np.clip(np.rint(prob * 255.0), 0, 255).astype(np.uint8)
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
                'maxF_beta': float(self.fm.get_results()['fm']['curve'].max()),
                'E_phi_max': float(self.em.get_results()['em']['curve'].max()),
                'MAE': float(self.mae.get_results()['mae']),
            })
        return out

MODEL_CONFIGS = {
    'small': {'encoder_size': 'small', 'features': 64,
              'out_channels': [48, 96, 192, 384]},
    'base': {'encoder_size': 'base', 'features': 128,
             'out_channels': [96, 192, 384, 768]},
    'large': {'encoder_size': 'large', 'features': 256,
              'out_channels': [256, 512, 1024, 1024]},
    'giant': {'encoder_size': 'giant', 'features': 384,
              'out_channels': [1536, 1536, 1536, 1536]},
}

IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def load_model(cfg, checkpoint, device):
    model = DPT(**{**MODEL_CONFIGS[cfg['backbone'].split('_')[-1]],
                   'nclass': cfg['nclass']})
    ckpt = torch.load(checkpoint, map_location='cpu', weights_only=False)
    state = ckpt['model']
    state = {k[len('module.'):] if k.startswith('module.') else k: v
             for k, v in state.items()}
    model.load_state_dict(state, strict=True)
    model.to(device).eval()
    return model


# Same cap as ``uni_match_v2/supervised.py``: DINOv2's manual attention
# needs ~7.6 GB for one 2030x1218 frame, which does not fit on the 24 GB card.
# Frames with a longer side are downscaled before the forward pass and the
# logits are interpolated back to the image's own size.
EVAL_MAX_SIDE = 1400


def prepare(image, device, patch=14):
    width, height = image.size
    width = max(patch, int(round(width / patch)) * patch)
    height = max(patch, int(round(height / patch)) * patch)
    scale = min(1.0, EVAL_MAX_SIDE / max(width, height))
    if scale < 1.0:
        width = max(patch, int(round(width * scale / patch)) * patch)
        height = max(patch, int(round(height * scale / patch)) * patch)
    resized = image.resize((width, height), Image.BILINEAR)
    tensor = torch.from_numpy(
        np.array(resized, dtype=np.float32) / 255.0
    ).permute(2, 0, 1).unsqueeze(0)
    tensor = (tensor - IMAGENET_MEAN) / IMAGENET_STD
    return tensor.to(device)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', required=True)
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--split', default='splits/orssd_pre/test.txt')
    parser.add_argument('--data-root', default=None,
                        help='Defaults to the config data_root')
    parser.add_argument('--gt-threshold', type=int, default=0,
                        help='Binarise GT at raw >= N (0 = raw > 0). '
                             'EORSSD test masks are antialiased: use 128.')
    parser.add_argument('--output', required=True)
    parser.add_argument('--limit', type=int, default=0)
    parser.add_argument('--device', default='cuda')
    args = parser.parse_args()

    cfg = yaml.safe_load(open(args.config))
    root = Path(args.data_root or cfg['data_root'])
    device = torch.device(args.device)

    rows = [r for r in Path(args.split).read_text().splitlines() if r.strip()]
    if args.limit:
        rows = rows[:args.limit]

    model = load_model(cfg, args.checkpoint, device)
    metrics = Metrics()
    started = time.time()

    with torch.inference_mode():
        for row in rows:
            img_rel, gt_rel = row.split()[:2]
            image = Image.open(root / img_rel).convert('RGB')
            size = (image.height, image.width)
            gt = np.asarray(Image.open(root / gt_rel).convert('L'))
            cutoff = args.gt_threshold if args.gt_threshold > 0 else 1
            gt = (gt >= cutoff).astype(np.uint8)

            tensor = prepare(image, device)
            logits = model(tensor)
            logits = F.interpolate(
                logits, size=size, mode='bilinear', align_corners=False)
            prob = logits.softmax(dim=1)[0, 1].float().cpu().numpy()

            if not np.isfinite(prob).all():
                raise RuntimeError('Non-finite probability for {}'.format(row))
            metrics.update(prob, gt)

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
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
