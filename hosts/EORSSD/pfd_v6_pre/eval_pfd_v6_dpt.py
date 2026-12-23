"""Evaluate a PFD v6 checkpoint that sits on the DINOv2-Base + DPT host.

Same inference flow and the same metric accumulator as
``eval_pfd_v6_pre.py`` (the ResNet-50 runs), only the host differs:

  image -> DPT.extract_features -> PFD.refine -> DPT.classify
        -> bilinear to the image's own size -> softmax[:, 1]

Frames whose long side exceeds ``EVAL_MAX_SIDE`` are downscaled before the
forward and the logits interpolated back, exactly as UniMatch-v2's own
evaluation does (see ``pfd_v6_pre/train_pfd_v6_dpt.py``).  That affects 3/200
test images.

Reports 2-class mIoU and SOD metrics (S_alpha, maxF_beta, E_phi_max, MAE) for
both the refined probability and the unrefined host, together with a per-image
CSV.  No training, no checkpoint writes.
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
from PIL import Image

from pfd_v6_pre.dpt_host import (  # noqa: F401  (bootstraps sys.path)
    DPTHost,
    assert_sane_imports,
    load_pfd_class,
)

# Imported after the bootstrap so ``model.semseg.deeplabv3plus`` (this repo)
# and ``model.semseg.dpt`` (UniMatch-v2) both resolve through the merged
# ``model`` namespace package.
from pfd_v6_pre.eval_pfd_v6_pre import Metrics  # noqa: E402

PFD = load_pfd_class()
assert_sane_imports()

# Same preprocessing as ``eval_dpt_baseline.py`` -- the script that produced
# the UniMatch-v2 baseline row (94.97) -- so the "host" column here is directly
# comparable with it: resize the PIL image to the nearest multiple of the
# 14-pixel patch, cap the long side, forward, then interpolate the logits back
# to the image's own size.
EVAL_MAX_SIDE = 1400
PATCH = 14

IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def prepare(image, device):
    width, height = image.size
    width = max(PATCH, int(round(width / PATCH)) * PATCH)
    height = max(PATCH, int(round(height / PATCH)) * PATCH)
    scale = min(1.0, EVAL_MAX_SIDE / max(width, height))
    if scale < 1.0:
        width = max(PATCH, int(round(width * scale / PATCH)) * PATCH)
        height = max(PATCH, int(round(height * scale / PATCH)) * PATCH)
    resized = image.resize((width, height), Image.BILINEAR)
    tensor = torch.from_numpy(
        np.array(resized, dtype=np.float32) / 255.0
    ).permute(2, 0, 1).unsqueeze(0)
    tensor = (tensor - IMAGENET_MEAN) / IMAGENET_STD
    return tensor.to(device)


def foreground_probability(classifier, features, prepared, size):
    """Logits -> 14-multiple grid -> image size -> softmax.

    ``DPT.forward`` upsamples its logits to ``(patch_h * 14, patch_w * 14)``
    before the caller resizes them to the image.  Bilinear resampling is not
    transitive, so going straight from the feature grid to the image size
    gives a slightly different probability map from the one the baseline
    evaluation produced.  Reproduce the two hops so the "host" column here is
    identical to the UniMatch-v2 baseline row.
    """
    patch_h = prepared.shape[-2] // PATCH
    patch_w = prepared.shape[-1] // PATCH
    logits = classifier(features)
    logits = F.interpolate(
        logits, size=(patch_h * PATCH, patch_w * PATCH),
        mode='bilinear', align_corners=True)
    # The final hop uses align_corners=False because that is what
    # ``eval_dpt_baseline.py`` -- the script behind the 94.97 row -- does.
    logits = F.interpolate(
        logits, size=size, mode='bilinear', align_corners=False)
    return logits.softmax(dim=1)[:, 1]


def load_pfd(checkpoint, channels, device, fixed_gate=0.16):
    pfd = PFD(channels=channels, num_classes=2,
              num_prototypes=4, fixed_gate=fixed_gate)
    ckpt = torch.load(checkpoint, map_location='cpu', weights_only=False)
    state = {
        (k[len('module.'):] if k.startswith('module.') else k): v
        for k, v in ckpt['pfd'].items()
    }
    pfd.load_state_dict(state, strict=True)
    pfd.to(device).eval()
    for p in pfd.parameters():
        p.requires_grad_(False)
    return pfd, ckpt


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--backbone', default='dinov2_base')
    parser.add_argument(
        '--baseline',
        default='exp/baselines_new_orssd/unimatchv2_dinov2/best.pth')
    parser.add_argument(
        '--checkpoint',
        default='exp/baselines_new_orssd/pfd_unimatchv2_dinov2/best_pfd.pth')
    parser.add_argument('--split', default='splits/orssd_pre/test.txt')
    parser.add_argument('--data-root', default='.')
    parser.add_argument(
        '--gt-threshold', type=int, default=0,
        help='Binarise GT at raw >= N (0 = raw > 0). '
             'EORSSD test masks are antialiased: use 128.'
    )
    parser.add_argument(
        '--output',
        default='exp/baselines_new_orssd/eval_pfd_unimatchv2_dinov2')
    parser.add_argument('--limit', type=int, default=0)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--fixed-gate', type=float, default=0.16,
                        help='Effective residual coefficient at inference (default 0.16)')
    args = parser.parse_args()

    device = torch.device(args.device)
    root = Path(args.data_root)

    rows = [
        r for r in Path(args.split).read_text().splitlines() if r.strip()
    ]
    if args.limit:
        rows = rows[:args.limit]

    host = DPTHost(
        encoder_size=args.backbone.split('_')[-1], nclass=2)
    host_epoch, host_best = host.load_frozen(args.baseline, device)
    pfd, pfd_ckpt = load_pfd(args.checkpoint, host.channels, device, fixed_gate=args.fixed_gate)
    print(
        'host | {} | epoch {} (val {}) | PFD epoch {} (val {})'.format(
            args.backbone, host_epoch,
            'n/a' if host_best is None else '{:.2f}'.format(host_best),
            pfd_ckpt.get('epoch'),
            'n/a' if pfd_ckpt.get('val_miou') is None
            else '{:.2f}'.format(pfd_ckpt['val_miou'])),
        flush=True)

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

            gt = np.asarray(Image.open(root / gt_rel).convert('L'))
            cutoff = args.gt_threshold if args.gt_threshold > 0 else 1
            gt = (gt >= cutoff).astype(np.uint8)

            x = prepare(image, device)

            features = host.extract_features(x)
            refined = pfd.refine(features, classifier=host.classifier)
            prob = foreground_probability(
                host.classifier, refined, x, size)[0].float().cpu().numpy()
            coarse = foreground_probability(
                host.classifier, features, x, size)[0].float().cpu().numpy()

            for name, arr in (('refined', prob), ('coarse', coarse)):
                if not np.isfinite(arr).all():
                    raise RuntimeError(
                        'Non-finite {} probability: {}'.format(name, img_rel))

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
                        (pp & tt).sum() / max((pp | tt).sum(), 1))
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
                '[{}/{}] {} refined IoU {:.2f} | host IoU {:.2f}'.format(
                    i + 1, len(rows), stem,
                    records[-1]['refined_iou'],
                    records[-1]['coarse_iou']),
                flush=True)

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
        'backbone': args.backbone,
        'alpha': float(pfd.fixed_gate),
        'ddim_steps': list(pfd.ddim_steps),
        'timesteps': int(pfd.timesteps),
        'refined': refined_results,
        'coarse': coarse_results,
        'elapsed_seconds': elapsed,
        'metric_protocol': (
            'mIoU on prob>=0.5; SOD on pred=round(prob*255), '
            'gt=(mask>0)*255 via py_sod_metrics'),
    }
    with open(out / 'metrics.json', 'w') as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)

    print('\n===== REFINED ({} images) ====='.format(len(rows)))
    for k, v in refined_results.items():
        print('{:<10} {:.6f}'.format(k, v))
    print('\n===== HOST (unrefined) =====')
    for k, v in coarse_results.items():
        print('{:<10} {:.6f}'.format(k, v))
    print('\nElapsed {:.1f}s ({:.3f}s/image)'.format(
        elapsed, elapsed / max(len(rows), 1)))
    print('Saved:', out.resolve())


if __name__ == '__main__':
    main()
