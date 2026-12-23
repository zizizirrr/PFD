"""Independent U2PL EMA Teacher OFF/ON + original PFD v6 ORSSD Test200 evaluation.

Requires the same packages as eval_u2pl_orssd_sod.py, including py_sod_metrics.
The loader's validation split must be configured for the official independent Test200.
Run: torchrun --standalone --nproc_per_node=1 eval_u2pl_pfd_v6.py ...
"""
import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F
from py_sod_metrics import Smeasure, Fmeasure, Emeasure, MAE

from u2pl.dataset.builder_orssd import get_loader
from u2pl.utils.utils import set_random_seed
from u2pl_pfd_adapter import build_u2pl_pfd


BASELINE_TEST200 = {
    'miou': 0.749333, 's_alpha': 0.731801, 'max_f_beta': 0.627345,
    'e_phi_max': 0.802186, 'mae': 0.073923,
}


def make_metrics():
    return {'s': Smeasure(), 'f': Fmeasure(), 'e': Emeasure(), 'mae': MAE()}


def scalar(x):
    return float(np.asarray(x).item())


def measure_results(measures):
    s = measures['s'].get_results()['sm']
    f = np.max(measures['f'].get_results()['fm']['curve'])
    e = np.max(measures['e'].get_results()['em']['curve'])
    mae = measures['mae'].get_results()['mae']
    return {'s_alpha': scalar(s), 'max_f_beta': scalar(f),
            'e_phi_max': scalar(e), 'mae': scalar(mae)}


@torch.no_grad()
def evaluate(model, loader, enabled, expected_images=200):
    model.eval()
    model.enabled = enabled
    measures = make_metrics()
    intersections = np.zeros(2, dtype=np.float64)
    unions = np.zeros(2, dtype=np.float64)
    count = 0

    for images, masks in loader:
        images = images.cuda(non_blocking=True)
        masks = masks.cuda(non_blocking=True).long()
        if masks.ndim == 4 and masks.shape[1] == 1:
            masks = masks[:, 0]
        if masks.ndim != 3:
            raise RuntimeError('Expected masks BxHxW, got {}'.format(tuple(masks.shape)))
        logits = model(images)['pred']
        logits = F.interpolate(logits, size=masks.shape[-2:],
                               mode='bilinear', align_corners=True)
        fg_prob = logits.softmax(dim=1)[:, 1]
        hard = logits.argmax(dim=1)
        valid = masks != 255

        for c in (0, 1):
            p = (hard == c) & valid
            t = (masks == c) & valid
            intersections[c] += (p & t).sum().item()
            unions[c] += (p | t).sum().item()

        for j in range(images.shape[0]):
            # py_sod_metrics expects a uint8 saliency map and binary uint8 GT.
            # Do not use the hard mask as the SOD prediction.
            prob = fg_prob[j].detach().float().cpu().numpy()
            pred_u8 = (prob.clip(0, 1) * 255.0).round().astype(np.uint8)
            gt = masks[j].detach().cpu().numpy()
            if np.any((gt != 0) & (gt != 1) & (gt != 255)):
                raise RuntimeError('Expected 0/1/255 GT, found {}'.format(np.unique(gt)))
            # Existing SOD evaluator must use the same ignore-mask behavior.
            if (gt == 255).any():
                raise RuntimeError('GT contains ignore=255. Verify the original SOD evaluator protocol.')
            gt_u8 = (gt == 1).astype(np.uint8) * 255
            for meter in measures.values():
                meter.step(pred=pred_u8, gt=gt_u8)
            count += 1

    if count != expected_images:
        raise RuntimeError('Expected official Test{} but got {} images. '
                           'Check config and split paths.'.format(expected_images, count))
    iou = intersections / np.maximum(unions, 1)
    scores = {'num_images': count, 'bg_iou': float(iou[0]),
              'fg_iou': float(iou[1]), 'miou': float(iou.mean())}
    scores.update(measure_results(measures))
    return scores


def show(label, scores):
    print('{} | N={} | BG IoU={:.4f}% FG IoU={:.4f}% mIoU={:.4f}% '
          '| Sα={:.6f} maxFβ={:.6f} Eφmax={:.6f} MAE={:.6f}'.format(
              label, scores['num_images'], scores['bg_iou'] * 100,
              scores['fg_iou'] * 100, scores['miou'] * 100,
              scores['s_alpha'], scores['max_f_beta'], scores['e_phi_max'],
              scores['mae']), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', default='experiments/orssd/binary/config_test200.yaml')
    ap.add_argument('--host-checkpoint', default='experiments/orssd/binary/checkpoints/ckpt_best.pth')
    ap.add_argument('--pfd-checkpoint', default='experiments/orssd/binary/pfd_v6/best_pfd.pth')
    ap.add_argument('--output', default='experiments/orssd/binary/pfd_v6/test200')
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--expected-images', type=int, default=200)
    # mIoU tolerance in absolute fraction (1e-4 = 0.01 percentage point).
    ap.add_argument('--baseline-miou-tolerance', type=float, default=1e-4)
    args = ap.parse_args()

    if int(os.environ.get('WORLD_SIZE', '1')) != 1:
        raise RuntimeError('Use exactly one GPU for this evaluator')
    local_rank = int(os.environ.get('LOCAL_RANK', '0'))
    torch.cuda.set_device(local_rank)
    dist.init_process_group('nccl', init_method='env://')
    model = None
    try:
        set_random_seed(args.seed)
        model, cfg = build_u2pl_pfd(args.config, args.host_checkpoint)
        if cfg['net']['num_classes'] != 2:
            raise RuntimeError('Expected binary U2PL')
        _, _, test_loader = get_loader(cfg, seed=args.seed)

        # OFF result is the original EMA Teacher; verify BEFORE reporting ON.
        off = evaluate(model, test_loader, enabled=False,
                       expected_images=args.expected_images)
        show('PFD OFF', off)
        miou_diff = abs(off['miou'] - BASELINE_TEST200['miou'])
        if miou_diff > args.baseline_miou_tolerance:
            raise RuntimeError(
                'OFF does not reproduce fixed Test200 baseline: {:.6f} vs {:.6f}; '
                'difference {:.6f}. Check split/config, resizing, normalization, '
                'checkpoint and pooling. Do not compare ON until fixed.'.format(
                    off['miou'], BASELINE_TEST200['miou'], miou_diff))
        print('PASS: baseline Test200 pooled mIoU parity', flush=True)

        ckpt = torch.load(args.pfd_checkpoint, map_location='cpu')
        if ckpt.get('host_key', 'teacher_state') != 'teacher_state':
            raise RuntimeError('PFD checkpoint host_key is not teacher_state')
        model.load_adapter_state_dict(ckpt['pfd_adapter'])
        print('Loaded PFD checkpoint: epoch={}, Val60 mIoU={:.4f}%'.format(
            ckpt.get('epoch'), 100 * ckpt.get('val_miou', float('nan'))), flush=True)

        on = evaluate(model, test_loader, enabled=True,
                      expected_images=args.expected_images)
        show('PFD ON ', on)
        keys = ['bg_iou', 'fg_iou', 'miou', 's_alpha', 'max_f_beta', 'e_phi_max', 'mae']
        delta = {k: on[k] - off[k] for k in keys}
        print('DELTA   | BG={:+.4f}pp FG={:+.4f}pp mIoU={:+.4f}pp '
              '| Sα={:+.6f} maxFβ={:+.6f} Eφmax={:+.6f} MAE={:+.6f}'.format(
                  100 * delta['bg_iou'], 100 * delta['fg_iou'],
                  100 * delta['miou'], delta['s_alpha'], delta['max_f_beta'],
                  delta['e_phi_max'], delta['mae']), flush=True)
        out_dir = Path(args.output)
        out_dir.mkdir(parents=True, exist_ok=True)
        result = {'config': vars(args), 'off': off, 'on': on, 'delta': delta,
                  'checkpoint_epoch': ckpt.get('epoch'),
                  'checkpoint_val_miou': ckpt.get('val_miou')}
        (out_dir / 'metrics.json').write_text(json.dumps(result, indent=2))
        print('Saved', str(out_dir / 'metrics.json'), flush=True)
    finally:
        if model is not None:
            model.close()
        # Do not destroy the process group while an exception is propagating:
        # PyTorch's distributed exception hook may still call get_rank().
        import sys
        if sys.exc_info()[0] is None and dist.is_initialized():
            dist.destroy_process_group()


if __name__ == '__main__':
    main()
