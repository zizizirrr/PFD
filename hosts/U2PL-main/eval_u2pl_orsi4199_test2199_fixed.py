#!/usr/bin/env python3
"""ORSI-4199 Test2199: independent frozen U2PL EMA Teacher OFF/ON PFD v6.

Launch from U2PL-main:
  torchrun --standalone --nproc_per_node=1 eval_u2pl_orsi4199_test2199.py

Loads the NEW ORSI-trained host and PFD; never changes the dataset or checkpoints.
Uses the new ORSI training validation transform, with an in-memory Test-list switch.
All IoU values are pooled across Test images, not an average of per-image IoUs.
"""
import argparse
import copy
import csv
import hashlib
import json
import os
import re
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F
from py_sod_metrics import Smeasure, Fmeasure, Emeasure, MAE

from u2pl.dataset.orsi4199 import build_orssd_val_loader
from u2pl.utils.utils import set_random_seed
from u2pl_pfd_adapter import build_u2pl_pfd

KEYS = ('bg_iou', 'fg_iou', 'miou', 's_alpha', 'max_f_beta', 'e_phi_max', 'mae')
IMAGE_EXT = {'.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff'}


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def validate_split(root, split_file, expected):
    """Read-only verification of existing ORSI Test folder and existing manifest."""
    root = Path(root).resolve()
    split_file = Path(split_file).resolve()
    test_img = root / 'Test' / 'Image'
    test_gt = root / 'Test' / 'GT'
    if not test_img.is_dir() or not test_gt.is_dir():
        raise RuntimeError('Missing ORSI Test/Image or Test/GT under {}'.format(root))

    def stems(folder):
        result = {}
        for p in folder.iterdir():
            if p.is_file() and p.suffix.lower() in IMAGE_EXT:
                if p.stem in result:
                    raise RuntimeError('Duplicate stem in {}: {}'.format(folder, p.stem))
                result[p.stem] = p
        return result

    im, gt = stems(test_img), stems(test_gt)
    if len(im) != expected or len(gt) != expected or im.keys() != gt.keys():
        raise RuntimeError('Test folders mismatch: image={} GT={} paired={} expected={}'.format(
            len(im), len(gt), len(im.keys() & gt.keys()), expected))

    lines = [re.split(r'\s+(?=Test/GT/)', line.strip(), maxsplit=1)
             for line in split_file.read_text().splitlines() if line.strip()]
    if len(lines) != expected:
        raise RuntimeError('Test manifest length {} != {}'.format(len(lines), expected))
    seen = set()
    for line in lines:
        if len(line) != 2:
            raise RuntimeError('Expected paired image and GT paths in Test manifest: {}'.format(line))
        image, mask = [Path(x) for x in line]
        if image.parts[:2] != ('Test', 'Image') or mask.parts[:2] != ('Test', 'GT'):
            raise RuntimeError('Manifest contains a non-Test path: {}'.format(line))
        if image.stem != mask.stem or image.stem in seen:
            raise RuntimeError('Duplicate or mismatched Test entry: {}'.format(line))
        if image.name != im[image.stem].name or mask.name != gt[mask.stem].name:
            raise RuntimeError('Manifest entry disagrees with Test folder: {}'.format(line))
        seen.add(image.stem)
    if seen != im.keys():
        raise RuntimeError('Test manifest coverage does not match Test/Image')
    print('PASS: ORSI-4199 official Test split: {} paired images'.format(expected), flush=True)
    return str(root), str(split_file)


def scalar(v):
    return float(np.asarray(v).item())


def result_sod(meters):
    return {
        's_alpha': scalar(meters['s'].get_results()['sm']),
        'max_f_beta': float(np.max(meters['f'].get_results()['fm']['curve'])),
        'e_phi_max': float(np.max(meters['e'].get_results()['em']['curve'])),
        'mae': scalar(meters['mae'].get_results()['mae']),
    }


@torch.no_grad()
def evaluate(model, loader, enabled, expected, phase):
    model.eval()
    model.enabled = enabled
    meters = {'s': Smeasure(), 'f': Fmeasure(), 'e': Emeasure(), 'mae': MAE()}
    intersection = np.zeros(2, dtype=np.float64)
    union = np.zeros(2, dtype=np.float64)
    count = 0

    for image, target in loader:
        image = image.cuda(non_blocking=True)
        target = target.cuda(non_blocking=True).long()
        if target.ndim == 4 and target.shape[1] == 1:
            target = target[:, 0]
        if target.ndim != 3:
            raise RuntimeError('Invalid mask shape: {}'.format(tuple(target.shape)))
        if not bool(torch.isin(torch.unique(target), torch.tensor([0, 1], device=target.device)).all()):
            raise RuntimeError('Test GT is not 0/1 after in-memory binarization')

        logits = model(image)['pred']
        logits = F.interpolate(logits, size=target.shape[-2:], mode='bilinear', align_corners=True)
        hard = logits.argmax(dim=1)
        prob_fg = logits.softmax(dim=1)[:, 1]

        for cls in (0, 1):
            p = hard == cls
            g = target == cls
            intersection[cls] += (p & g).sum().item()
            union[cls] += (p | g).sum().item()

        for k in range(image.shape[0]):
            pred_u8 = (prob_fg[k].detach().float().clamp(0, 1).cpu().numpy() * 255).round().astype(np.uint8)
            gt_u8 = (target[k].detach().cpu().numpy().astype(np.uint8) * 255)
            for meter in meters.values():
                meter.step(pred=pred_u8, gt=gt_u8)
            count += 1
        if count % 200 == 0 or count == expected:
            print('{}: {}/{}'.format(phase, count, expected), flush=True)

    if count != expected:
        raise RuntimeError('{} evaluated {} samples instead of {}'.format(phase, count, expected))
    if (union == 0).any():
        raise RuntimeError('Zero class-union encountered; check GT and predictions')
    iou = intersection / union
    out = {
        'num_images': count,
        'bg_iou': float(iou[0]),
        'fg_iou': float(iou[1]),
        'miou': float(iou.mean()),
        'intersections': intersection.astype(np.int64).tolist(),
        'unions': union.astype(np.int64).tolist(),
    }
    out.update(result_sod(meters))
    return out


def display(tag, r):
    print('{} | N={} | BG IoU={:.4f}% FG IoU={:.4f}% mIoU={:.4f}% | '
          'Sα={:.6f} maxFβ={:.6f} Eφmax={:.6f} MAE={:.6f}'.format(
          tag, r['num_images'], 100*r['bg_iou'], 100*r['fg_iou'],
          100*r['miou'], r['s_alpha'], r['max_f_beta'], r['e_phi_max'], r['mae']), flush=True)


def save_csv(path, off, on, delta):
    with open(path, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['Framework', 'Method', 'IoU_bg(%)', 'IoU_fg(%)', 'mIoU(%)',
                    'S_alpha', 'maxF_beta', 'E_phi_max', 'MAE'])
        for method, obj in [('Baseline', off), ('+ PFD v6', on), ('Delta', delta)]:
            w.writerow(['U2PL', method] + [
                '{:.6f}'.format(obj[key]*100 if key in ('bg_iou','fg_iou','miou') else obj[key])
                for key in KEYS
            ])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', default='experiments/orsi4199/config.yaml')
    ap.add_argument('--host-checkpoint', default='experiments/orsi4199/baseline/checkpoints/ckpt_best.pth')
    ap.add_argument('--pfd-checkpoint', default='experiments/orsi4199/pfd_v6/best_pfd.pth')
    ap.add_argument('--dataset-root', default='../UniMatch-main/dataset/ORSI-4199')
    ap.add_argument('--test-list', default='../ORSI4199_training/splits/test.txt')
    ap.add_argument('--output', default='experiments/orsi4199/pfd_v6/test2199')
    ap.add_argument('--expected-images', type=int, default=2199)
    ap.add_argument('--seed', type=int, default=42)
    args = ap.parse_args()

    if int(os.environ.get('WORLD_SIZE', '1')) != 1:
        raise RuntimeError('Use torchrun --nproc_per_node=1; exactly one GPU required')
    torch.cuda.set_device(int(os.environ.get('LOCAL_RANK', '0')))
    dist.init_process_group('nccl', init_method='env://')
    model = None
    try:
        set_random_seed(args.seed)
        root, test_list = validate_split(args.dataset_root, args.test_list, args.expected_images)
        if not Path(args.host_checkpoint).is_file() or not Path(args.pfd_checkpoint).is_file():
            raise RuntimeError('Missing ORSI host or PFD checkpoint')
        model, cfg = build_u2pl_pfd(args.config, args.host_checkpoint)
        if cfg['net']['num_classes'] != 2:
            raise RuntimeError('Expected 2-class U2PL')
        # Only replace validation dataset fields IN MEMORY. No filesystem writes to dataset or config.
        cfg_eval = copy.deepcopy(cfg)
        cfg_eval['dataset']['val']['data_root'] = root
        cfg_eval['dataset']['val']['data_list'] = test_list
        loader = build_orssd_val_loader(cfg_eval)
        if len(loader.dataset) != args.expected_images:
            raise RuntimeError('Test loader sample count mismatch: {}'.format(len(loader.dataset)))
        # The original baseline is the EMA teacher, with the adapter disabled.
        off = evaluate(model, loader, False, args.expected_images, 'PFD OFF')
        display('PFD OFF', off)

        ckpt = torch.load(args.pfd_checkpoint, map_location='cpu')
        if ckpt.get('host_key', 'teacher_state') != 'teacher_state':
            raise RuntimeError('PFD checkpoint is not associated with EMA teacher_state')
        if 'pfd_adapter' not in ckpt:
            raise RuntimeError('PFD checkpoint is missing full pfd_adapter state')
        source_host = ckpt.get('host_checkpoint')
        if source_host and Path(source_host).resolve() != Path(args.host_checkpoint).resolve():
            raise RuntimeError('PFD was trained using a DIFFERENT baseline: {} != {}'.format(
                source_host, args.host_checkpoint))
        model.load_adapter_state_dict(ckpt['pfd_adapter'])
        print('PFD checkpoint loaded: epoch={} selected val_mIoU={:.4f}%'.format(
            ckpt.get('epoch'), 100*float(ckpt.get('val_miou', float('nan')))), flush=True)
        on = evaluate(model, loader, True, args.expected_images, 'PFD ON')
        display('PFD ON ', on)
        delta = {k: on[k] - off[k] for k in KEYS}
        print('DELTA | BG={:+.4f}pp FG={:+.4f}pp mIoU={:+.4f}pp | '
              'Sα={:+.6f} maxFβ={:+.6f} Eφmax={:+.6f} MAE={:+.6f}'.format(
                100*delta['bg_iou'], 100*delta['fg_iou'], 100*delta['miou'],
                delta['s_alpha'], delta['max_f_beta'], delta['e_phi_max'], delta['mae']), flush=True)

        target = Path(args.output)
        target.mkdir(parents=True, exist_ok=True)
        result = {
            'dataset': 'ORSI-4199', 'split': 'Test', 'source_images': args.expected_images,
            'model': 'U2PL EMA Teacher + PFD v6',
            'config': vars(args), 'checkpoint_epoch': ckpt.get('epoch'),
            'checkpoint_val_miou': ckpt.get('val_miou'),
            'off': off, 'on': on, 'delta': delta,
            'host_sha256': sha256(args.host_checkpoint),
            'pfd_sha256': sha256(args.pfd_checkpoint),
        }
        (target / 'metrics.json').write_text(json.dumps(result, indent=2, ensure_ascii=False) + '\n')
        save_csv(target / 'table.csv', off, on, delta)
        print('Saved:', target / 'metrics.json', target / 'table.csv', flush=True)
    finally:
        if model is not None:
            model.close()
        # Keep process group initialized if exception propagates, avoiding masking original traceback.
        import sys
        if sys.exc_info()[0] is None and dist.is_initialized():
            dist.destroy_process_group()


if __name__ == '__main__':
    main()
