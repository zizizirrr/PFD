#!/usr/bin/env python3
"""Paired UniMatchV2-Small Student baseline vs Full PFD v6 on fixed ORSSD Test 200.

Run from UniMatch-V2-main. Reuses the original model/pfd.py and adapter.
SOD metric protocol is identical to UniMatch eval_baseline_new_orssd.py.
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import yaml
from py_sod_metrics import Smeasure, Fmeasure, Emeasure, MAE

from dataset.semi_orssd import SemiDataset
from model.pfd import PFD
from unimatchv2_pfd_adapter import FrozenUniMatchV2


class Measures:
    def __init__(self):
        self.sm = Smeasure()
        self.fm = Fmeasure()
        self.em = Emeasure()
        self.mae = MAE()
        self.hist = np.zeros((2, 2), dtype=np.int64)
        self.count = 0

    def add(self, logits, mask):
        assert logits.ndim == 4 and logits.shape[:2] == (1, 2)
        assert tuple(logits.shape[-2:]) == tuple(mask.shape)
        prob = logits.softmax(1)[0, 1].float().cpu().numpy()
        pred = logits.argmax(1)[0].cpu().numpy()
        gt = mask.numpy().astype(np.uint8)
        assert np.isfinite(prob).all() and set(np.unique(gt)).issubset({0, 1})
        pred_u8 = np.clip(np.rint(prob * 255.0), 0, 255).astype(np.uint8)
        gt_u8 = gt * 255
        self.sm.step(pred_u8, gt_u8)
        self.fm.step(pred_u8, gt_u8)
        self.em.step(pred_u8, gt_u8)
        self.mae.step(pred_u8, gt_u8)
        encoded = 2 * gt.astype(np.int64) + pred.astype(np.int64)
        self.hist += np.bincount(encoded.reshape(-1), minlength=4).reshape(2, 2)
        self.count += 1

    def summary(self):
        h = self.hist.astype(np.float64)
        intersection = np.diag(h)
        union = h.sum(0) + h.sum(1) - intersection
        assert (union > 0).all()
        iou = intersection / union
        return {
            'Images': self.count,
            'S_alpha': float(self.sm.get_results()['sm']),
            'maxF_beta': float(self.fm.get_results()['fm']['curve'].max()),
            'E_phi_max': float(self.em.get_results()['em']['curve'].max()),
            'MAE': float(self.mae.get_results()['mae']),
            'BG_IoU': float(iou[0]),
            'FG_IoU': float(iou[1]),
            'mIoU': float(iou.mean()),
            'confusion_matrix': self.hist.tolist(),
        }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', default='configs/orssd.yaml')
    parser.add_argument('--baseline', default='exp/cross_framework/UniMatchV2/baseline/best.pth')
    parser.add_argument('--pfd', default='exp/cross_framework/UniMatchV2/pfd_v6/best_pfd.pth')
    parser.add_argument('--split', default='../UniMatch-main/splits/orssd_pre_split/test.txt')
    parser.add_argument('--baseline-metrics', default='exp/cross_framework/UniMatchV2/evaluation/test_metrics.csv')
    parser.add_argument('--output-dir', default='exp/cross_framework/UniMatchV2/pfd_v6/evaluation')
    args = parser.parse_args()

    assert torch.cuda.is_available(), 'CUDA GPU is needed'
    cfg = yaml.safe_load(Path(args.config).read_text())
    assert cfg['dataset'] == 'orssd' and cfg['nclass'] == 2 and cfg['backbone'] == 'dinov2_small'
    assert Path(args.baseline).is_file() and Path(args.pfd).is_file()
    device = torch.device('cuda:0')
    host = FrozenUniMatchV2(args.baseline).to(device).eval()
    assert not any(p.requires_grad for p in host.parameters()), 'Host not frozen'

    ckpt = torch.load(args.pfd, map_location='cpu')
    assert 'pfd' in ckpt
    if 'baseline_path' in ckpt:
        assert Path(ckpt['baseline_path']).name == Path(args.baseline).name, 'PFD checkpoint baseline mismatch'
    if 'config' in ckpt:
        assert ckpt['config']['nclass'] == 2
    pfd = PFD(channels=256, num_classes=2, num_prototypes=4, alpha=0.3).to(device)
    pfd.load_state_dict(ckpt['pfd'], strict=True)
    pfd.eval()
    for param in pfd.parameters():
        param.requires_grad_(False)
    print('[LOAD] Baseline:', Path(args.baseline).resolve(), flush=True)
    print('[LOAD] PFD:', Path(args.pfd).resolve(), flush=True)
    print('[LOAD] PFD best epoch (1-based):', ckpt.get('epoch', -1) + 1, flush=True)
    print('[LOAD] PFD best Val mIoU:', ckpt.get('val_miou'), flush=True)
    print('[LOAD] PFD state tensors:', len(ckpt['pfd']), flush=True)

    ds = SemiDataset(cfg['dataset'], cfg['data_root'], 'test', id_path=args.split)
    assert len(ds) == 200
    scores = {'Baseline': Measures(), 'PFD_v6': Measures()}
    max_parity_error = 0.0
    gt_total = np.zeros(2, dtype=np.int64)

    # PFD.refine classifier sees the 256-channel representation. Its result must
    # stay at the native DPT feature resolution; resize logits to padded input
    # before cropping just like the original UniMatchV2 Test 200 evaluation.
    def classifier(f256):
        return host.host.head.scratch.output_conv(host.from_pfd(f256))

    with torch.inference_mode():
        for i in range(len(ds)):
            image, mask, _ = ds[i]
            assert set(torch.unique(mask).tolist()).issubset({0, 1})
            gt_total += np.bincount(mask.long().numpy().ravel(), minlength=2)
            image = image.unsqueeze(0).to(device)
            h, w = image.shape[-2:]
            padded = F.pad(image, (0, (-w) % 14, 0, (-h) % 14))

            f64 = host.extract_features(padded)
            f256 = host.to_pfd(f64)
            assert f64.shape[1] == 64 and f256.shape[1] == 256
            baseline_logits = classifier(f256)
            native_logits = host(padded)
            baseline_logits = F.interpolate(
                baseline_logits, size=padded.shape[-2:], mode='bilinear', align_corners=True)
            if native_logits.shape[-2:] != padded.shape[-2:]:
                native_logits = F.interpolate(
                    native_logits, size=padded.shape[-2:], mode='bilinear', align_corners=True)
            parity = (baseline_logits - native_logits).abs().max().item()
            max_parity_error = max(max_parity_error, parity)
            assert parity < 1e-5, f'Baseline parity failed at {i}: {parity}'

            refined = pfd.refine(f256, classifier=classifier)
            assert refined.shape == f256.shape
            refined_logits = classifier(refined)
            refined_logits = F.interpolate(
                refined_logits, size=padded.shape[-2:], mode='bilinear', align_corners=True)

            scores['Baseline'].add(baseline_logits[:, :, :h, :w], mask)
            scores['PFD_v6'].add(refined_logits[:, :, :h, :w], mask)
            if (i + 1) % 20 == 0:
                print(f'[TEST] {i+1}/200 processed', flush=True)

    assert gt_total.tolist() == [38441270, 3959699], f'Unexpected GT totals: {gt_total}'
    assert all(s.count == 200 for s in scores.values())
    results = {name: m.summary() for name, m in scores.items()}
    reference = Path(args.baseline_metrics)
    keys = ['S_alpha', 'maxF_beta', 'E_phi_max', 'MAE', 'BG_IoU', 'FG_IoU', 'mIoU']
    if reference.is_file():
        with reference.open(newline='') as f:
            rows = [r for r in csv.DictReader(f) if r['Method'] == 'Student']
        assert len(rows) == 1, 'Baseline reference must have one Student row'
        for k in keys:
            diff = abs(float(rows[0][k]) - results['Baseline'][k])
            assert diff < 1e-6, f'Baseline metric parity failed: {k}, error={diff}'
        print('[PARITY] Test 200 Student metrics reproduce prior evaluation', flush=True)
    else:
        print('[WARNING] Reference CSV missing; native-logits parity was checked', flush=True)

    delta = {k: results['PFD_v6'][k] - results['Baseline'][k] for k in keys}
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    report = {
        'Images': 200,
        'baseline_checkpoint': str(Path(args.baseline).resolve()),
        'baseline_field': 'model',
        'pfd_checkpoint': str(Path(args.pfd).resolve()),
        'split': str(Path(args.split).resolve()),
        'pfd_best_epoch_1based': ckpt.get('epoch', -1) + 1,
        'pfd_val_mIoU': ckpt.get('val_miou'),
        'baseline_max_native_logits_error': max_parity_error,
        'GT_BG_pixels': int(gt_total[0]),
        'GT_FG_pixels': int(gt_total[1]),
        'Baseline': results['Baseline'],
        'PFD_v6': results['PFD_v6'],
        'Delta_PFD_minus_Baseline': delta,
    }
    (output / 'test_comparison.json').write_text(json.dumps(report, indent=2) + '\n')
    lines = ['UniMatchV2 Student vs UniMatchV2 Student + Full PFD v6 | ORSSD Test 200']
    for k in keys:
        lines.append(f'{k}: Baseline={results["Baseline"][k]:.8f} '
                     f'PFD_v6={results["PFD_v6"][k]:.8f} Delta={delta[k]:+.8f}')
    lines.append(f'Baseline native logits max error: {max_parity_error:.10f}')
    (output / 'test_comparison.txt').write_text('\n'.join(lines) + '\n')
    with (output / 'test_comparison.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=['Method', 'Images'] + keys)
        writer.writeheader()
        for name in ['Baseline', 'PFD_v6']:
            writer.writerow({'Method': name, **{k: results[name][k] for k in ['Images'] + keys}})
    print('\n' + '\n'.join(lines), flush=True)
    print('[SAVED]', output.resolve(), flush=True)


if __name__ == '__main__':
    main()
