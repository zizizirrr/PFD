"""Paired CorrMatch baseline vs Full PFD v6 evaluation on fixed ORSSD Test 200.
Run from the CorrMatch repository root, using the original CorrMatch modules.
SOD metric protocol matches UniMatch eval_baseline_new_orssd.py.
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader
from py_sod_metrics import Smeasure, Fmeasure, Emeasure, MAE

from dataset.semi_new_orssd import SemiDataset
from corrmatch_pfd_adapter import FrozenCorrMatch
from model.pfd import PFD


class SODMetrics:
    def __init__(self):
        self.sm = Smeasure()
        self.fm = Fmeasure()
        self.em = Emeasure()
        self.mae = MAE()
        self.count = 0

    def update(self, prob, mask):
        pred = np.clip(np.rint(prob * 255.0), 0, 255).astype(np.uint8)
        gt = (mask > 0).astype(np.uint8) * 255
        assert pred.shape == gt.shape
        assert np.isfinite(prob).all()
        self.sm.step(pred, gt)
        self.fm.step(pred, gt)
        self.em.step(pred, gt)
        self.mae.step(pred, gt)
        self.count += 1

    def results(self):
        return {
            'S_alpha': float(self.sm.get_results()['sm']),
            'maxF_beta': float(self.fm.get_results()['fm']['curve'].max()),
            'E_phi_max': float(self.em.get_results()['em']['curve'].max()),
            'MAE': float(self.mae.get_results()['mae']),
        }


def score_logits(logits, gt, metrics, hist):
    assert logits.shape[0] == 1 and logits.shape[1] == 2
    assert tuple(logits.shape[-2:]) == tuple(gt.shape)
    prob = logits.softmax(1)[0, 1].float().cpu().numpy()
    pred = logits.argmax(dim=1)[0].long().cpu()
    encoded = gt.reshape(-1) * 2 + pred.reshape(-1)
    hist += torch.bincount(encoded, minlength=4).reshape(2, 2)
    metrics.update(prob, gt.numpy())


def summarize(metric, hist):
    h = hist.double()
    intersection = h.diag()
    union = h.sum(0) + h.sum(1) - intersection
    iou = intersection / union.clamp(min=1)
    bg, fg = iou.tolist()
    res = metric.results()
    res.update({
        'Images': metric.count,
        'BG_IoU': bg,
        'FG_IoU': fg,
        'mIoU': (bg + fg) / 2,
        'confusion_matrix': hist.tolist(),
    })
    return res


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--config', default='configs/orssd.yaml')
    p.add_argument('--baseline', default='exp/cross_framework/CorrMatch/baseline/resnet101_89.831.pth')
    p.add_argument('--pfd', default='exp/cross_framework/CorrMatch/pfd_v6/best_pfd.pth')
    p.add_argument('--split', default='../UniMatch-main/splits/orssd_pre_split/test.txt')
    p.add_argument('--baseline-metrics', default='exp/cross_framework/CorrMatch/evaluation/test_metrics.json')
    p.add_argument('--output-dir', default='exp/cross_framework/CorrMatch/pfd_v6/evaluation')
    args = p.parse_args()

    assert torch.cuda.is_available(), 'CUDA GPU required'
    cfg = yaml.safe_load(Path(args.config).read_text())
    assert cfg['nclass'] == 2
    device = torch.device('cuda:0')

    # Strict checkpoint load and full freezing are enforced in the adapter.
    host = FrozenCorrMatch(cfg, args.baseline).to(device).eval()
    assert not any(p.requires_grad for p in host.parameters())

    checkpoint = torch.load(args.pfd, map_location='cpu')
    assert 'pfd' in checkpoint
    if 'baseline_path' in checkpoint:
        source_baseline = Path(checkpoint['baseline_path'])
        chosen_baseline = Path(args.baseline)
        assert source_baseline.name == chosen_baseline.name, (
            'PFD trained on a different baseline: {}'.format(source_baseline))
    if 'config' in checkpoint:
        assert checkpoint['config']['nclass'] == 2
    pfd = PFD(channels=256, num_classes=2, num_prototypes=4, alpha=0.3).to(device)
    pfd.load_state_dict(checkpoint['pfd'], strict=True)
    pfd.eval()
    for param in pfd.parameters():
        param.requires_grad_(False)
    print('[LOAD] Baseline:', Path(args.baseline).resolve(), flush=True)
    print('[LOAD] PFD:', Path(args.pfd).resolve(), flush=True)
    print('[LOAD] PFD epoch (1-based):', checkpoint.get('epoch', -1) + 1, flush=True)
    print('[LOAD] PFD best Val mIoU:', checkpoint.get('val_miou'), flush=True)
    print('[LOAD] 53 tensors expected; got:', len(checkpoint['pfd']), flush=True)

    # Val mode with explicit TEST split ensures no random test-time augmentation.
    ds = SemiDataset(cfg['dataset'], cfg['data_root'], 'val', id_path=args.split)
    assert len(ds) == 200, 'Expected Test 200, got {}'.format(len(ds))
    loader = DataLoader(ds, batch_size=1, shuffle=False, num_workers=2, pin_memory=True)
    metric = {'Baseline': SODMetrics(), 'PFD_v6': SODMetrics()}
    hist = {k: torch.zeros(2, 2, dtype=torch.int64) for k in metric}
    label_totals = torch.zeros(2, dtype=torch.int64)
    parity_max = 0.0

    with torch.inference_mode():
        for i, (img, mask, _, _) in enumerate(loader):
            gt = mask[0].long().cpu()
            unique = torch.unique(gt)
            assert bool(torch.all((unique == 0) | (unique == 1))), 'Invalid GT {}'.format(unique.tolist())
            label_totals += torch.bincount(gt.flatten(), minlength=2)
            img = img.to(device, non_blocking=True)
            feats = host.extract_features(img)
            assert feats.shape[1] == 256
            baseline_logits = host.classify(feats, gt.shape)

            # Ensure the feature->classifier adapter reproduces CorrMatch native inference.
            native_logits = host(img)
            diff = (native_logits - baseline_logits).abs().max().item()
            parity_max = max(parity_max, diff)
            if diff > 1e-5:
                raise AssertionError('Baseline parity failure at image {}: {}'.format(i, diff))

            refined_features = pfd.refine(feats, classifier=host.classifier)
            assert refined_features.shape == feats.shape
            refined_logits = host.classify(refined_features, gt.shape)
            score_logits(baseline_logits, gt, metric['Baseline'], hist['Baseline'])
            score_logits(refined_logits, gt, metric['PFD_v6'], hist['PFD_v6'])
            if (i + 1) % 20 == 0:
                print('[TEST] {}/200 processed'.format(i + 1), flush=True)

    assert all(m.count == 200 for m in metric.values())
    assert label_totals.tolist() == [38441270, 3959699], (
        'Test split pixels disagree with previously validated ORSSD Test 200: {}'.format(label_totals.tolist()))
    result = {name: summarize(metric[name], hist[name]) for name in metric}
    base_reference = Path(args.baseline_metrics)
    if base_reference.is_file():
        reference = json.loads(base_reference.read_text())
        for key in ['S_alpha', 'maxF_beta', 'E_phi_max', 'MAE', 'BG_IoU', 'FG_IoU', 'mIoU']:
            delta = abs(result['Baseline'][key] - reference[key])
            assert delta < 1e-6, ('Baseline metric parity failed', key, delta)
        print('[PARITY] Matches previously recorded baseline Test 200 metrics', flush=True)
    else:
        print('[WARNING] No baseline reference JSON found; native logits parity still enforced', flush=True)

    keys = ['S_alpha', 'maxF_beta', 'E_phi_max', 'MAE', 'BG_IoU', 'FG_IoU', 'mIoU']
    delta = {k: result['PFD_v6'][k] - result['Baseline'][k] for k in keys}
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    report = {
        'Images': 200,
        'GT_BG_pixels': int(label_totals[0]),
        'GT_FG_pixels': int(label_totals[1]),
        'baseline_checkpoint': str(Path(args.baseline).resolve()),
        'pfd_checkpoint': str(Path(args.pfd).resolve()),
        'split': str(Path(args.split).resolve()),
        'PFD_best_epoch_1based': checkpoint.get('epoch', -1) + 1,
        'PFD_best_val_mIoU': checkpoint.get('val_miou'),
        'max_native_baseline_parity_error': parity_max,
        'Baseline': result['Baseline'],
        'PFD_v6': result['PFD_v6'],
        'Delta_PFD_minus_Baseline': delta,
    }
    (out / 'test_comparison.json').write_text(json.dumps(report, indent=2) + '\n')
    lines = ['CorrMatch vs CorrMatch + Full PFD v6 | ORSSD Test 200']
    for k in keys:
        lines.append('{}: Baseline={:.8f} PFD_v6={:.8f} Delta={:+.8f}'.format(
            k, result['Baseline'][k], result['PFD_v6'][k], delta[k]))
    lines.append('Baseline parity max error: {:.10f}'.format(parity_max))
    (out / 'test_comparison.txt').write_text('\n'.join(lines) + '\n')
    with (out / 'test_comparison.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=['Method', 'Images'] + keys)
        writer.writeheader()
        for name in ['Baseline', 'PFD_v6']:
            writer.writerow({'Method': name, 'Images': 200, **{k: result[name][k] for k in keys}})
    print('\n' + '\n'.join(lines), flush=True)
    print('[SAVED]', out.resolve(), flush=True)


if __name__ == '__main__':
    main()
