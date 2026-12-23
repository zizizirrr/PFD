"""Paired ORSSD Test 200 evaluation for frozen ST++ Stage-6 and Full PFD v6.

Use the exact same input, softmax foreground map, py_sod_metrics and pooled
confusion-matrix calculations for the baseline and refined variants.
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch

from dataset.semi_stpp_orssd import SemiDataset
from stpp_pfd_adapter import STPPFrozenHost
from model.pfd import PFD
from py_sod_metrics import Smeasure, Fmeasure, Emeasure, MAE


class Scores:
    def __init__(self):
        self.sm = Smeasure()
        self.fm = Fmeasure()
        self.em = Emeasure()
        self.mae = MAE()
        self.hist = np.zeros((2, 2), dtype=np.int64)
        self.count = 0

    def add(self, logits, masks):
        assert logits.shape[0] == 1 and logits.shape[1] == 2
        gt = masks.numpy().astype(np.uint8)
        assert set(np.unique(gt)).issubset({0, 1})
        assert logits.shape[-2:] == gt.shape
        prob = logits.softmax(dim=1)[0, 1].detach().cpu().numpy()
        assert np.isfinite(prob).all()
        predicted = logits.argmax(dim=1)[0].detach().cpu().numpy().astype(np.uint8)
        saliency = np.clip(np.rint(prob * 255), 0, 255).astype(np.uint8)
        gt_255 = gt * 255
        self.sm.step(saliency, gt_255)
        self.fm.step(saliency, gt_255)
        self.em.step(saliency, gt_255)
        self.mae.step(saliency, gt_255)
        self.hist += np.bincount((2 * gt.astype(np.int64) + predicted).ravel(),
                                 minlength=4).reshape(2, 2)
        self.count += 1

    def results(self):
        assert self.count == 200, self.count
        hist = self.hist.astype(np.float64)
        intersection = np.diag(hist)
        union = hist.sum(axis=0) + hist.sum(axis=1) - intersection
        assert np.all(union > 0)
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
    parser.add_argument('--baseline', required=True)
    parser.add_argument('--pfd', required=True)
    parser.add_argument('--split', required=True)
    parser.add_argument('--data-root', required=True)
    parser.add_argument('--output-dir', required=True)
    parser.add_argument('--baseline-metrics', default=None)
    args = parser.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    dataset = SemiDataset('orssd', args.data_root, 'val', None, val_id_path=args.split)
    assert len(dataset) == 200, len(dataset)

    host = STPPFrozenHost(args.baseline, backbone='resnet101', nclass=2).to(device).eval()
    assert not any(param.requires_grad for param in host.parameters())
    checkpoint = torch.load(args.pfd, map_location='cpu')
    assert 'pfd' in checkpoint and 'val_miou' in checkpoint
    pfd = PFD(channels=256, num_classes=2, num_prototypes=4, alpha=0.3).to(device)
    pfd.load_state_dict(checkpoint['pfd'], strict=True)
    pfd.eval()
    print('Loaded PFD epoch (zero-based):', checkpoint.get('epoch'), flush=True)
    print('Selected Val mIoU:', checkpoint['val_miou'], flush=True)
    if 'baseline_path' in checkpoint:
        trained_host = Path(checkpoint['baseline_path']).resolve()
        evaluating_host = Path(args.baseline).resolve()
        assert trained_host == evaluating_host, (trained_host, evaluating_host)

    baseline_scores = Scores()
    refined_scores = Scores()
    max_parity_error = 0.0

    with torch.inference_mode():
        for index in range(len(dataset)):
            image, mask, _ = dataset[index]
            image = image.unsqueeze(0).to(device)
            logits_native = host(image)
            features = host.extract_features(image)
            assert features.shape[1] == 256
            logits_reconstructed = host.classify(features, mask.shape[-2:])
            assert logits_native.shape == logits_reconstructed.shape
            error = (logits_native - logits_reconstructed).abs().max().item()
            max_parity_error = max(max_parity_error, error)
            if error > 1e-5:
                raise AssertionError('Baseline logits parity failed at image {}: {}'.format(index, error))

            refined = pfd.refine(features, classifier=host.classifier)
            logits_refined = host.classify(refined, mask.shape[-2:])
            baseline_scores.add(logits_native, mask)
            refined_scores.add(logits_refined, mask)
            if (index + 1) % 20 == 0:
                print('TEST {}/200 | max baseline parity error {:.10f}'.format(
                    index + 1, max_parity_error), flush=True)

    baseline = baseline_scores.results()
    enhanced = refined_scores.results()
    print('Baseline native logits max error: {:.10f}'.format(max_parity_error))

    if args.baseline_metrics is not None:
        with open(args.baseline_metrics, newline='') as f:
            previous = next(csv.DictReader(f))
        for key in ('S_alpha', 'maxF_beta', 'E_phi_max', 'MAE', 'BG_IoU', 'FG_IoU', 'mIoU'):
            difference = abs(float(previous[key]) - baseline[key])
            print('Baseline metric parity {}: {:.12f}'.format(key, difference))
            assert difference < 1e-7, 'Baseline metric parity failed: {}: {}'.format(key, difference)

    folder = Path(args.output_dir)
    folder.mkdir(parents=True, exist_ok=True)
    fields = ['Method', 'Images', 'S_alpha', 'maxF_beta', 'E_phi_max', 'MAE',
              'BG_IoU', 'FG_IoU', 'mIoU']
    with (folder / 'test_metrics.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for method, result in (('ST++', baseline), ('ST++ + Full PFD v6', enhanced)):
            writer.writerow({key: method if key == 'Method' else result[key]
                             for key in fields})

    with (folder / 'test_metrics.json').open('w') as f:
        json.dump({'baseline_checkpoint': args.baseline, 'pfd_checkpoint': args.pfd,
                   'test_split': args.split, 'max_logits_parity_error': max_parity_error,
                   'baseline': baseline, 'pfd_v6': enhanced}, f, indent=2)

    lines = ['ST++ Stage6 vs ST++ Stage6 + Full PFD v6 | ORSSD Test 200']
    for key in ('S_alpha', 'maxF_beta', 'E_phi_max', 'MAE', 'BG_IoU', 'FG_IoU', 'mIoU'):
        lines.append('{}: Baseline={:.8f} PFD_v6={:.8f} Delta={:+.8f}'.format(
            key, baseline[key], enhanced[key], enhanced[key] - baseline[key]))
    lines.append('Baseline native logits max error: {:.10f}'.format(max_parity_error))
    comparison = '\n'.join(lines) + '\n'
    (folder / 'test_comparison.txt').write_text(comparison)
    print('\n' + comparison, flush=True)


if __name__ == '__main__':
    main()
