"""ORSI-4199 ST++ Stage6 frozen-host PFD OFF/ON evaluator.
Uses the same ORSI4199_eval_package/orsi_common.py metrics as previous frameworks.
Run from ST-PlusPlus-master with PYTHONPATH pointing at ORSI4199_eval_package.
"""
import argparse
from pathlib import Path

import torch

from stpp_pfd_adapter_orsi4199 import STPPFrozenHost
from model.pfd import PFD
from orsi_common import ORSITest, Scores, save_result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', required=True)
    ap.add_argument('--baseline', required=True)
    ap.add_argument('--pfd', required=True)
    ap.add_argument('--output', required=True)
    ap.add_argument('--expected', type=int, default=2199)
    args = ap.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError('CUDA GPU required for evaluation')
    for path in (args.baseline, args.pfd):
        if not Path(path).is_file():
            raise FileNotFoundError(path)

    checkpoint = torch.load(args.pfd, map_location='cpu')
    source = checkpoint.get('baseline_path')
    if not source:
        raise ValueError('PFD checkpoint missing baseline_path')
    if Path(source).resolve() != Path(args.baseline).resolve():
        raise ValueError('PFD host mismatch: trained on {!r}, evaluating {!r}'.format(source, args.baseline))

    device = torch.device('cuda')
    host = STPPFrozenHost(args.baseline, backbone='resnet101', nclass=2).to(device).eval()
    host.requires_grad_(False)
    pfd = PFD(channels=256, num_classes=2, num_prototypes=4, alpha=0.3).to(device)
    pfd.load_state_dict(checkpoint['pfd'], strict=True)
    pfd.eval().requires_grad_(False)

    dataset = ORSITest(args.root, expected=args.expected)
    off, on = Scores(), Scores()
    parity = 0.0
    max_logit_difference = 0.0
    logit_abs_sum = 0.0
    logit_elements = 0
    changed_pixels = 0
    total_pixels = 0
    print('[CHECKPOINT] baseline:', str(Path(args.baseline).resolve()), flush=True)
    print('[CHECKPOINT] PFD:', str(Path(args.pfd).resolve()), flush=True)
    print('[CHECKPOINT] PFD epoch:', checkpoint.get('epoch'), flush=True)
    print('[DATASET] Test images:', len(dataset), flush=True)

    with torch.inference_mode():
        for i in range(len(dataset)):
            image, mask, _ = dataset[i]
            image = image.unsqueeze(0).to(device)
            native = host(image)
            features = host.extract_features(image)
            reconstructed = host.classify(features, mask.shape)
            if native.shape != reconstructed.shape:
                raise RuntimeError('Native logits shape mismatch at image {}'.format(i))
            error = float((native - reconstructed).abs().max().item())
            parity = max(parity, error)
            if error > 1e-5:
                raise RuntimeError('Native parity failed at image {}: {}'.format(i, error))

            refined_features = pfd.refine(features, classifier=host.classifier)
            enhanced_logits = host.classify(refined_features, mask.shape)
            off.add(native, mask)
            on.add(enhanced_logits, mask)

            diff = (native - enhanced_logits).abs()
            max_logit_difference = max(max_logit_difference, diff.max().item())
            logit_abs_sum += diff.sum().item()
            logit_elements += diff.numel()
            changed_pixels += (native.argmax(1) != enhanced_logits.argmax(1)).sum().item()
            total_pixels += mask.numel()
            if (i + 1) % 100 == 0:
                print('[ST++] {}/{}'.format(i + 1, len(dataset)), flush=True)

    print('Native parity max error', parity, flush=True)
    print('OFF/ON mean abs logits diff {:.12g}'.format(logit_abs_sum / logit_elements), flush=True)
    print('OFF/ON max abs logits diff {:.12g}'.format(max_logit_difference), flush=True)
    print('OFF/ON changed pixel ratio {:.12%}'.format(changed_pixels / total_pixels), flush=True)
    save_result(args.output, 'ST++', off, on, {'baseline': args.baseline, 'pfd': args.pfd}, args.expected)


if __name__ == '__main__':
    main()
