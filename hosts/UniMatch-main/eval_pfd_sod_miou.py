import csv
import inspect
import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import yaml
from torch.utils.data import DataLoader

from py_sod_metrics import Smeasure, Fmeasure, Emeasure, MAE

from dataset.semi import SemiDataset
from model.semseg.deeplabv3plus import DeepLabV3Plus
from model.pfd import PFD


def load_baseline(cfg, path, device):
    model = DeepLabV3Plus(cfg)
    ckpt = torch.load(path, map_location='cpu')
    state = {
        k[7:] if k.startswith('module.') else k: v
        for k, v in ckpt['model'].items()
    }
    model.load_state_dict(state, strict=True)
    model.to(device).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model


def create_old_pfd(cfg):
    # Match the original PFD constructor by parameter name.
    signature = inspect.signature(PFD)
    values = {
        'channels': 256,
        'feat_ch': 256,
        'feature_dim': 256,
        'num_classes': cfg['nclass'],
        'nclass': cfg['nclass'],
        'num_prototypes': 4,
        'prototypes': 4,
        'prototypes_per_class': 4
    }
    kwargs = {
        name: values[name]
        for name in signature.parameters
        if name in values
    }
    return PFD(**kwargs)


def load_pfd(name, path, cfg, device):
    if name in ('v5', 'v6'):
        model = create_old_pfd(cfg)
    elif name == 'v7':
        raise ValueError('Only v6 is provided')
    elif name == 'v8':
        raise ValueError('Only v6 is provided')
    else:
        raise ValueError(name)

    ckpt = torch.load(path, map_location='cpu')
    if 'pfd' not in ckpt:
        raise KeyError(
            '{}: checkpoint has no pfd key'.format(path)
        )
    state = {
        k[7:] if k.startswith('module.') else k: v
        for k, v in ckpt['pfd'].items()
    }
    model.load_state_dict(state, strict=True)
    model.to(device).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model


def predict_refined(name, pfd, source, classifier, index):
    if name in ('v5', 'v6'):
        sig = inspect.signature(pfd.refine)
        if 'classifier' in sig.parameters:
            return pfd.refine(
                source, classifier=classifier
            )
        return pfd.refine(source)

    if name == 'v7':
        # Reproduce the fixed-noise validation path.
        generator = torch.Generator(device='cpu')
        generator.manual_seed(10000 + index)
        noise = torch.randn(
            source.shape,
            generator=generator,
            dtype=torch.float32
        ).to(source.device, dtype=source.dtype)
        refined, _ = pfd(source, noise=noise)
        return refined

    if name == 'v8':
        refined, _ = pfd(source)
        return refined

    raise ValueError(name)


class SODMetrics:
    def __init__(self):
        self.sm = Smeasure()
        self.fm = Fmeasure()
        self.em = Emeasure()
        self.mae = MAE()
        self.count = 0

    def update(self, prob, mask):
        # prob and mask are H x W numpy arrays.
        pred = np.clip(
            np.rint(prob * 255.0), 0, 255
        ).astype(np.uint8)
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
            'S_alpha': float(
                self.sm.get_results()['sm']
            ),
            'maxF_beta': float(
                self.fm.get_results()['fm']['curve'].max()
            ),
            'E_phi_max': float(
                self.em.get_results()['em']['curve'].max()
            ),
            'MAE': float(
                self.mae.get_results()['mae']
            )
        }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        '--config', default='configs/ORSSD.yaml'
    )
    parser.add_argument(
        '--baseline',
        default='exp/ORSSD_UniMatch_Baseline/best.pth'
    )
    parser.add_argument(
        '--v5',
        default='exp/ORSSD_PFD_TaskDriven_v5/best_pfd.pth'
    )
    parser.add_argument(
        '--v6',
        default='exp/ORSSD_PFD_Adaptive_v6/best_pfd.pth'
    )
    parser.add_argument(
        '--v7',
        default='exp/ORSSD_PFD_v7/best_pfd.pth'
    )
    parser.add_argument(
        '--v8',
        default='exp/ORSSD_PFD_v8/best_pfd.pth'
    )
    parser.add_argument(
        '--output', default='exp/ORSSD_PFD_SOD_comparison.csv'
    )
    parser.add_argument(
        '--split',
        default='splits/orssd/test.txt'
    )
    args = parser.parse_args()

    # Select the evaluation split without modifying SemiDataset.
    parser_split = args.split

    cfg = yaml.safe_load(open(args.config))
    torch.manual_seed(42)
    device = torch.device('cuda')

    baseline = load_baseline(
        cfg, args.baseline, device
    )

    paths = {
        'v6': args.v6
    }
    models = {}
    for name, path in paths.items():
        if not Path(path).is_file():
            raise FileNotFoundError(path)
        try:
            models[name] = load_pfd(
                name, path, cfg, device
            )
            print('Loaded:', name, path, flush=True)
        except (RuntimeError, TypeError, ValueError) as exc:
            print(
                'SKIPPED {}: incompatible architecture: {}'.format(
                    name, exc
                ), flush=True
            )

    valset = SemiDataset(
        cfg['dataset'],
        str(Path(cfg['data_root']).parent),
        'val'
    )
    valset.ids = Path(parser_split).read_text().splitlines()

    loader = DataLoader(
        valset, batch_size=1, shuffle=False,
        num_workers=1, pin_memory=True
    )

    assert len(valset) == 200, (
        'Expected 200 test images, got {}'.format(
            len(valset)
        )
    )

    names = ['Baseline'] + [
        name for name in ['v5', 'v6', 'v7', 'v8']
        if name in models
    ]
    metrics = {
        name: SODMetrics() for name in names
    }

    print('Test images:', len(valset), flush=True)

    hist = {
        name: torch.zeros((2, 2), dtype=torch.int64)
        for name in names
    }

    with torch.no_grad():
        for index, (image, mask, _) in enumerate(loader):
            image = image.to(device)
            source = baseline.extract_features(image)

            for name in names:
                if name == 'Baseline':
                    features = source
                else:
                    features = predict_refined(
                        name, models[name], source,
                        baseline.classifier, index
                    )

                logits = baseline.classifier(features)
                logits = F.interpolate(
                    logits,
                    size=mask.shape[-2:],
                    mode='bilinear',
                    align_corners=True
                )
                prob = logits.softmax(1)[0, 1]
                # Pooled IoU: accumulate pixel-level confusion matrix
                pred = logits.argmax(dim=1).squeeze(0).long().cpu()
                gt = mask.squeeze(0).long().cpu()

                assert pred.shape == gt.shape, (
                    "Prediction/GT shape mismatch"
                )

                valid = (gt >= 0) & (gt < 2)
                encoded = 2 * gt[valid] + pred[valid]

                hist[name] += torch.bincount(
                    encoded.reshape(-1), minlength=4
                ).reshape(2, 2)

                metrics[name].update(
                    prob.cpu().numpy(),
                    mask[0].numpy()
                )

            if (index + 1) % 10 == 0:
                print(
                    'Evaluated {}/{}'.format(
                        index + 1, len(valset)
                    ),
                    flush=True
                )

    rows = []
    for name in names:
        result = metrics[name].results()
        result['Method'] = name
        result['Images'] = metrics[name].count
        rows.append(result)

    Path(args.output).parent.mkdir(
        parents=True, exist_ok=True
    )

    columns = [
        'Method', 'Images', 'S_alpha',
        'maxF_beta', 'E_phi_max', 'MAE'
    ]
    with open(args.output, 'w', newline='') as f:
        writer = csv.DictWriter(
            f, fieldnames=columns
        )
        writer.writeheader()
        writer.writerows(rows)

    print('\n===== ORSSD SOD METRICS =====')
    print(
        '{:<10} {:>10} {:>10} {:>10} {:>10}'.format(
            'Method', 'S_alpha', 'maxFbeta',
            'Ephi_max', 'MAE'
        )
    )
    for row in rows:
        print(
            '{:<10} {:>10.5f} {:>10.5f} '
            '{:>10.5f} {:>10.5f}'.format(
                row['Method'],
                row['S_alpha'],
                row['maxF_beta'],
                row['E_phi_max'],
                row['MAE']
            )
        )

    print('Saved:', args.output, flush=True)


    print("\\n===== ORSSD TEST POOLED IoU =====", flush=True)
    print(
        "{:<12} {:>12} {:>12} {:>12}".format(
            "Method", "BG IoU", "FG IoU", "mIoU"
        )
    )


    rows = []

    for name in names:
        h = hist[name].double()
        intersection = h.diag()
        union = h.sum(0) + h.sum(1) - intersection
        iou = intersection / union.clamp(min=1)

        bg, fg = iou.tolist()
        miou = (bg + fg) / 2

        print(
            "{:<12} {:>11.4f}% {:>11.4f}% {:>11.4f}%".format(
                name, bg * 100, fg * 100, miou * 100
            )
        )

        rows.append({
            "Method": name,
            "Images": len(valset),
            "BG_IoU": bg,
            "FG_IoU": fg,
            "mIoU": miou
        })

    out = Path(args.output)
    csv_path = out.with_name(out.stem + "_miou.csv")
    csv_path.parent.mkdir(parents=True, exist_ok=True)

    with csv_path.open("w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "Method", "Images", "BG_IoU",
                "FG_IoU", "mIoU"
            ]
        )
        writer.writeheader()
        writer.writerows(rows)

    print("Saved mIoU:", csv_path, flush=True)


if __name__ == '__main__':
    main()
