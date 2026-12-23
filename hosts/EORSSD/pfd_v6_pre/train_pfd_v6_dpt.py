"""PFD v6 on the frozen UniMatch-v2 DINOv2-Base + DPT host.

Same recipe as ``train_pfd_v6_pre.py`` (the ResNet-50 runs): 60 epochs, batch
2, AdamW lr 1e-4 / wd 1e-4, constant LR, seed 42, fixed gate.  Two things differ, both forced by the host:

  * **Channels.**  DPT-Base emits a 128-channel map (its ``features``), not the
    256-channel 1/4-resolution map DeepLabV3+ produces.  PFD is
    channel-parametric, so it is instantiated with ``channels=128`` and the
    prototype bank / denoiser are sized accordingly.  No projection is added:
    the refined map must stay in the space the frozen 1x1 classifier expects.
  * **Feature resolution.**  DPT's head ends in a 2x upsample, so the map is at
    1/1.75 of the input (518 -> 296) rather than 1/4.  PFD does not assume a
    stride, so this only changes cost, not the computation.

The four loss functions below are copied verbatim from ``train_pfd.py`` (PFD v6
losses, weights, thresholds).  They cannot be imported: ``train_pfd`` imports
``model.semseg.deeplabv3plus``, which would bind the ``model`` package to this
repo and shadow UniMatch-v2's DPT tree (see ``dpt_host.py``).
"""

import argparse
import random
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import yaml
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from pfd_v6_pre.data import ORSSDPreDataset
from pfd_v6_pre.dpt_host import (  # noqa: F401  (bootstraps sys.path)
    DPTHost,
    assert_sane_imports,
    load_pfd_class,
)

PFD = load_pfd_class()
assert_sane_imports()

# Same inference cap as the UniMatch-v2 baseline evaluation.  DINOv2's manual
# attention needs ~7.6 GB for one 2030x1218 frame, which OOMs the 24 GB card;
# frames whose long side exceeds this are downscaled before the forward and
# the logits are interpolated back to the image's own size.  Validation only --
# training always sees the 518-px crop.
EVAL_MAX_SIDE = 1400
PATCH = 14


def segmentation_loss(model, pfd, features, masks):
    refined = pfd.refine(features, classifier=model.classifier)
    logits = model.classifier(refined)
    logits = F.interpolate(
        logits,
        size=masks.shape[-2:],
        mode='bilinear',
        align_corners=True
    )

    loss_ce = F.cross_entropy(
        logits, masks, ignore_index=255
    )

    probs = logits.softmax(dim=1)[:, 1]
    valid = masks != 255
    target = (masks == 1).float()

    probs = probs * valid.float()
    target = target * valid.float()

    intersection = (probs * target).sum(dim=(1, 2))
    denominator = (
        probs.sum(dim=(1, 2)) +
        target.sum(dim=(1, 2))
    )

    loss_dice = 1 - (
        (2 * intersection + 1.0) /
        (denominator + 1.0)
    ).mean()

    return loss_ce, loss_dice, refined


def baseline_protection_loss(
    model, features, refined, masks, threshold=0.7
):
    """Protect correctly classified, high-confidence baseline pixels."""
    with torch.no_grad():
        base_logits = model.classifier(features)
        base_logits = F.interpolate(
            base_logits,
            size=masks.shape[-2:],
            mode='bilinear',
            align_corners=True
        )
        base_probs = base_logits.softmax(dim=1)
        confidence, prediction = base_probs.max(dim=1)

        reliable = (
            (masks != 255) &
            (prediction == masks) &
            (confidence >= threshold)
        )

    refined_logits = model.classifier(refined)
    refined_logits = F.interpolate(
        refined_logits,
        size=masks.shape[-2:],
        mode='bilinear',
        align_corners=True
    )

    pixel_loss = F.cross_entropy(
        refined_logits,
        masks,
        ignore_index=255,
        reduction='none'
    )

    reliable_f = reliable.float()

    return (
        (pixel_loss * reliable_f).sum() /
        reliable_f.sum().clamp_min(1.0)
    )


def prototype_alignment_loss(
    model, pfd, features, refined, masks, threshold=0.7
):
    """Align reliable labeled pixels to GT-class prototypes."""
    h, w = refined.shape[-2:]

    target = F.interpolate(
        masks.unsqueeze(1).float(),
        size=(h, w),
        mode='nearest'
    ).squeeze(1).long()

    with torch.no_grad():
        base_logits = model.classifier(features)
        probabilities = base_logits.softmax(dim=1)
        confidence, prediction = probabilities.max(dim=1)

        reliable = (
            (target >= 0) &
            (target < pfd.bank.num_classes) &
            (prediction == target) &
            (confidence >= threshold)
        )

    total_loss = refined.new_zeros(())
    count = 0

    for cls in range(pfd.bank.num_classes):
        valid = reliable & (target == cls)
        if not valid.any().item():
            continue

        slots = pfd.bank.initialized[cls]
        if not slots.any().item():
            continue

        vectors = refined.permute(0, 2, 3, 1)[valid]
        vectors = F.normalize(vectors.float(), dim=-1)

        with torch.no_grad():
            prototypes = F.normalize(
                pfd.bank.prototypes[cls, slots].float(),
                dim=-1
            )
            similarities = vectors.detach() @ prototypes.T
            nearest = similarities.argmax(dim=1)
            targets = prototypes[nearest]

        loss_cls = (
            1 - (vectors * targets).sum(dim=-1)
        ).mean()

        total_loss = total_loss + loss_cls
        count += 1

    if count == 0:
        return total_loss

    return total_loss / count


def prepare_eval(images):
    """Stretch to a multiple of the patch size, cap the long side at 1400."""
    h, w = images.shape[-2:]
    new_h = max(PATCH, int(h / PATCH + 0.5) * PATCH)
    new_w = max(PATCH, int(w / PATCH + 0.5) * PATCH)
    scale = min(1.0, EVAL_MAX_SIDE / max(new_h, new_w))
    if scale < 1.0:
        new_h = max(PATCH, int(new_h * scale / PATCH + 0.5) * PATCH)
        new_w = max(PATCH, int(new_w * scale / PATCH + 0.5) * PATCH)
    if (new_h, new_w) != (h, w):
        images = F.interpolate(
            images, (new_h, new_w), mode='bilinear', align_corners=True)
    return images


@torch.no_grad()
def evaluate(model, pfd, loader, device, num_classes):
    model.eval()
    pfd.eval()

    hist = np.zeros(
        (num_classes, num_classes), dtype=np.int64
    )

    for images, masks, _ in loader:
        images = prepare_eval(images.to(device))

        features = model.extract_features(images)
        refined = pfd.refine(features, classifier=model.classifier)
        logits = model.classifier(refined)

        # ``DPT.forward`` upsamples its logits to the 14-multiple grid before
        # the caller resizes them to the image, and bilinear resampling is not
        # transitive.  Take the same two hops so validation matches how the
        # UniMatch-v2 baseline was scored.
        patch_h, patch_w = images.shape[-2] // PATCH, images.shape[-1] // PATCH
        logits = F.interpolate(
            logits, size=(patch_h * PATCH, patch_w * PATCH),
            mode='bilinear', align_corners=True)
        logits = F.interpolate(
            logits,
            size=masks.shape[-2:],
            mode='bilinear',
            align_corners=True
        )

        prediction = logits.argmax(1).cpu().numpy()
        target = masks.numpy()

        valid = (target >= 0) & (target < num_classes)
        index = (
            num_classes * target[valid] +
            prediction[valid]
        )

        hist += np.bincount(
            index, minlength=num_classes ** 2
        ).reshape(num_classes, num_classes)

    intersection = np.diag(hist)
    union = (
        hist.sum(axis=0) +
        hist.sum(axis=1) -
        intersection
    )
    iou = intersection / (union + 1e-10)

    return float(iou.mean() * 100), iou * 100


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', default='configs/ORSSD_dpt.yaml')
    parser.add_argument(
        '--baseline',
        default='exp/baselines_new_orssd/unimatchv2_dinov2/best.pth'
    )
    parser.add_argument(
        '--labeled-id-path', default='splits/orssd_pre/labeled.txt')
    parser.add_argument(
        '--unlabeled-id-path', default='splits/orssd_pre/unlabeled.txt')
    parser.add_argument('--val-id-path', default='splits/orssd_pre/val.txt')
    parser.add_argument('--data-root', default='.')
    parser.add_argument(
        '--gt-threshold', type=int, default=0,
        help='Binarise GT at raw >= N (0 = raw > 0). '
             'EORSSD masks are antialiased: use 128.'
    )
    parser.add_argument(
        '--save-path',
        default='exp/baselines_new_orssd/pfd_unimatchv2_dinov2')
    parser.add_argument('--epochs', type=int, default=60)
    parser.add_argument('--batch-size', type=int, default=2)
    parser.add_argument('--lr', type=float, default=0.0001)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--num-workers', type=int, default=2)
    parser.add_argument(
        '--resume', default='',
        help='Checkpoint to resume from (model + optimizer + epoch).')
    parser.add_argument('--max-steps', type=int, default=0)
    parser.add_argument('--limit-labeled', type=int, default=0)
    parser.add_argument('--limit-unlabeled', type=int, default=0)
    parser.add_argument('--limit-val', type=int, default=0)
    return parser.parse_args()


def _limit(dataset, n):
    if n and n > 0:
        dataset.rows = dataset.rows[:n]
    return dataset


def main():
    args = parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    device = torch.device(args.device)
    cfg = yaml.safe_load(open(args.config))

    save_dir = Path(args.save_path)
    save_dir.mkdir(parents=True, exist_ok=True)

    model = DPTHost(
        encoder_size=cfg['backbone'].split('_')[-1], nclass=cfg['nclass'])
    host_epoch, host_best = model.load_frozen(args.baseline, device)
    print(
        'DPT host | {} | {} channels | backbone epoch {} (val {})'.format(
            cfg['backbone'], model.channels, host_epoch,
            'n/a' if host_best is None else '{:.2f}'.format(host_best)),
        flush=True)

    pfd = PFD(
        channels=model.channels,
        num_classes=cfg['nclass'],
        num_prototypes=4,
        fixed_gate=None
    ).to(device)

    optimizer = torch.optim.AdamW(
        pfd.denoiser.parameters(),
        lr=args.lr,
        weight_decay=0.0001
    )
    n_opt_params = sum(
        p.numel() for p in optimizer.param_groups[0]['params']
    )
    print('Denoiser parameters:', n_opt_params, 'gate fixed', flush=True)

    gate_accum = []

    def _gate_hook(module, inputs, output):
        if module.training:
            g = torch.sigmoid(output)
            gate_accum.append((
                g.mean().item(), g.std().item(),
                g.min().item(), g.max().item(),
            ))

    pfd.refine_gate.register_forward_hook(_gate_hook)

    start_epoch = 0
    best_miou = -1.0
    if args.resume:
        resume_ckpt = torch.load(args.resume, map_location='cpu')
        gate_state = resume_ckpt['pfd']
        if (gate_state['refine_gate.2.weight'].ne(0).any() or
                gate_state['refine_gate.2.bias'].ne(-1).any()):
            raise ValueError('Cannot resume a learned-gate run. Start a new fixed-gate run.')
        pfd.load_state_dict(gate_state)
        if 'optimizer' in resume_ckpt:
            optimizer.load_state_dict(resume_ckpt['optimizer'])
        start_epoch = int(resume_ckpt.get('epoch', -1)) + 1
        best_miou = float(resume_ckpt.get('val_miou', -1.0))
        best_path = save_dir / 'best_pfd.pth'
        if best_path.exists():
            best_ckpt = torch.load(best_path, map_location='cpu')
            best_miou = max(best_miou, float(best_ckpt.get('val_miou', -1.0)))
        print(
            'Resumed from {} | start epoch {} | best val mIoU {:.2f}'.format(
                args.resume, start_epoch, best_miou),
            flush=True
        )

    labeled_set = _limit(
        ORSSDPreDataset(
            args.data_root, args.labeled_id_path,
            mode='labeled', size=cfg['crop_size'],
            gt_threshold=args.gt_threshold),
        args.limit_labeled)
    unlabeled_set = _limit(
        ORSSDPreDataset(
            args.data_root, args.unlabeled_id_path,
            mode='unlabeled', size=cfg['crop_size'],
            gt_threshold=args.gt_threshold),
        args.limit_unlabeled)
    val_set = _limit(
        ORSSDPreDataset(
            args.data_root, args.val_id_path, mode='val',
            gt_threshold=args.gt_threshold),
        args.limit_val)

    print(
        'Split sizes | labeled {} | unlabeled {} | val {}'.format(
            len(labeled_set), len(unlabeled_set), len(val_set)),
        flush=True
    )

    labeled_loader = DataLoader(
        labeled_set, batch_size=args.batch_size, shuffle=True,
        num_workers=args.num_workers, pin_memory=True, drop_last=True)
    unlabeled_loader = DataLoader(
        unlabeled_set, batch_size=args.batch_size, shuffle=True,
        num_workers=args.num_workers, pin_memory=True, drop_last=True)
    val_loader = DataLoader(
        val_set, batch_size=1, shuffle=False,
        num_workers=1, pin_memory=True)

    print('Baseline frozen: True', flush=True)
    print('PFD optimized parameters:', n_opt_params, flush=True)

    for epoch in range(start_epoch, args.epochs):
        pfd.train()
        losses = []
        step = 0
        gate_accum.clear()

        labeled_iter = iter(labeled_loader)
        epoch_done = False

        for batch_u in unlabeled_loader:
            try:
                images_l, masks_l = next(labeled_iter)
            except StopIteration:
                labeled_iter = iter(labeled_loader)
                images_l, masks_l = next(labeled_iter)

            images_l = images_l.to(device)
            masks_l = masks_l.to(device)

            # Only images; never read unlabeled GT.
            images_u = batch_u[0].to(device)

            with torch.no_grad():
                features_l = model.extract_features(images_l)
                features_u = model.extract_features(images_u)

                pfd.bank.update(features_l, masks_l)

            loss_l = pfd.diffusion_loss(features_l)
            loss_u = pfd.diffusion_loss(features_u)
            loss_diff = 0.5 * (loss_l + loss_u)

            loss_ce, loss_dice, refined_l = segmentation_loss(
                model, pfd, features_l, masks_l
            )

            loss_proto = prototype_alignment_loss(
                model, pfd, features_l, refined_l, masks_l
            )

            loss_protect = baseline_protection_loss(
                model, features_l, refined_l, masks_l,
                threshold=0.7
            )

            loss = (
                loss_ce +
                0.3 * loss_dice +
                0.5 * loss_protect +
                0.1 * loss_diff +
                0.05 * loss_proto
            )

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()

            losses.append((
                loss.item(),
                loss_diff.item(),
                loss_ce.item(),
                loss_dice.item(),
                loss_proto.item(),
                loss_protect.item()
            ))

            step += 1
            if args.max_steps and step >= args.max_steps:
                epoch_done = True
                break

        if not losses:
            raise RuntimeError(
                'No optimizer step ran; check split/loader sizes.')

        miou, iou = evaluate(
            model, pfd, val_loader, device, cfg['nclass'])

        mean_losses = np.mean(losses, axis=0)
        print(
            'Epoch {:02d}/{:02d} | '
            'Total {:.5f} | Diff {:.5f} | '
            'CE {:.5f} | Dice {:.5f} | Proto {:.5f} | Protect {:.5f} | '
            'Val BG {:.2f} | Val FG {:.2f} | '
            'Val mIoU {:.2f} | Steps {}'.format(
                epoch + 1, args.epochs,
                *mean_losses,
                iou[0], iou[1], miou, len(losses)
            ),
            flush=True
        )

        if gate_accum:
            g = np.mean(np.asarray(gate_accum, dtype=np.float64), axis=0)
            print(
                '  gate | mean {:.4f} | std {:.4f} | min {:.4f} | '
                'max {:.4f} | W2 {:.3e} | b {:.4f}'.format(
                    g[0], g[1], g[2], g[3],
                    pfd.refine_gate[-1].weight.norm().item(),
                    pfd.refine_gate[-1].bias.item()),
                flush=True
            )

        checkpoint = {
            'pfd': pfd.state_dict(),
            'optimizer': optimizer.state_dict(),
            'epoch': epoch,
            'val_miou': miou,
            'baseline_path': args.baseline,
            'config': cfg,
        }

        torch.save(checkpoint, save_dir / 'latest_pfd.pth')

        if miou > best_miou:
            best_miou = miou
            torch.save(checkpoint, save_dir / 'best_pfd.pth')
            print('New best PFD: {:.2f}'.format(best_miou), flush=True)

        if args.max_steps and epoch_done:
            print(
                'Smoke run stopped after {} step(s).'.format(args.max_steps),
                flush=True)
            break

    print(
        'Training completed. Best val mIoU: {:.2f}'.format(best_miou),
        flush=True
    )


if __name__ == '__main__':
    main()
