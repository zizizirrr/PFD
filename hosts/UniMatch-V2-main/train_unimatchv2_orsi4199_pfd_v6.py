import argparse
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import yaml
from torch.utils.data import DataLoader

from dataset.semi_orsi4199_baseline import SemiDataset
from unimatchv2_pfd_adapter_orsi4199 import FrozenUniMatchV2
from model.pfd import PFD


class PFDHost:
    """Frozen DINOv2+DPT, PFD-internal 256-channel feature interface.

    Feature map is the 64-channel input to DPT output_conv.
    Projection 64->256 is 4-fold repetition and inverse is group mean.
    The classifier is the *original frozen* DPT output_conv.
    """
    def __init__(self, cfg, checkpoint, device):
        assert cfg['backbone'] == 'dinov2_small'
        assert cfg['nclass'] == 2
        self.base = FrozenUniMatchV2(checkpoint).to(device).eval()
        assert not any(p.requires_grad for p in self.base.parameters())
        self.classifier = self.classify_internal

    def eval(self):
        self.base.eval()
        return self

    def extract_features(self, images):
        f64 = self.base.extract_features(images)
        return self.base.to_pfd(f64)

    def classify_internal(self, f256):
        f64 = self.base.from_pfd(f256)
        return self.base.host.head.scratch.output_conv(f64)


def load_baseline(config, checkpoint, device):
    host = PFDHost(config, checkpoint, device)
    print('[HOST] frozen DINOv2-Small/DPT; Student epoch 68; PFD 256-channel interface', flush=True)
    return host


@torch.no_grad()
def evaluate(model, pfd, loader, device, num_classes):
    """ORSI-4199 Val pooled IoU with DINOv2 14-stride padding/crop."""
    model.eval()
    pfd.eval()
    hist = np.zeros((num_classes, num_classes), dtype=np.int64)
    assert len(loader.dataset) > 0, 'Empty ORSI-4199 Val set'

    for images, masks, _ in loader:
        images = images.to(device)
        original_h, original_w = images.shape[-2:]
        pad_h, pad_w = (-original_h) % 14, (-original_w) % 14
        images_padded = F.pad(images, (0, pad_w, 0, pad_h))

        features = model.extract_features(images_padded)
        refined = pfd.refine(features, classifier=model.classifier)
        logits = model.classifier(refined)
        logits = F.interpolate(
            logits,
            size=images_padded.shape[-2:],
            mode='bilinear',
            align_corners=True
        )[:, :, :original_h, :original_w]
        assert logits.shape[-2:] == masks.shape[-2:]
        prediction = logits.argmax(1).cpu().numpy()
        target = masks.numpy()
        valid = (target >= 0) & (target < num_classes)
        encoded = num_classes * target[valid] + prediction[valid]
        hist += np.bincount(encoded, minlength=num_classes ** 2).reshape(num_classes, num_classes)

    h = hist.astype(np.float64)
    inter = np.diag(h)
    union = h.sum(0) + h.sum(1) - inter
    iou = inter / np.maximum(union, 1)
    return float(iou.mean() * 100), iou * 100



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
        '--labeled-id-path',
        default='splits/orssd/1_4/labeled.txt'
    )
    parser.add_argument(
        '--unlabeled-id-path',
        default='splits/orssd/1_4/unlabeled.txt'
    )
    parser.add_argument('--val-id-path', type=str, required=True)
    parser.add_argument(
        '--save-path', default='exp/ORSSD_PFD'
    )
    parser.add_argument('--epochs', type=int, default=20)
    parser.add_argument('--batch-size', type=int, default=2)
    parser.add_argument('--lr', type=float, default=0.0001)
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    device = torch.device('cuda')
    cfg = yaml.safe_load(open(args.config))
    assert cfg['backbone'] == 'dinov2_small' and cfg['nclass'] == 2
    assert 'ORSI-4199' in cfg['data_root']
    assert Path(args.baseline).resolve() == Path('exp/orsi4199/UniMatchV2/baseline/best.pth').resolve()
    print('[SPLITS] labeled={}, unlabeled={}, val={}'.format(args.labeled_id_path, args.unlabeled_id_path, args.val_id_path), flush=True)

    save_dir = Path(args.save_path)
    save_dir.mkdir(parents=True, exist_ok=True)

    model = load_baseline(
        cfg, args.baseline, device
    )

    pfd = PFD(
        channels=256,
        num_classes=cfg['nclass'],
        num_prototypes=4,
        alpha=0.3
    ).to(device)

    optimizer = torch.optim.AdamW(
        pfd.denoiser.parameters(),
        lr=args.lr,
        weight_decay=0.0001
    )

    labeled_set = SemiDataset(
        cfg['dataset'],
        cfg['data_root'],
        'train_l',
        cfg['crop_size'],
        args.labeled_id_path
    )

    unlabeled_set = SemiDataset(
        cfg['dataset'],
        cfg['data_root'],
        'train_u',
        cfg['crop_size'],
        args.unlabeled_id_path
    )

    val_set = SemiDataset(
        cfg['dataset'],
        cfg['data_root'],
        'val',
        id_path=args.val_id_path
    )

    labeled_loader = DataLoader(
        labeled_set,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=2,
        pin_memory=True,
        drop_last=True
    )

    unlabeled_loader = DataLoader(
        unlabeled_set,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=2,
        pin_memory=True,
        drop_last=True
    )

    print('[DATA] labeled={} unlabeled={} val={}'.format(len(labeled_set), len(unlabeled_set), len(val_set)), flush=True)
    assert len(labeled_set) == 500, 'Unexpected ORSI4199 labeled split size'
    assert len(unlabeled_set) > 0 and len(val_set) > 0

    val_loader = DataLoader(
        val_set,
        batch_size=1,
        shuffle=False,
        num_workers=1,
        pin_memory=True
    )

    best_miou = -1.0

    print('Baseline frozen: True', flush=True)
    print(
        'PFD trainable parameters:',
        sum(
            p.numel()
            for p in pfd.parameters()
            if p.requires_grad
        ),
        flush=True
    )

    for epoch in range(args.epochs):
        pfd.train()
        losses = []

        labeled_iter = iter(labeled_loader)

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

                # Labeled GT updates the prototype bank.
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

        miou, iou = evaluate(
            model, pfd, val_loader,
            device, cfg['nclass']
        )

        mean_losses = np.mean(losses, axis=0)
        print(
            'Epoch {:02d}/{:02d} | '
            'Total {:.5f} | Diff {:.5f} | '
            'CE {:.5f} | Dice {:.5f} | Proto {:.5f} | Protect {:.5f} | '
            'Val BG {:.2f} | Val FG {:.2f} | '
            'Val mIoU {:.2f}'.format(
                epoch + 1, args.epochs,
                *mean_losses,
                iou[0], iou[1], miou
            ),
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

        torch.save(
            checkpoint,
            save_dir / 'latest_pfd.pth'
        )

        if miou > best_miou:
            best_miou = miou
            torch.save(
                checkpoint,
                save_dir / 'best_pfd.pth'
            )
            print(
                'New best PFD: {:.2f}'.format(best_miou),
                flush=True
            )

    print(
        'Training completed. Best val mIoU: {:.2f}'.format(
            best_miou
        ),
        flush=True
    )


if __name__ == '__main__':
    main()
