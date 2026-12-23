"""ST++ ORSSD frozen-host Full PFD v6 training. Use setup commands in chat."""
import argparse
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from dataset.semi_orsi4199 import SemiDataset, parse_entry
from dataset.transform import resize, crop, hflip, normalize
from stpp_pfd_adapter_orsi4199 import STPPFrozenHost
from model.pfd import PFD
from pfd_v6_losses_stpp import (
    segmentation_loss,
    baseline_protection_loss,
    prototype_alignment_loss,
)


class ORSI4199Unlabeled(Dataset):
    """Read only unlabeled images, never their GT or the test split."""
    def __init__(self, root, id_path, crop_size):
        self.root = Path(root)
        self.ids = [x.strip() for x in Path(id_path).read_text().splitlines() if x.strip()]
        self.crop_size = crop_size
        assert len(self.ids) == 1800, len(self.ids)

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, index):
        image_rel, _ = parse_entry(self.ids[index], 'Unlabeled')
        with Image.open(self.root / image_rel) as im:
            image = im.convert('RGB')
        # Placeholder is never used for supervision, only identical spatial augmentations.
        placeholder = Image.fromarray(np.zeros((image.height, image.width), dtype=np.uint8))
        image, placeholder = resize(image, placeholder, 518, (0.5, 2.0))
        image, placeholder = crop(image, placeholder, self.crop_size)
        image, placeholder = hflip(image, placeholder, p=0.5)
        return normalize(image)


@torch.no_grad()
def evaluate(host, pfd, loader, device):
    host.eval()
    pfd.eval()
    hist = np.zeros((2, 2), dtype=np.int64)
    for images, masks, _ in loader:
        images = images.to(device, non_blocking=True)
        features = host.extract_features(images)
        refined = pfd.refine(features, classifier=host.classifier)
        logits = host.classify(refined, masks.shape[-2:])
        pred = logits.argmax(1).cpu().numpy()
        target = masks.numpy()
        valid = (target >= 0) & (target < 2)
        encoded = 2 * target[valid] + pred[valid]
        hist += np.bincount(encoded, minlength=4).reshape(2, 2)
    intersect = np.diag(hist).astype(float)
    union = hist.sum(0) + hist.sum(1) - intersect
    assert np.all(union > 0)
    iou = intersect / union
    return float(iou.mean() * 100), iou * 100


@torch.no_grad()
def verify_parity(host, loader, device):
    host.eval()
    max_diff = 0.0
    n = 0
    for images, _, _ in loader:
        images = images.to(device)
        reference = host(images)
        features = host.extract_features(images)
        assert features.shape[1] == 256
        rebuilt = host.classify(features, images.shape[-2:])
        assert reference.shape == rebuilt.shape
        max_diff = max(max_diff, float((reference - rebuilt).abs().max()))
        n += 1
        if n == 5:
            break
    print('PARITY: images={} max_logits_error={:.10f}'.format(n, max_diff), flush=True)
    assert max_diff < 1e-5, 'ST++ frozen host parity failed'


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--baseline', required=True)
    p.add_argument('--data-root', required=True)
    p.add_argument('--labeled-id-path', required=True)
    p.add_argument('--unlabeled-id-path', required=True)
    p.add_argument('--val-id-path', required=True)
    p.add_argument('--save-path', required=True)
    p.add_argument('--epochs', type=int, default=20)
    p.add_argument('--batch-size', type=int, default=2)
    p.add_argument('--crop-size', type=int, default=518)
    p.add_argument('--lr', type=float, default=1e-4)
    p.add_argument('--seed', type=int, default=42)
    args = p.parse_args()
    assert args.batch_size >= 1 and args.crop_size > 0 and args.epochs >= 1
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)

    assert torch.cuda.is_available(), 'CUDA required'
    device = torch.device('cuda')
    for f in (args.baseline, args.labeled_id_path, args.unlabeled_id_path, args.val_id_path):
        assert Path(f).is_file(), 'Missing file: ' + f
    assert args.epochs == 20, 'Expected 20 epochs for ST++ PFD run'
    savedir = Path(args.save_path)
    savedir.mkdir(parents=True, exist_ok=True)
    if (savedir / 'best_pfd.pth').exists() or (savedir / 'latest_pfd.pth').exists():
        raise RuntimeError('PFD output directory already has checkpoints; refusing overwrite: ' + str(savedir))
    host = STPPFrozenHost(args.baseline, backbone='resnet101', nclass=2).to(device).eval()
    print('[HOST] Strictly loaded Stage6 model checkpoint:', args.baseline, flush=True)
    assert not any(p.requires_grad for p in host.parameters())

    labeled = SemiDataset('orsi4199', args.data_root, 'train', args.crop_size,
                          labeled_id_path=args.labeled_id_path)
    unlabeled = ORSI4199Unlabeled(args.data_root, args.unlabeled_id_path, args.crop_size)
    val = SemiDataset('orsi4199', args.data_root, 'val', None, val_id_path=args.val_id_path)
    assert (len(labeled), len(unlabeled), len(val)) == (500, 1800, 200), (len(labeled), len(unlabeled), len(val))
    print('[SPLITS] Labeled=500 Unlabeled=1800 Val=200 Test=untouched', flush=True)
    common = dict(batch_size=args.batch_size, shuffle=True, drop_last=True,
                  num_workers=2, pin_memory=True)
    loader_l = DataLoader(labeled, **common)
    loader_u = DataLoader(unlabeled, **common)
    loader_v = DataLoader(val, batch_size=1, shuffle=False, num_workers=1,
                          pin_memory=True)

    verify_parity(host, loader_v, device)
    pfd = PFD(channels=256, num_classes=2, num_prototypes=4, alpha=0.3).to(device)
    # Must match the original PFD v6 optimization: ONLY denoiser is optimized.
    optimizer = torch.optim.AdamW(pfd.denoiser.parameters(), lr=args.lr,
                                  weight_decay=1e-4)
    print('Frozen host: TRUE | Trainable denoiser: {}'.format(
          sum(p.numel() for p in pfd.denoiser.parameters() if p.requires_grad)), flush=True)

    best = -1.0
    for epoch in range(args.epochs):
        host.eval()
        pfd.train()
        losses = []
        iterator_l = iter(loader_l)
        for images_u in loader_u:
            try:
                images_l, masks_l = next(iterator_l)
            except StopIteration:
                iterator_l = iter(loader_l)
                images_l, masks_l = next(iterator_l)
            images_l = images_l.to(device, non_blocking=True)
            masks_l = masks_l.to(device, non_blocking=True)
            images_u = images_u.to(device, non_blocking=True)
            with torch.no_grad():
                fl = host.extract_features(images_l)
                fu = host.extract_features(images_u)
                pfd.bank.update(fl, masks_l)

            ld = 0.5 * (pfd.diffusion_loss(fl) + pfd.diffusion_loss(fu))
            lce, ldice, refined = segmentation_loss(host, pfd, fl, masks_l)
            lp = prototype_alignment_loss(host, pfd, fl, refined, masks_l)
            lprotect = baseline_protection_loss(host, fl, refined, masks_l, threshold=0.7)
            loss = lce + 0.3 * ldice + 0.5 * lprotect + 0.1 * ld + 0.05 * lp
            assert torch.isfinite(loss).item(), 'Nonfinite loss'
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            losses.append([x.item() for x in (loss, ld, lce, ldice, lp, lprotect)])

        miou, ious = evaluate(host, pfd, loader_v, device)
        means = np.mean(losses, axis=0)
        print('Epoch {:02d}/{:02d} | Total {:.5f} | Diff {:.5f} | CE {:.5f} | '
              'Dice {:.5f} | Proto {:.5f} | Protect {:.5f} | '
              'Val BG {:.2f} | Val FG {:.2f} | Val mIoU {:.2f}'.format(
                  epoch + 1, args.epochs, *means, *ious, miou), flush=True)
        checkpoint = dict(pfd=pfd.state_dict(), optimizer=optimizer.state_dict(),
                          epoch=epoch, val_miou=miou, baseline_path=args.baseline,
                          config=dict(dataset='orsi4199', data_root=args.data_root,
                                      nclass=2, crop_size=args.crop_size))
        torch.save(checkpoint, savedir / 'latest_pfd.pth')
        if miou > best:
            best = miou
            torch.save(checkpoint, savedir / 'best_pfd.pth')
            print('New best PFD: {:.4f}'.format(best), flush=True)
    print('Training completed. Best val mIoU: {:.4f}'.format(best), flush=True)


if __name__ == '__main__':
    main()
