"""ORSI-4199 dataset adapter for ST++ six-stage self-training.
Does not inspect unlabeled ground truth or test images.
"""
from dataset.transform import crop, hflip, normalize, resize, blur, cutout
from pathlib import Path
import math
import random
import re
import numpy as np
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms


def parse_entry(entry, partition):
    entry = entry.strip()
    if partition == 'Unlabeled':
        parts = re.split(r'\s+(?=Unlabeled/Image/)', entry, maxsplit=1)
        if len(parts) == 2 and parts[1] != parts[0]:
            raise ValueError('Different paths in unlabeled entry: ' + entry)
        if len(parts) not in (1, 2) or not parts[0].startswith('Unlabeled/Image/'):
            raise ValueError('Invalid unlabeled entry: ' + entry)
        return parts[0], None
    parts = re.split(r'\s+(?=' + partition + r'/GT/)', entry, maxsplit=1)
    if len(parts) != 2 or not parts[0].startswith(partition + '/Image/') or not parts[1].startswith(partition + '/GT/'):
        raise ValueError('Invalid labeled/val entry: ' + entry)
    return parts[0], parts[1]


def pseudo_name(image_path):
    return Path(image_path).stem + '.png'


def binary_mask(gt_path):
    with Image.open(gt_path) as im:
        arr = np.asarray(im.convert('L'))
    return Image.fromarray((arr > 127).astype(np.uint8), 'L')


class SemiDataset(Dataset):
    def __init__(self, name, root, mode, size, labeled_id_path=None, unlabeled_id_path=None,
                 pseudo_mask_path=None, val_id_path=None):
        assert name == 'orsi4199', name
        self.root = Path(root)
        self.mode = mode
        self.size = size
        self.pseudo_mask_path = Path(pseudo_mask_path) if pseudo_mask_path else None
        self.labeled_ids = []
        self.unlabeled_ids = []
        def load(p):
            if not p:
                raise ValueError('Missing split list for mode ' + mode)
            return [x.strip() for x in Path(p).read_text().splitlines() if x.strip()]
        if mode == 'train':
            self.labeled_ids = load(labeled_id_path)
            self.ids = list(self.labeled_ids)
        elif mode == 'label':
            self.unlabeled_ids = load(unlabeled_id_path)
            self.ids = list(self.unlabeled_ids)
        elif mode == 'val':
            self.ids = load(val_id_path)
        elif mode == 'semi_train':
            self.labeled_ids = load(labeled_id_path)
            self.unlabeled_ids = load(unlabeled_id_path)
            self.ids = self.labeled_ids * math.ceil(len(self.unlabeled_ids) / len(self.labeled_ids)) + self.unlabeled_ids
        else:
            raise ValueError('Unsupported ST++ mode ' + mode)
        self.labeled_set = set(self.labeled_ids)
        if not self.ids:
            raise ValueError('Empty split: ' + mode)

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, index):
        entry = self.ids[index]
        is_unlabeled = self.mode == 'label' or (self.mode == 'semi_train' and entry not in self.labeled_set)
        image_rel, gt_rel = parse_entry(entry, 'Unlabeled' if is_unlabeled else ('Val' if self.mode == 'val' else 'Labeled'))
        with Image.open(self.root / image_rel) as im:
            img = im.convert('RGB')
        if self.mode == 'label':
            # ST++ consistency ranking and pseudo-label generation never use true masks.
            dummy = Image.new('L', img.size, color=0)
            img, mask = normalize(img, dummy)
            return img, mask, entry
        if is_unlabeled:
            if self.pseudo_mask_path is None:
                raise ValueError('Pseudo-label dir required in semi_train')
            with Image.open(self.pseudo_mask_path / pseudo_name(image_rel)) as im:
                mask = im.convert('L')
        else:
            mask = binary_mask(self.root / gt_rel)
        if self.mode == 'val':
            img, mask = normalize(img, mask)
            return img, mask, entry
        # Keep ST++ augmentation sequence; ORSI uses 518 for base-scale.
        img, mask = resize(img, mask, 518, (0.5, 2.0))
        img, mask = crop(img, mask, self.size)
        img, mask = hflip(img, mask, p=0.5)
        if is_unlabeled:
            if random.random() < 0.8:
                img = transforms.ColorJitter(0.5, 0.5, 0.5, 0.25)(img)
            img = transforms.RandomGrayscale(p=0.2)(img)
            img = blur(img, p=0.5)
            img, mask = cutout(img, mask, p=0.5)
        img, mask = normalize(img, mask)
        return img, mask
