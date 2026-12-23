"""ORSI-4199 dataset adapter for native CorrMatch baseline training.
No image/GT/split files are written or modified.
"""
from dataset.transform import *
from copy import deepcopy
import math
import numpy as np
import os
import random
import re
from PIL import Image
import torch
from torch.utils.data import Dataset
from torchvision import transforms

_SPLIT_MARKER = re.compile(r'\s+(?=(?:Labeled|Unlabeled|Val|Test)/(?:Image|GT)/)')


def parse_entry(line, mode):
    line = line.strip()
    parts = _SPLIT_MARKER.split(line, maxsplit=1)
    if mode == 'train_u':
        # Ignore optional placeholder GT entry for unlabeled samples.
        assert len(parts) >= 1 and parts[0].startswith('Unlabeled/Image/'), repr(line)
    else:
        assert len(parts) == 2, ('Cannot read image/GT pair', line)
        assert parts[0].startswith(('Labeled/Image/', 'Val/Image/', 'Test/Image/')), repr(line)
        assert parts[1].startswith(('Labeled/GT/', 'Val/GT/', 'Test/GT/')), repr(line)
    return parts


class SemiDataset(Dataset):
    def __init__(self, name, root, mode, size=None, id_path=None, nsample=None):
        self.name, self.root, self.mode, self.size = name, root, mode, size
        if not id_path:
            raise ValueError('ORSI-4199 requires explicit {} split file'.format(mode))
        with open(id_path, 'r') as f:
            self.ids = [line.strip() for line in f if line.strip()]
        if not self.ids:
            raise ValueError('Empty {} split: {}'.format(mode, id_path))
        if mode == 'train_l' and nsample is not None:
            self.ids *= math.ceil(nsample / len(self.ids))
            random.shuffle(self.ids)
            self.ids = self.ids[:nsample]

    def __getitem__(self, item):
        entry = self.ids[item]
        parts = parse_entry(entry, self.mode)
        with Image.open(os.path.join(self.root, parts[0])) as source:
            img = source.convert('RGB')
        if self.mode == 'train_u':
            mask_array = np.zeros((img.height, img.width), dtype=np.uint8)
        else:
            with Image.open(os.path.join(self.root, parts[1])) as source:
                mask_array = np.asarray(source.convert('L'))
            if mask_array.shape != (img.height, img.width):
                raise ValueError('Image/GT shape mismatch: {}'.format(entry))
            mask_array = (mask_array > 127).astype(np.uint8)
        mask = Image.fromarray(mask_array)

        if self.mode in ('val', 'test'):
            img_ori = np.array(img)
            img, mask = normalize(img, mask)
            return img, mask, entry, img_ori

        img, mask = resize(img, mask, (0.5, 2.0))
        img, mask = crop(img, mask, self.size, 254 if self.mode == 'train_u' else 255)
        img, mask = hflip(img, mask, p=0.5)
        if self.mode == 'train_l':
            return normalize(img, mask)

        img_w, img_s1, img_ori = deepcopy(img), deepcopy(img), deepcopy(img)
        img_ori = np.array(img_ori)
        if random.random() < 0.8:
            img_s1 = transforms.ColorJitter(0.5, 0.5, 0.5, 0.25)(img_s1)
        img_s1 = transforms.RandomGrayscale(p=0.2)(img_s1)
        img_s1 = blur(img_s1, p=0.5)
        cutmix_box1 = obtain_cutmix_box(img_s1.size[0], p=0.5)
        ignore_mask = Image.fromarray(np.zeros((mask.size[1], mask.size[0]), dtype=np.uint8))
        img_s1, ignore_mask = normalize(img_s1, ignore_mask)
        mask = torch.from_numpy(np.array(mask)).long()
        ignore_mask[mask == 254] = 255
        return normalize(img_w), img_s1, img_ori, ignore_mask, cutmix_box1, entry

    def __len__(self):
        return len(self.ids)
