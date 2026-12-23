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

class SemiDataset(Dataset):
    def __init__(self, name, root, mode, size=None, id_path=None, nsample=None):
        self.name, self.root, self.mode, self.size = name, root, mode, size
        if id_path is None:
            raise ValueError('Explicit split manifest is required for ORSI-4199')
        with open(id_path, 'r') as f:
            self.ids = [s.strip() for s in f if s.strip()]
        if mode == 'train_l' and nsample is not None and nsample > len(self.ids):
            self.ids = (self.ids * math.ceil(nsample / len(self.ids)))[:nsample]
        if not self.ids:
            raise ValueError('Empty split manifest: ' + id_path)

    @staticmethod
    def paths(entry, mode):
        # Match the beginning of the second GT path, never split inside filenames.
        parts = re.split(r'\s+(?=(?:Labeled|Val|Test)/GT/)', entry.strip(), maxsplit=1)
        if mode == 'train_u':
            # Support duplicate image-path entries in the existing manifest.
            # Preserve spaces inside actual filenames.
            parts = re.split(
                r'\s+(?=Unlabeled/Image/)',
                entry.strip(),
                maxsplit=1
            )
            if len(parts) == 2:
                if parts[0] != parts[1]:
                    raise ValueError(
                        'Unlabeled paths differ: ' + entry
                    )
                parts = [parts[0]]
            elif len(parts) != 1:
                raise ValueError(
                    'Invalid unlabeled entry: ' + entry
                )
        else:
            if len(parts) != 2:
                raise ValueError('Expected image and GT paths: '+entry)
        return parts

    def __getitem__(self, item):
        entry = self.ids[item]
        parts = self.paths(entry, self.mode)
        with Image.open(os.path.join(self.root, parts[0])) as f:
            img = f.convert('RGB')
        if self.mode == 'train_u':
            mask = Image.fromarray(np.zeros((img.height, img.width), dtype=np.uint8))
        else:
            with Image.open(os.path.join(self.root, parts[1])) as f:
                arr = np.asarray(f.convert('L'))
            if arr.shape != (img.height, img.width):
                raise ValueError('Image/GT spatial mismatch: '+entry)
            mask = Image.fromarray((arr > 127).astype(np.uint8))

        if self.mode in ('val', 'test'):
            img, mask = normalize(img, mask)
            return img, mask, entry

        img, mask = resize(img, mask, (0.5, 2.0))
        ignore_value = 254 if self.mode == 'train_u' else 255
        img, mask = crop(img, mask, self.size, ignore_value)
        img, mask = hflip(img, mask, p=0.5)
        if self.mode == 'train_l':
            return normalize(img, mask)

        img_w, img_s1, img_s2 = deepcopy(img), deepcopy(img), deepcopy(img)
        if random.random() < 0.8:
            img_s1 = transforms.ColorJitter(0.5, 0.5, 0.5, 0.25)(img_s1)
        img_s1 = transforms.RandomGrayscale(p=0.2)(img_s1)
        img_s1 = blur(img_s1, p=0.5)
        cutmix_box1 = obtain_cutmix_box(img_s1.size[0], p=0.5)
        if random.random() < 0.8:
            img_s2 = transforms.ColorJitter(0.5, 0.5, 0.5, 0.25)(img_s2)
        img_s2 = transforms.RandomGrayscale(p=0.2)(img_s2)
        img_s2 = blur(img_s2, p=0.5)
        cutmix_box2 = obtain_cutmix_box(img_s2.size[0], p=0.5)
        ignore_mask = Image.fromarray(np.zeros((mask.height, mask.width), dtype=np.uint8))
        img_s1, ignore_mask = normalize(img_s1, ignore_mask)
        img_s2 = normalize(img_s2)
        mask = torch.from_numpy(np.array(mask)).long()
        ignore_mask[mask == 254] = 255
        return normalize(img_w), img_s1, img_s2, ignore_mask, cutmix_box1, cutmix_box2

    def __len__(self):
        return len(self.ids)
