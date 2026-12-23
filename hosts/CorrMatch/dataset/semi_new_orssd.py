from dataset.transform import *

from copy import deepcopy
import math
import numpy as np
import os
import random

from PIL import Image
import torch
from torch.utils.data import Dataset
from torchvision import transforms


class SemiDataset(Dataset):
    def __init__(self, name, root, mode, size=None, id_path=None, nsample=None):
        self.name = name
        self.root = root
        self.mode = mode
        self.size = size

        if mode == 'train_l' or mode == 'train_u':
            with open(id_path, 'r') as f:
                self.ids = f.read().splitlines()
            if mode == 'train_l' and nsample is not None:
                self.ids *= math.ceil(nsample / len(self.ids))
                random.shuffle(self.ids)
                self.ids = self.ids[:nsample]
        else:
            if id_path is None:
                raise ValueError('Explicit validation split required')
            with open(id_path, 'r') as f:
                self.ids = f.read().splitlines()

    def __getitem__(self, item):
        id = self.ids[item]
        img = Image.open(os.path.join(self.root, id.split(' ')[0])).convert('RGB')
        if self.mode == 'train_u':
            # Unlabeled image has no GT mask.
            # Use a virtual zero mask only for augmentation bookkeeping.
            mask_array = np.zeros(
                (img.height, img.width), dtype=np.uint8
            )
        else:
            mask_array = np.array(
                Image.open(os.path.join(self.root, id.split(' ')[1]))
            )

        if mask_array.ndim == 3:
            if not np.all(mask_array == mask_array[:, :, :1]):
                raise ValueError(
                    'Mask RGB channels differ: ' + id
                )
            mask_array = mask_array[:, :, 0]

        if mask_array.ndim != 2:
            raise ValueError(
                'Expected 2D segmentation mask: ' + id
            )

        # New ORSSD: 0=background, 255=foreground.
        # Convert GT to class IDs in memory, before augmentation.
        # Never modify original image/mask files.
        if self.mode != 'train_u':
            values = np.unique(mask_array)
            if not np.isin(values, [0, 255]).all():
                raise ValueError(
                    'Unexpected ORSSD label values: {} in {}'.format(
                        values, id
                    )
                )
            mask_array = (mask_array == 255).astype(np.uint8)

        mask = Image.fromarray(mask_array)

        if self.mode in ('val', 'test'):
            img_ori = np.array(img)
            img, mask = normalize(img, mask)
            return img, mask, id, img_ori

        img, mask = resize(img, mask, (0.5, 2.0))
        ignore_value = 254 if self.mode == 'train_u' else 255
        img, mask = crop(img, mask, self.size, ignore_value)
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


        ignore_mask = Image.fromarray(np.zeros((mask.size[1], mask.size[0])))

        img_s1, ignore_mask = normalize(img_s1, ignore_mask)

        mask = torch.from_numpy(np.array(mask)).long()
        ignore_mask[mask == 254] = 255

        return normalize(img_w), img_s1, img_ori, ignore_mask, cutmix_box1, id

    def __len__(self):
        return len(self.ids)
