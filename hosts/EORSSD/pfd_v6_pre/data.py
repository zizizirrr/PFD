"""Dataset reader for the new ``dataset/ORSSD`` release.

The original ``dataset/semi.py::SemiDataset`` expects the old
``ORSSD-dataset-master/Image-train/...`` rows and reads a mask path from every
unlabeled row.  The new split stores unlabeled rows as either one image path
or two identical image paths, and GT is 0/255.  This module keeps the original
PFD v6 loss/model code untouched and only supplies compatible batches.

Modes:
  * ``labeled``   -> (image, mask) with the PFD v6 resize/crop/flip transform
  * ``unlabeled`` -> (image,) only; PFD v6 never reads unlabeled GT
  * ``val``       -> (image, mask) at the original image size
"""

import os

import numpy as np
from PIL import Image
from torch.utils.data import Dataset

from dataset.transform import crop, hflip, normalize, resize


class ORSSDPreDataset(Dataset):
    def __init__(self, root, split_file, mode='labeled', size=512,
                 gt_threshold=0):
        self.root = root
        self.mode = mode
        self.size = int(size)
        # ORSSD GT is {0, 255} and `raw > 0` is exact.  EORSSD masks carry
        # antialiased boundaries, so its runs pass 128 and match the loader
        # convention used for EORSSD training (dataset/eorssd.py).
        self.gt_threshold = int(gt_threshold)
        self.rows = []
        with open(split_file, 'r') as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                parts = line.split()
                self.rows.append(parts)

    def __len__(self):
        return len(self.rows)

    def _path(self, rel):
        return os.path.join(self.root, rel)

    def __getitem__(self, index):
        parts = self.rows[index]
        image = Image.open(self._path(parts[0])).convert('RGB')

        if self.mode == 'unlabeled':
            # Only the image is used by train_pfd.py.  The dummy mask keeps
            # the geometric augmentation identical to the labeled path.
            dummy = Image.new('L', image.size, 0)
            image, dummy = resize(image, dummy, (0.5, 2.0))
            image, dummy = crop(
                image, dummy, self.size, ignore_value=0
            )
            image, dummy = hflip(image, dummy, p=0.5)
            return (normalize(image),)

        gt_rel = parts[1] if len(parts) > 1 else parts[0]
        raw = np.asarray(
            Image.open(self._path(gt_rel)).convert('L')
        )
        # PFD v6 CE and the bank expect 0/1; 255 is reserved for crop padding.
        cutoff = self.gt_threshold if self.gt_threshold > 0 else 1
        mask = Image.fromarray((raw >= cutoff).astype(np.uint8))

        if self.mode == 'labeled':
            image, mask = resize(image, mask, (0.5, 2.0))
            image, mask = crop(
                image, mask, self.size, ignore_value=255
            )
            image, mask = hflip(image, mask, p=0.5)
            return normalize(image, mask)

        if self.mode == 'val':
            # evaluate() in train_pfd.py unpacks (image, mask, id).
            image, mask = normalize(image, mask)
            return image, mask, ' '.join(parts)

        raise ValueError('unknown mode: {}'.format(self.mode))
