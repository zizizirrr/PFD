import re
import copy
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from torch.utils.data.distributed import DistributedSampler

from .pascal_voc import build_transfrom


class ORSSDDataset(Dataset):
    def __init__(self, root, list_path, transform, mode, repeat_to=None):
        assert mode in ('train_l', 'train_u', 'val')
        self.root = Path(root)
        self.ids = Path(list_path).read_text().splitlines()
        self.transform = transform
        self.mode = mode
        self.repeat_to = repeat_to
        self.return_id = False

        assert self.ids, 'Empty ORSSD split'

    def __len__(self):
        return self.repeat_to if self.repeat_to is not None else len(self.ids)

    def __getitem__(self, index):
        index = index % len(self.ids)
        line = re.split(
            r'\s+(?=(?:Labeled|Unlabeled|Val|Test)/(?:Image|GT)/)',
            self.ids[index].strip(),
            maxsplit=1
        )
        assert len(line) >= 2

        img_path = self.root / line[0]
        image = Image.open(img_path).convert('RGB')

        if self.mode == 'train_u':
            # Unlabeled column 2 is an image path, not GT.
            mask = np.zeros(
                (image.height, image.width), dtype=np.uint8
            )
        else:
            # Convert ORSI-4199 GT to grayscale in memory.
            # Original dataset files remain unchanged.
            with Image.open(self.root / line[1]) as gt_img:
                raw = np.asarray(gt_img.convert('L'))

            assert raw.ndim == 2, line
            mask = (raw > 127).astype(np.uint8)

        assert mask.shape == (image.height, image.width)

        label = Image.fromarray(mask)
        image, label = self.transform(image, label)

        image = image[0]
        label = label[0, 0].long()

        valid_values = torch.unique(label)
        assert torch.isin(
            valid_values,
            torch.tensor([0, 1, 255], device=valid_values.device)
        ).all()

        if self.return_id:
            return image, label, Path(line[0]).stem
        return image, label


def build_orssd_semi_loader(split, all_cfg, seed=0):
    assert split == 'train'

    dcfg = all_cfg['dataset']
    cfg = copy.deepcopy(dcfg)
    cfg.update(dcfg.get('train', {}))

    transform = build_transfrom(cfg)

    root = cfg['data_root']
    sup = ORSSDDataset(
        root, cfg['labeled_list'], transform, 'train_l',
        repeat_to=None
    )
    unsup = ORSSDDataset(
        root, cfg['unlabeled_list'], transform, 'train_u'
    )

    assert len(sup.ids) > 0 and len(unsup.ids) > 0
    sup.repeat_to = len(unsup.ids)
    assert len(sup) == len(unsup) == len(unsup.ids)

    def make_loader(dataset):
        sampler = DistributedSampler(
            dataset, shuffle=True, seed=seed
        )
        return DataLoader(
            dataset,
            batch_size=cfg['batch_size'],
            sampler=sampler,
            num_workers=cfg.get('workers', 2),
            pin_memory=True,
            drop_last=True
        )

    return make_loader(sup), make_loader(unsup)


def build_orssd_val_loader(all_cfg):
    dcfg = all_cfg['dataset']
    cfg = copy.deepcopy(dcfg)
    cfg.update(dcfg.get('val', {}))

    # Val: original resolution, no random augmentation/crop.
    for key in (
        'crop', 'resize', 'rand_resize', 'rand_rotation',
        'GaussianBlur', 'flip'
    ):
        cfg.pop(key, None)

    transform = build_transfrom(cfg)

    dataset = ORSSDDataset(
        cfg['data_root'],
        cfg['data_list'],
        transform,
        'val'
    )

    assert len(dataset) > 0, len(dataset)

    sampler = DistributedSampler(
        dataset, shuffle=False, drop_last=False
    )

    return DataLoader(
        dataset,
        batch_size=1,
        sampler=sampler,
        num_workers=cfg.get('workers', 2),
        pin_memory=True,
        drop_last=False
    )
