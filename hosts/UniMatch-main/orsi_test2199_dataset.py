"""Read-only ORSI-4199 official Test2199 Dataset for PFD ablation evaluation."""
from pathlib import Path
import numpy as np
from PIL import Image
from torch.utils.data import Dataset
from dataset.transform import normalize


class ORSITest2199(Dataset):
    def __init__(self, dataset_root, test_list, expected=2199):
        self.root = Path(dataset_root).expanduser().resolve()
        manifest = Path(test_list).expanduser().resolve()
        if not manifest.is_file():
            raise FileNotFoundError('Test2199 manifest missing: {}'.format(manifest))
        if not (self.root / 'Test' / 'Image').is_dir() or not (self.root / 'Test' / 'GT').is_dir():
            raise FileNotFoundError('Test/Image or Test/GT missing under {}'.format(self.root))
        self.pairs = []
        seen = set()
        for n, line in enumerate(manifest.read_text().splitlines(), 1):
            line = line.strip()
            if not line:
                continue
            marker = " Test/GT/"
            if line.count(marker) != 1:
                raise ValueError(
                    "Invalid Test image/GT pair at line {}: {}".format(n, line)
                )
            image_path, gt_path = line.split(marker, 1)
            parts = [image_path, "Test/GT/" + gt_path]
            if len(parts) != 2:
                raise ValueError('Test list line {} must be image/GT pair: {}'.format(n, line))
            im, gt = (Path(x) for x in parts)
            if im.is_absolute() or gt.is_absolute() or '..' in im.parts or '..' in gt.parts:
                raise ValueError('Test paths must be safe relative paths: {}'.format(line))
            if im.parts[:2] != ('Test', 'Image') or gt.parts[:2] != ('Test', 'GT'):
                raise ValueError('Test2199 list must refer only to Test/Image and Test/GT: {}'.format(line))
            if im.stem != gt.stem or im.stem in seen:
                raise ValueError('Mismatched or repeated Test stem: {}'.format(line))
            full_im, full_gt = self.root / im, self.root / gt
            if not full_im.is_file() or not full_gt.is_file():
                raise FileNotFoundError('Test pair missing: {}'.format(line))
            seen.add(im.stem)
            self.pairs.append((full_im, full_gt, line))
        if len(self.pairs) != expected:
            raise ValueError('Expected {} Test pairs, found {}'.format(expected, len(self.pairs)))
        print('[TEST2199] Verified {} paired Test samples in {}'.format(len(self.pairs), self.root), flush=True)

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        im, gt, line = self.pairs[idx]
        image = Image.open(im).convert('RGB')
        arr = np.asarray(Image.open(gt).convert('L'))
        # Binary GT: handles 0/1 or 0/255, without changing the source files.
        if arr.max() <= 1:
            mask = arr.astype(np.uint8)
        else:
            mask = (arr > 127).astype(np.uint8)
        x, y = normalize(image, Image.fromarray(mask))
        return x, y, line
