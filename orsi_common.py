"""Read-only ORSI-4199 test data and unified binary segmentation/SOD metrics."""
import csv
import json
from pathlib import Path
import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision.transforms import functional as TF
from py_sod_metrics import Smeasure, Fmeasure, Emeasure, MAE

ROOT = Path('../UniMatch-main/dataset/ORSI-4199')
VALID_EXT = {'.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff'}

def pairs(root=ROOT, expected=2199):
    root = Path(root).resolve()
    if not (root / 'Test/Image').is_dir() or not (root / 'Test/GT').is_dir():
        raise FileNotFoundError('Expected existing Test/Image and Test/GT under {}'.format(root))
    def listing(sub):
        result = {}
        for p in (root / sub).iterdir():
            if p.is_file() and p.suffix.lower() in VALID_EXT:
                if p.stem in result: raise ValueError('Duplicate stem {} in {}'.format(p.stem, sub))
                result[p.stem] = p
        return result
    images, masks = listing('Test/Image'), listing('Test/GT')
    if images.keys() != masks.keys():
        raise ValueError('Image/GT mismatch: images only {} GT only {}'.format(sorted(images.keys()-masks.keys())[:5], sorted(masks.keys()-images.keys())[:5]))
    if len(images) != expected:
        raise ValueError('Expected {} images, found {}'.format(expected, len(images)))
    return [(images[k], masks[k]) for k in sorted(images.keys(), key=lambda s:(not s.isdigit(), int(s) if s.isdigit() else s))]

class ORSITest(Dataset):
    def __init__(self, root=ROOT, expected=2199, normalizer="native"):
        self.items = pairs(root, expected)
        self.normalizer = normalizer
    def __len__(self): return len(self.items)
    def __getitem__(self, i):
        image_path, gt_path = self.items[i]
        with Image.open(image_path) as im: image = im.convert('RGB')
        with Image.open(gt_path) as m:
            gt = np.asarray(m.convert('L')).copy()

        if gt.shape != (image.height, image.width):
            raise ValueError(
                'GT shape mismatch: {}'.format(gt_path)
            )

        # Binarize GT in memory only. Original files stay unchanged.
        gt = (gt > 127).astype(np.uint8)
        mask = torch.from_numpy(gt.astype(np.int64))
        if self.normalizer == 'native':
            # Reuse each repository's original validation normalization.
            from dataset.transform import normalize
            x, native_mask = normalize(image, Image.fromarray(gt))
            if not torch.equal(native_mask.long(), mask):
                raise ValueError('Native validation transform changes binary labels')
        elif self.normalizer == 'imagenet':
            # U2PL: dataset config mean/std in 0..255 = ImageNet normalization.
            x = TF.normalize(TF.to_tensor(image), mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225])
        else:
            raise ValueError('Unsupported normalizer: '+self.normalizer)
        return x, mask, image_path.stem

class Scores:
    def __init__(self):
        self.sm, self.fm, self.em, self.mae = Smeasure(), Fmeasure(), Emeasure(), MAE()
        self.hist = np.zeros((2,2), np.int64)
        self.count = 0
    def add(self, logits, mask):
        import torch.nn.functional as F
        if logits.ndim != 4 or logits.shape[0] != 1 or logits.shape[1] != 2: raise ValueError('Expected 1x2xHxW logits')
        if mask.ndim != 2: raise ValueError('Expected HxW mask')
        if logits.shape[-2:] != mask.shape:
            logits = F.interpolate(logits, size=mask.shape, mode='bilinear', align_corners=True)
        prob = logits.softmax(dim=1)[0,1].float().detach().cpu().numpy()
        pred = logits.argmax(dim=1)[0].detach().cpu().numpy()
        gt = mask.detach().cpu().numpy().astype(np.uint8)
        if not np.isfinite(prob).all() or not set(np.unique(gt)).issubset({0,1}): raise ValueError('Nonfinite probs or invalid GT')
        self.hist += np.bincount((2 * gt.astype(np.int64) + pred.astype(np.int64)).ravel(), minlength=4).reshape(2,2)
        s = np.clip(np.rint(prob * 255),0,255).astype(np.uint8)
        gt255 = gt * 255
        for m in (self.sm, self.fm, self.em, self.mae): m.step(s, gt255)
        self.count += 1
    def result(self):
        intersection = np.diag(self.hist).astype(float)
        union = self.hist.sum(0) + self.hist.sum(1) - np.diag(self.hist)
        if np.any(union == 0): raise ValueError('Absent class in entire test set')
        iou = intersection / union
        return dict(Images=self.count, BG_IoU=float(iou[0]), FG_IoU=float(iou[1]), mIoU=float(iou.mean()),
                    S_alpha=float(self.sm.get_results()['sm']), maxF_beta=float(self.fm.get_results()['fm']['curve'].max()),
                    E_phi_max=float(self.em.get_results()['em']['curve'].max()), MAE=float(self.mae.get_results()['mae']), confusion_matrix=self.hist.tolist())

KEYS = ['BG_IoU','FG_IoU','mIoU','S_alpha','maxF_beta','E_phi_max','MAE']

def save_result(output, name, baseline, enhanced, paths, expected=2199):
    if baseline.count != expected or enhanced.count != expected: raise RuntimeError('Wrong number of test cases')
    off, on = baseline.result(), enhanced.result()
    delta = {k:on[k]-off[k] for k in KEYS}
    o=Path(output); o.mkdir(parents=True,exist_ok=True)
    report=dict(dataset='ORSI-4199',split='Test (original untouched)',framework=name,images=expected,
                checkpoints=paths,Baseline=off,PFD_v6=on,Delta_PFD_minus_Baseline=delta)
    (o/'metrics.json').write_text(json.dumps(report,indent=2,ensure_ascii=False)+'\n')
    with (o/'metrics.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=['Framework','Method','Images']+KEYS);w.writeheader()
        for method, r in [('Baseline',off),('PFD_v6',on),('Delta',delta)]:
            row=dict(Framework=name,Method=method,Images=expected if method!='Delta' else '')
            row.update({k:r[k] for k in KEYS});w.writerow(row)
    for k in KEYS:
        mul=100 if k.endswith('IoU') or k=='mIoU' else 1
        unit=' pp' if mul==100 else ''
        print('{}: OFF={:.6f}, ON={:.6f}, Delta={:+.6f}{}'.format(k,off[k]*mul,on[k]*mul,delta[k]*mul,unit),flush=True)
    print('[SAVED]',str(o/'metrics.json'),flush=True)
