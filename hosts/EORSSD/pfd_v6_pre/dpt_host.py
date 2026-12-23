"""DPT / DINOv2 host for PFD v6.

PFD v6 itself is channel-agnostic -- ``PFD(channels=...)`` sizes both the
prototype bank and the denoiser.  What it asks of a host is exactly two things:

  * ``extract_features(x) -> [B, C, h, w]`` -- the frozen feature map,
  * ``classifier(features) -> logits``      -- the frozen head that consumes
    that same map, used for the CE/dice losses, the baseline-protection loss
    and the entropy/boundary channels of the refine gate.

UniMatch-v2's ``DPT`` already exposes both (``DPT.extract_features`` and
``DPT.classify``); this module only wraps it and handles the import, because
two *different* packages are both called ``model``:

  * ``PFD_v6_recovered/model``      -- DeepLabV3+, used by ``model/pfd.py``
  * ``UniMatch-main-/uni_match_v2/model`` -- DPT + DINOv2

The order below is deliberate and load-bearing:

  1. this repo on ``sys.path`` first, then ``import dataset.transform`` so the
     top-level ``dataset`` package binds to this repo (UniMatch-v2 has its own
     ``dataset`` with different semantics);
  2. only then put the UniMatch-v2 root on ``sys.path`` so ``model`` resolves
     to its DPT tree;
  3. ``model/pfd.py`` is loaded by file path, never as ``model.pfd``, so it
     cannot drag in this repo's ``model`` package and shadow step 2.

``assert_sane_imports()`` verifies all three before a run starts.
"""

import importlib.util
import sys
from pathlib import Path

import torch
import torch.nn as nn

PROJECT_ROOT = Path(__file__).resolve().parent.parent
V2_ROOT = Path('/mnt/0C02D5D83B2F1942/UniMatch-main-/uni_match_v2')

# Mirrors UniMatch-v2's own ``model_configs`` table (supervised.py / dpt.py).
DPT_CONFIGS = {
    'small': {'encoder_size': 'small', 'features': 64,
              'out_channels': [48, 96, 192, 384]},
    'base': {'encoder_size': 'base', 'features': 128,
             'out_channels': [96, 192, 384, 768]},
    'large': {'encoder_size': 'large', 'features': 256,
              'out_channels': [256, 512, 1024, 1024]},
    'giant': {'encoder_size': 'giant', 'features': 384,
              'out_channels': [1536, 1536, 1536, 1536]},
}


def _bootstrap():
    if str(PROJECT_ROOT) not in sys.path:
        sys.path.insert(0, str(PROJECT_ROOT))
    # Bind ``dataset.transform`` to *this* repo before the UniMatch-v2 root is
    # visible: both trees have a ``dataset/transform.py`` and both are
    # namespace packages, so the first one on ``sys.path`` wins.
    import dataset.transform  # noqa: F401
    if str(V2_ROOT) not in sys.path:
        sys.path.insert(0, str(V2_ROOT))


_bootstrap()

from model.semseg.dpt import DPT  # noqa: E402


def load_pfd_class():
    """Load ``model/pfd.py`` by path, bypassing this repo's ``model`` package."""
    spec = importlib.util.spec_from_file_location(
        'pfd_v6_model', PROJECT_ROOT / 'model' / 'pfd.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.PFD


def _module_file(name):
    return Path(sys.modules[name].__file__).resolve()


def assert_sane_imports():
    """Fail loudly if namespace-package merging picked the wrong copy."""
    checks = [
        ('model.semseg.dpt', V2_ROOT, 'UniMatch-v2 DPT encoder'),
        ('dataset.transform', PROJECT_ROOT, 'PFD v6 transforms'),
    ]
    for name, root, label in checks:
        path = _module_file(name)
        if not str(path).startswith(str(root)):
            raise RuntimeError(
                '{} resolved to {} instead of the {} tree at {}.'.format(
                    name, path, label, root))


class DPTHost(nn.Module):
    """Frozen DINOv2-Base + DPT host exposing PFD v6's two-method contract."""

    def __init__(self, encoder_size='base', nclass=2):
        super().__init__()
        self.model = DPT(**DPT_CONFIGS[encoder_size], nclass=nclass)

    def load_frozen(self, checkpoint, device):
        ckpt = torch.load(checkpoint, map_location='cpu', weights_only=False)
        state = {
            (k[len('module.'):] if k.startswith('module.') else k): v
            for k, v in ckpt['model'].items()
        }
        missing, unexpected = self.model.load_state_dict(state, strict=False)
        if missing:
            raise RuntimeError(
                'Checkpoint is missing host tensors: {}'.format(missing[:10]))
        if unexpected:
            print(
                'DPT host | ignored {} unexpected tensor(s) (e.g. {})'.format(
                    len(unexpected), ', '.join(unexpected[:3])),
                flush=True)
        self.to(device).eval()
        for parameter in self.parameters():
            parameter.requires_grad_(False)
        return ckpt.get('epoch'), ckpt.get('previous_best')

    @property
    def channels(self):
        return DPT_CONFIGS[self.model.encoder_size]['features']

    def extract_features(self, images):
        return self.model.extract_features(images)

    def classifier(self, features):
        return self.model.classify(features)
