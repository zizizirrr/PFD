import torch
import torch.nn as nn
import torch.nn.functional as F

from model.semseg.dpt import DPT


class FrozenUniMatchV2(nn.Module):
    def __init__(self, checkpoint):
        super().__init__()

        self.host = DPT(
            encoder_size='small',
            nclass=2,
            features=64,
            out_channels=[48, 96, 192, 384]
        )

        ckpt = torch.load(checkpoint, map_location='cpu')
        assert 'epoch' in ckpt, 'Checkpoint missing epoch'
        print('[HOST] Checkpoint epoch:', ckpt['epoch'], flush=True)
        assert 'model' in ckpt

        state = {
            k[7:] if k.startswith('module.') else k: v
            for k, v in ckpt['model'].items()
        }

        self.host.load_state_dict(state, strict=True)

        for p in self.host.parameters():
            p.requires_grad_(False)

        self.host.eval()

        print('[HOST] Student checkpoint loaded strictly')
        print('[HOST] All backbone and DPT parameters frozen')

    def train(self, mode=True):
        super().train(False)
        self.host.eval()
        return self

    def forward(self, x):
        return self.host(x)

    def extract_features(self, x):
        captured = []

        # Capture the 64-channel feature immediately before
        # the frozen DPT segmentation output layers.
        def capture(module, inputs):
            captured.append(inputs[0].detach())

        handle = self.host.head.scratch.output_conv[0].register_forward_pre_hook(
            capture
        )

        try:
            with torch.no_grad():
                self.host(x)
        finally:
            handle.remove()

        assert len(captured) == 1
        features = captured[0]
        assert features.shape[1] == 64

        return features

    @staticmethod
    def to_pfd(features):
        assert features.shape[1] == 64
        return features.repeat_interleave(4, dim=1)

    @staticmethod
    def from_pfd(features):
        b, c, h, w = features.shape
        assert c == 256
        return features.reshape(b, 64, 4, h, w).mean(dim=2)

    def classify(self, features, output_size):
        assert features.shape[1] == 64

        logits = self.host.head.scratch.output_conv(features)

        return F.interpolate(
            logits,
            size=output_size,
            mode='bilinear',
            align_corners=True
        )

    def classify_pfd(self, features, output_size):
        restored = self.from_pfd(features)
        return self.classify(restored, output_size)
