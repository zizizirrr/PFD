import torch
from torch import nn
import torch.nn.functional as F

from model.semseg.deeplabv3plus import DeepLabV3Plus


class STPPFrozenHost(nn.Module):
    def __init__(self, checkpoint, backbone='resnet101', nclass=2):
        super().__init__()

        self.host = DeepLabV3Plus(backbone, nclass)

        state = torch.load(checkpoint, map_location='cpu')

        if isinstance(state, dict) and 'model' in state:
            state = state['model']

        state = {
            k[7:] if k.startswith('module.') else k: v
            for k, v in state.items()
        }

        self.host.load_state_dict(state, strict=True)

        for p in self.host.parameters():
            p.requires_grad_(False)

        self.host.eval()

    def train(self, mode=True):
        super().train(False)
        self.host.eval()
        return self

    def forward(self, x):
        return self.host(x)

    @torch.no_grad()
    def extract_features(self, x):
        captured = []

        def hook(module, inputs):
            captured.append(inputs[0].detach())

        handle = self.host.classifier.register_forward_pre_hook(hook)

        try:
            self.host(x)
        finally:
            handle.remove()

        assert len(captured) == 1
        assert captured[0].shape[1] == 256

        return captured[0]

    def classify(self, features, output_size):
        logits = self.host.classifier(features)

        return F.interpolate(
            logits,
            size=output_size,
            mode='bilinear',
            align_corners=True
        )

    @property
    def classifier(self):
        return self.host.classifier
