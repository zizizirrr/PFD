import torch
import torch.nn as nn
import torch.nn.functional as F

from model.semseg.deeplabv3plus import DeepLabV3Plus


class FrozenCorrMatch(nn.Module):
    def __init__(self, cfg, checkpoint):
        super().__init__()

        cfg = dict(cfg)
        cfg["pretrain"] = False

        self.host = DeepLabV3Plus(cfg)

        state = torch.load(checkpoint, map_location="cpu")
        if isinstance(state, dict) and "model" in state:
            state = state["model"]

        state = {
            k[7:] if k.startswith("module.") else k: v
            for k, v in state.items()
        }

        self.host.load_state_dict(state, strict=True)

        for p in self.host.parameters():
            p.requires_grad_(False)

        self.host.eval()
        print("[HOST] CorrMatch checkpoint loaded strictly")
        print("[HOST] All parameters frozen")

    def train(self, mode=True):
        super().train(False)
        self.host.eval()
        return self

    def extract_features(self, x):
        with torch.no_grad():
            feats = self.host.backbone.base_forward(x)
            c1, c4 = feats[0], feats[-1]
            features = self.host._decode(c1, c4)
        return features.detach()

    @property
    def classifier(self):
        return self.host.classifier

    def classify(self, features, output_size):
        logits = self.host.classifier(features)
        return F.interpolate(
            logits,
            size=output_size,
            mode="bilinear",
            align_corners=True
        )

    def forward(self, x):
        return self.host(x)["out"]
