import torch
import torch.nn as nn

from pfd_migration.pfd import FIXED_GATE, PFD
from u2pl_pfd_bridge import (
    U2PLPFDAdapter,
    build_ema_teacher,
)


class OriginalPFDRefiner(nn.Module):
    """Wrap original PFD v6 without replacing its architecture."""

    def __init__(self, fixed_gate=FIXED_GATE):
        super().__init__()
        self.pfd = PFD(
            channels=256,
            num_classes=2,
            num_prototypes=4,
            fixed_gate=fixed_gate,
            timesteps=30,
            ddim_steps=(25, 12, 0),
        )

    def forward(self, features, classifier=None):
        if features.ndim != 4 or features.shape[1] != 256:
            raise RuntimeError(
                f"Expected Bx256xHxW, got {tuple(features.shape)}"
            )

        refined = self.pfd.refine(
            features,
            classifier=classifier,
        )

        if not torch.is_tensor(refined):
            raise TypeError(
                "PFD.refine must return a tensor. "
                f"Received: {type(refined)}"
            )

        if refined.shape != features.shape:
            raise RuntimeError(
                "PFD output shape mismatch: "
                f"{tuple(refined.shape)} != {tuple(features.shape)}"
            )

        return refined


def build_u2pl_pfd(config, checkpoint, device="cuda", fixed_gate=FIXED_GATE):
    host, cfg = build_ema_teacher(
        config, checkpoint, device=device
    )

    refiner = OriginalPFDRefiner(fixed_gate=fixed_gate).to(device)

    model = U2PLPFDAdapter(
        host=host,
        refiner=refiner,
        alpha=0.3,  # Independent outer projection scale restored from the adapter.
    ).to(device)

    return model, cfg
