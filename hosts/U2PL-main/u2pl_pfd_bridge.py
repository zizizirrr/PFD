"""Non-invasive U2PL / PFD bridge.

Insert a 256-channel PFD into the 512-channel fused feature immediately before
DeepLabV3+ classifier. The original EMA Teacher is permanently frozen.
An identity-initialized adapter ensures OFF/ON parity prior to loading PFD.

The PFD implementation is supplied as `refiner` and must accept a Bx256xHxW
feature tensor and return a same-shaped tensor. Optionally accept a second
`prob_fg` tensor (Bx1xHxW) via a custom adapter.
"""
from contextlib import contextmanager
import torch
from torch import nn
import torch.nn.functional as F


class U2PLPFDAdapter(nn.Module):
    def __init__(self, host: nn.Module, refiner: nn.Module, alpha: float = 0.3):
        super().__init__()
        self.host = host
        self.refiner = refiner
        self.alpha = float(alpha)
        self.enabled = True
        self.input_projection = nn.Conv2d(512, 256, kernel_size=1)
        self.output_projection = nn.Conv2d(256, 512, kernel_size=1, bias=False)
        nn.init.zeros_(self.output_projection.weight)

        for parameter in self.host.parameters():
            parameter.requires_grad_(False)
        self.host.eval()

        # Call refiner once per forward at the classifier input. Works whether
        # host is bare ModelBuilder or DDP-wrapped ModelBuilder.
        inner = self.host.module if hasattr(self.host, 'module') else self.host
        if not hasattr(inner.decoder, 'classifier'):
            raise ValueError('Expected DeepLabV3+ decoder.classifier')
        self._hook_handle = inner.decoder.classifier.register_forward_pre_hook(self._inject)
        self._last_fusion_shape = None
        self._last_residual_norm = None

    def _inject(self, classifier, inputs):
        if len(inputs) != 1:
            raise RuntimeError('Unexpected U2PL classifier arguments')
        fusion = inputs[0]
        if fusion.ndim != 4 or fusion.size(1) != 512:
            raise RuntimeError('Expected Bx512xHxW fused feature, got {}'.format(tuple(fusion.shape)))
        self._last_fusion_shape = tuple(fusion.shape)
        if not self.enabled or self.alpha == 0:
            return None  # exact original classifier input
        z = self.input_projection(fusion)

        # Obtain genuine frozen U2PL baseline logits.
        # Bypass this classifier's pre-hook to prevent recursion.
        with torch.no_grad():
            baseline_logits = classifier.forward(fusion.detach())

        def frozen_classifier_proxy(_features_256):
            return baseline_logits

        z_hat = self.refiner(
            z,
            classifier=frozen_classifier_proxy,
        )
        if isinstance(z_hat, (tuple, list)):
            z_hat = z_hat[0]
        if z_hat.shape != z.shape:
            raise RuntimeError('PFD output must match 256-D input: {} vs {}'.format(tuple(z_hat.shape), tuple(z.shape)))
        delta = self.output_projection(z_hat - z)
        self._last_residual_norm = delta.detach().float().abs().mean().item()
        return (fusion + self.alpha * delta,)

    def forward(self, x):
        # No torch.no_grad(): gradients must flow from frozen classifier to adapter/refiner.
        return self.host(x)

    def train(self, mode=True):
        super().train(mode)
        self.host.eval()  # prevents BN running-stat update and dropout in teacher
        return self

    @contextmanager
    def no_refinement(self):
        prev = self.enabled
        self.enabled = False
        try:
            yield self
        finally:
            self.enabled = prev

    def adapter_state_dict(self):
        return {
            'input_projection': self.input_projection.state_dict(),
            'output_projection': self.output_projection.state_dict(),
            'refiner': self.refiner.state_dict(),
            'alpha': self.alpha,
        }

    def load_adapter_state_dict(self, state):
        self.input_projection.load_state_dict(state['input_projection'], strict=True)
        self.output_projection.load_state_dict(state['output_projection'], strict=True)
        self.refiner.load_state_dict(state['refiner'], strict=True)
        self.alpha = float(state['alpha'])

    def close(self):
        self._hook_handle.remove()


def build_ema_teacher(config, checkpoint, device='cuda'):
    """Load the saved DDP teacher_state into a bare ModelBuilder strictly."""
    import yaml
    from u2pl.models.model_helper import ModelBuilder
    with open(config, 'r') as f:
        cfg = yaml.safe_load(f)
    host = ModelBuilder(cfg['net']).to(device)
    ckpt = torch.load(checkpoint, map_location='cpu')
    state = ckpt['teacher_state']
    state = {k[7:] if k.startswith('module.') else k: v for k,v in state.items()}
    host.load_state_dict(state, strict=True)
    host.eval()
    return host, cfg
