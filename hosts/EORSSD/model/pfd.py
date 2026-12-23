import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class PrototypeBank(nn.Module):
    """EMA prototype bank updated using labeled pixels only."""

    def __init__(self, num_classes=2, num_prototypes=4,
                 channels=256, momentum=0.99):
        super().__init__()
        self.num_classes = num_classes
        self.num_prototypes = num_prototypes
        self.channels = channels
        self.momentum = momentum

        self.register_buffer(
            'prototypes',
            torch.zeros(num_classes, num_prototypes, channels)
        )
        self.register_buffer(
            'initialized',
            torch.zeros(num_classes, num_prototypes, dtype=torch.bool)
        )

    @torch.no_grad()
    def update(self, features, masks, max_pixels=200000):
        """features: [B,C,H,W], masks: [B,H,W], 255 ignored."""
        b, c, h, w = features.shape
        masks = F.interpolate(
            masks.unsqueeze(1).float(),
            size=(h, w),
            mode='nearest'
        ).squeeze(1).long()

        feats = features.detach().float().permute(
            0, 2, 3, 1
        ).reshape(-1, c)

        labels = masks.reshape(-1)
        valid = (labels >= 0) & (labels < self.num_classes)
        feats = feats[valid]
        labels = labels[valid]

        if feats.numel() == 0:
            return

        if feats.shape[0] > max_pixels:
            ids = torch.randperm(
                feats.shape[0], device=feats.device
            )[:max_pixels]
            feats = feats[ids]
            labels = labels[ids]

        feats = F.normalize(feats, dim=1)

        for cls in range(self.num_classes):
            cls_feats = feats[labels == cls]
            if cls_feats.shape[0] == 0:
                continue

            uninit = (~self.initialized[cls]).nonzero(
                as_tuple=True
            )[0]

            if len(uninit) > 0:
                n = min(len(uninit), cls_feats.shape[0])
                select = torch.randperm(
                    cls_feats.shape[0],
                    device=cls_feats.device
                )[:n]

                self.prototypes[cls, uninit[:n]] = cls_feats[select]
                self.initialized[cls, uninit[:n]] = True

            valid_slots = self.initialized[cls].nonzero(
                as_tuple=True
            )[0]

            p = F.normalize(
                self.prototypes[cls, valid_slots], dim=-1
            )

            assignment = (
                cls_feats @ p.T
            ).argmax(dim=1)

            for j, slot in enumerate(valid_slots):
                selected = cls_feats[assignment == j]
                if selected.shape[0] == 0:
                    continue

                mean = F.normalize(
                    selected.mean(dim=0), dim=0
                )
                old = self.prototypes[cls, slot]
                updated = self.momentum * old + (
                    1 - self.momentum
                ) * mean

                self.prototypes[cls, slot] = F.normalize(
                    updated, dim=0
                )

    def retrieve(self, features, topk=2, temperature=0.1):
        """Return prototype conditioning map [B,C,H,W]."""
        b, c, h, w = features.shape
        flat = features.float().permute(
            0, 2, 3, 1
        ).reshape(-1, c)
        flat = F.normalize(flat, dim=-1)

        p = self.prototypes.reshape(-1, c)
        valid = self.initialized.reshape(-1)

        if not bool(valid.any()):
            return torch.zeros_like(features)

        p = F.normalize(p[valid], dim=-1)
        similarity = flat @ p.T

        k = min(topk, p.shape[0])
        values, indices = similarity.topk(k, dim=-1)

        weights = F.softmax(
            values / temperature, dim=-1
        )

        selected = p[indices]
        condition = (
            selected * weights.unsqueeze(-1)
        ).sum(dim=1)

        return condition.reshape(
            b, h, w, c
        ).permute(0, 3, 1, 2).to(features.dtype)


class FiLMBlock(nn.Module):
    def __init__(self, channels=128, cond_channels=256):
        super().__init__()
        self.norm = nn.GroupNorm(16, channels)
        self.conv = nn.Conv2d(
            channels, channels, 3, padding=1
        )
        self.film = nn.Conv2d(
            cond_channels, channels * 2, 1
        )

    def forward(self, x, condition):
        gamma, beta = self.film(condition).chunk(2, dim=1)
        y = self.norm(x)
        y = y * (1 + gamma) + beta
        y = self.conv(F.silu(y))
        return x + y


class ConditionalDenoiser(nn.Module):
    def __init__(self, channels=256, hidden=128, depth=6):
        super().__init__()
        self.input_proj = nn.Conv2d(
            channels, hidden, 3, padding=1
        )
        self.cond_proj = nn.Conv2d(
            channels, channels, 1
        )
        self.time_proj = nn.Sequential(
            nn.Linear(1, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden)
        )
        self.blocks = nn.ModuleList([
            FiLMBlock(hidden, channels)
            for _ in range(depth)
        ])
        self.output = nn.Conv2d(
            hidden, channels, 3, padding=1
        )

        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    def forward(self, x, timestep, condition):
        b = x.shape[0]
        t = torch.as_tensor(
            timestep, device=x.device, dtype=x.dtype
        ).reshape(1, 1).expand(b, 1) / 30.0

        h = self.input_proj(x)
        h = h + self.time_proj(t).view(b, -1, 1, 1)

        cond = self.cond_proj(condition)

        for block in self.blocks:
            h = block(h, cond)

        return self.output(F.silu(h))


def _restore_fixed_gate(gate, incompatible_keys):
    """Restore constant logits after loading even a legacy learned gate."""
    nn.init.zeros_(gate[-1].weight)
    nn.init.constant_(gate[-1].bias, -1.0)
    gate.requires_grad_(False)


FIXED_GATE = 0.16


class PFD(nn.Module):
    """Prototype-guided feature diffusion refinement."""

    def __init__(self, channels=256, num_classes=2,
                 num_prototypes=4, alpha=0.3,
                 timesteps=30, ddim_steps=(25, 12, 0),
                 use_prototype_conditioning=True,
                 use_reliability_gate=True,
                 use_residual_refinement=True, fixed_gate=FIXED_GATE):
        super().__init__()

        # Keep the legacy multiplier for reproducing the original training runs.
        self.alpha = alpha
        self.fixed_gate = None if fixed_gate is None else float(fixed_gate)
        if self.fixed_gate is not None and not 0.0 <= self.fixed_gate <= 1.0:
            raise ValueError("fixed_gate must be in [0, 1] or None")
        self.timesteps = timesteps
        self.ddim_steps = tuple(ddim_steps)

        # Component switches.  All default to True, so every existing
        # legacy checkpoint loads strictly; the ablation runner flips
        # exactly one of them per run.
        self.use_prototype_conditioning = bool(use_prototype_conditioning)
        self.use_reliability_gate = bool(use_reliability_gate)
        self.use_residual_refinement = bool(use_residual_refinement)

        self.bank = PrototypeBank(
            num_classes=num_classes,
            num_prototypes=num_prototypes,
            channels=channels
        )

        self.denoiser = ConditionalDenoiser(
            channels=channels
        )

        # Fixed gate with legacy checkpoint keys.
        self.refine_gate = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1),
            nn.SiLU(),
            nn.Conv2d(32, 1, 1)
        )
        _restore_fixed_gate(self.refine_gate, None)
        self.refine_gate.register_load_state_dict_post_hook(_restore_fixed_gate)

        beta = torch.linspace(
            0.0001, 0.02, timesteps
        )
        alphas_bar = torch.cumprod(1 - beta, dim=0)

        self.register_buffer('alphas_bar', alphas_bar)

    def q_sample(self, x0, t, noise):
        a = self.alphas_bar[t]
        return (
            a.sqrt() * x0 +
            (1 - a).sqrt() * noise
        )

    def diffusion_loss(self, features):
        """Noise prediction loss; source features remain detached."""
        x0 = features.detach()
        t = torch.randint(
            0, self.timesteps, (1,),
            device=x0.device
        ).item()

        noise = torch.randn_like(x0)
        xt = self.q_sample(x0, t, noise)

        if self.use_prototype_conditioning:
            condition = self.bank.retrieve(x0).detach()
        else:
            condition = torch.zeros_like(x0)
        predicted_noise = self.denoiser(
            xt, t, condition
        )

        return F.mse_loss(predicted_noise, noise)

    def refine(self, features, classifier=None):
        """Deterministic prototype-guided three-step DDIM."""
        features = features.detach()

        if not self.use_residual_refinement:
            # A3 ablation: no residual correction, the coarse features are
            # returned unchanged.
            return features

        if self.use_prototype_conditioning:
            condition = self.bank.retrieve(features).detach()
        else:
            # A1 ablation: no prototype conditioning anywhere -- neither the
            # denoiser conditioning nor the prototype-derived initial noise.
            condition = torch.zeros_like(features)

        steps = self.ddim_steps
        t_start = steps[0]
        a_start = self.alphas_bar[t_start]

        # Deterministic structured initial perturbation.
        # No random sampling during validation or inference.
        if self.use_prototype_conditioning:
            residual = features.float() - condition.float()
            residual = residual - residual.mean(
                dim=(1, 2, 3), keepdim=True
            )
            residual = residual / residual.flatten(1).std(
                dim=1, keepdim=True
            ).view(-1, 1, 1, 1).clamp_min(1e-6)

            initial_noise = (
                0.25 * residual.clamp(-3.0, 3.0)
            ).to(features.dtype)
        else:
            initial_noise = torch.zeros_like(features)

        x = (
            a_start.sqrt() * features +
            (1 - a_start).sqrt() * initial_noise
        )

        for i, t in enumerate(steps):
            a_t = self.alphas_bar[t]
            eps = self.denoiser(x, t, condition)

            x0 = (
                x - (1 - a_t).sqrt() * eps
            ) / a_t.sqrt()

            if i + 1 < len(steps):
                a_next = self.alphas_bar[steps[i + 1]]
                x = (
                    a_next.sqrt() * x0 +
                    (1 - a_next).sqrt() * eps
                )
            else:
                x = x0

        delta = x - features

        # The fixed coefficient is the entire residual scale. Bypass both
        # the spatial gate and the legacy alpha multiplier.
        if self.fixed_gate is not None:
            return features + self.fixed_gate * delta

        if classifier is None:
            raise ValueError(
                "PFD v6 requires the frozen baseline classifier"
            )

        if not self.use_reliability_gate:
            # A2 ablation: no reliability filtering, apply the residual
            # correction at full strength everywhere.
            return features + self.alpha * delta

        with torch.no_grad():
            logits = classifier(features)
            probs = logits.softmax(dim=1)

            # Normalized predictive uncertainty: [B,1,H,W].
            entropy = -(
                probs * probs.clamp_min(1e-8).log()
            ).sum(dim=1, keepdim=True)
            entropy = entropy / math.log(probs.shape[1])

            # Soft prediction boundary response.
            fg = probs[:, 1:2]
            smooth = F.avg_pool2d(
                fg, kernel_size=3, stride=1, padding=1
            )
            boundary = (fg - smooth).abs()
            boundary = boundary / boundary.amax(
                dim=(2, 3), keepdim=True
            ).clamp_min(1e-6)

        # Magnitude of proposed feature correction.
        magnitude = delta.detach().float().square().mean(
            dim=1, keepdim=True
        ).sqrt()

        magnitude = magnitude / magnitude.mean(
            dim=(2, 3), keepdim=True
        ).clamp_min(1e-6)
        magnitude = magnitude.clamp(0, 5) / 5.0

        gate_input = torch.cat(
            [entropy, boundary, magnitude], dim=1
        ).to(features.dtype)

        gate = torch.sigmoid(self.refine_gate(gate_input))

        return features + self.alpha * gate * delta

    def forward(self, features, classifier=None):
        return self.refine(features, classifier=classifier)
