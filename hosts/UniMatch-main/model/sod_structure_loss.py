import torch
import torch.nn as nn
import torch.nn.functional as F


class SODStructureLoss(nn.Module):
    def __init__(self, kernel_size=31):
        super().__init__()
        self.kernel_size = kernel_size

    def forward(self, logits, masks):
        """
        logits: [B, 2, H, W]
        masks:  [B, H, W], 0/1/255
        """

        logits = F.interpolate(
            logits,
            size=masks.shape[-2:],
            mode='bilinear',
            align_corners=True
        )

        valid = (masks != 255).unsqueeze(1).float()
        gt = (masks == 1).unsqueeze(1).float()

        # Boundary-aware weighting
        k = self.kernel_size

        local_fg = F.avg_pool2d(
            gt * valid, k, stride=1, padding=k // 2
        )
        local_valid = F.avg_pool2d(
            valid, k, stride=1, padding=k // 2
        ).clamp_min(1e-6)

        local_mean = local_fg / local_valid

        weight = 1.0 + 5.0 * torch.abs(
            local_mean - gt
        )
        weight = weight * valid

        # Foreground logit
        fg_logit = logits[:, 1:2] - logits[:, 0:1]

        # Weighted BCE
        bce = F.binary_cross_entropy_with_logits(
            fg_logit, gt, reduction='none'
        )

        wbce = (
            (bce * weight).sum(dim=(2, 3)) /
            weight.sum(dim=(2, 3)).clamp_min(1.0)
        ).mean()

        # Weighted IoU
        prob = torch.sigmoid(fg_logit)

        intersection = (
            prob * gt * weight
        ).sum(dim=(2, 3))

        union = (
            (prob + gt - prob * gt) * weight
        ).sum(dim=(2, 3))

        wiou = 1.0 - (
            (intersection + 1.0) /
            (union + 1.0)
        ).mean()

        return wbce + wiou, wbce.detach(), wiou.detach()
