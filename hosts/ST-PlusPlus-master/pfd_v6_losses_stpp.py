import torch
import torch.nn.functional as F

def segmentation_loss(model, pfd, features, masks):
    refined = pfd.refine(features, classifier=model.classifier)
    logits = model.classifier(refined)
    logits = F.interpolate(
        logits,
        size=masks.shape[-2:],
        mode='bilinear',
        align_corners=True
    )

    loss_ce = F.cross_entropy(
        logits, masks, ignore_index=255
    )

    probs = logits.softmax(dim=1)[:, 1]
    valid = masks != 255
    target = (masks == 1).float()

    probs = probs * valid.float()
    target = target * valid.float()

    intersection = (probs * target).sum(dim=(1, 2))
    denominator = (
        probs.sum(dim=(1, 2)) +
        target.sum(dim=(1, 2))
    )

    loss_dice = 1 - (
        (2 * intersection + 1.0) /
        (denominator + 1.0)
    ).mean()

    return loss_ce, loss_dice, refined

def baseline_protection_loss(
    model, features, refined, masks, threshold=0.7
):
    """Protect correctly classified, high-confidence baseline pixels."""
    with torch.no_grad():
        base_logits = model.classifier(features)
        base_logits = F.interpolate(
            base_logits,
            size=masks.shape[-2:],
            mode='bilinear',
            align_corners=True
        )
        base_probs = base_logits.softmax(dim=1)
        confidence, prediction = base_probs.max(dim=1)

        reliable = (
            (masks != 255) &
            (prediction == masks) &
            (confidence >= threshold)
        )

    refined_logits = model.classifier(refined)
    refined_logits = F.interpolate(
        refined_logits,
        size=masks.shape[-2:],
        mode='bilinear',
        align_corners=True
    )

    pixel_loss = F.cross_entropy(
        refined_logits,
        masks,
        ignore_index=255,
        reduction='none'
    )

    reliable_f = reliable.float()

    return (
        (pixel_loss * reliable_f).sum() /
        reliable_f.sum().clamp_min(1.0)
    )

def prototype_alignment_loss(
    model, pfd, features, refined, masks, threshold=0.7
):
    """Align reliable labeled pixels to GT-class prototypes."""
    h, w = refined.shape[-2:]

    target = F.interpolate(
        masks.unsqueeze(1).float(),
        size=(h, w),
        mode='nearest'
    ).squeeze(1).long()

    with torch.no_grad():
        base_logits = model.classifier(features)
        probabilities = base_logits.softmax(dim=1)
        confidence, prediction = probabilities.max(dim=1)

        reliable = (
            (target >= 0) &
            (target < pfd.bank.num_classes) &
            (prediction == target) &
            (confidence >= threshold)
        )

    total_loss = refined.new_zeros(())
    count = 0

    for cls in range(pfd.bank.num_classes):
        valid = reliable & (target == cls)
        if not valid.any().item():
            continue

        slots = pfd.bank.initialized[cls]
        if not slots.any().item():
            continue

        vectors = refined.permute(0, 2, 3, 1)[valid]
        vectors = F.normalize(vectors.float(), dim=-1)

        with torch.no_grad():
            prototypes = F.normalize(
                pfd.bank.prototypes[cls, slots].float(),
                dim=-1
            )
            similarities = vectors.detach() @ prototypes.T
            nearest = similarities.argmax(dim=1)
            targets = prototypes[nearest]

        loss_cls = (
            1 - (vectors * targets).sum(dim=-1)
        ).mean()

        total_loss = total_loss + loss_cls
        count += 1

    if count == 0:
        return total_loss

    return total_loss / count
