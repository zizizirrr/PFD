"""Frozen U2PL EMA Teacher + original PFD v6 feature refinement training.

Run with torchrun --standalone --nproc_per_node=1.
The script does not edit the host model or its checkpoint.
"""
import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F
from u2pl.dataset.builder_orssd import get_loader
from u2pl.utils.utils import set_random_seed
from u2pl_pfd_adapter import build_u2pl_pfd


def segmentation_loss(logits, target):
    logits = F.interpolate(logits, size=target.shape[-2:], mode='bilinear', align_corners=True)
    ce = F.cross_entropy(logits, target.long(), ignore_index=255)
    valid = target != 255
    if not valid.any():
        return ce, ce.new_zeros(())
    fg = (target == 1).float()
    prob = logits.softmax(dim=1)[:, 1]
    valid_f = valid.float()
    intersection = (prob * fg * valid_f).sum(dim=(1, 2))
    denom = ((prob + fg) * valid_f).sum(dim=(1, 2))
    dice = 1 - ((2 * intersection + 1) / (denom + 1)).mean()
    return ce, dice


@torch.no_grad()
def eval_miou(model, loader, epoch):
    model.eval()
    if hasattr(loader.sampler, 'set_epoch'):
        loader.sampler.set_epoch(epoch)
    inter = np.zeros(2, dtype=np.float64)
    union = np.zeros(2, dtype=np.float64)
    for images, targets in loader:
        images = images.cuda(non_blocking=True)
        targets = targets.cuda(non_blocking=True).long()
        logits = model(images)['pred']
        logits = F.interpolate(logits, size=targets.shape[-2:], mode='bilinear', align_corners=True)
        pred = logits.argmax(dim=1)
        valid = targets != 255
        for c in (0, 1):
            p = (pred == c) & valid
            t = (targets == c) & valid
            inter[c] += (p & t).sum().item()
            union[c] += (p | t).sum().item()
    iou = inter / np.maximum(union, 1e-10)
    return float(iou.mean()), iou.tolist()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', default='experiments/orssd/ours/config_binary.yaml')
    parser.add_argument('--host-checkpoint', default='experiments/orssd/binary/checkpoints/ckpt_best.pth')
    parser.add_argument('--output', default='experiments/orssd/binary/pfd_v6')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--epochs', type=int, default=60)
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--diff-weight', type=float, default=0.1)
    parser.add_argument('--dice-weight', type=float, default=1.0)
    parser.add_argument('--protect-weight', type=float, default=0.1)
    parser.add_argument('--max-steps', type=int, default=0, help='0 means full epoch; set 2 for smoke test')
    args = parser.parse_args()
    if int(os.environ.get('WORLD_SIZE', '1')) != 1:
        raise RuntimeError('Use exactly one GPU for this training entrypoint')
    local_rank = int(os.environ.get('LOCAL_RANK', '0'))
    torch.cuda.set_device(local_rank)
    dist.init_process_group('nccl', init_method='env://')
    set_random_seed(args.seed)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    model, cfg = build_u2pl_pfd(args.config, args.host_checkpoint, fixed_gate=None)
    assert cfg['net']['num_classes'] == 2
    sup_loader, _, val_loader = get_loader(cfg, seed=args.seed)

    # The classifier prehook captures unmodified 512-D features BEFORE PFD injection.
    captured = {}
    inner = model.host.module if hasattr(model.host, 'module') else model.host
    def capture_fusion(_module, inputs):
        captured['fusion'] = inputs[0].detach()
    capture_handle = inner.decoder.classifier.register_forward_pre_hook(
        capture_fusion, prepend=True
    )

    for p in model.host.parameters():
        assert not p.requires_grad
    # Original PFD v6 gate is kept at its fixed initialization, as in denoiser-only v6.
    for p in model.refiner.pfd.refine_gate.parameters():
        p.requires_grad_(False)
    params = (list(model.input_projection.parameters()) +
              list(model.output_projection.parameters()) +
              list(model.refiner.pfd.denoiser.parameters()))
    optimizer = torch.optim.AdamW(params, lr=args.lr, weight_decay=1e-4)
    print('Frozen U2PL EMA Teacher; trainable projection + denoiser parameters:',
          sum(p.numel() for p in params), flush=True)

    best = -1.0
    try:
        for epoch in range(args.epochs):
            model.train()
            if hasattr(sup_loader.sampler, 'set_epoch'):
                sup_loader.sampler.set_epoch(epoch)
            running = []
            for step, (images, targets) in enumerate(sup_loader):
                images = images.cuda(non_blocking=True)
                targets = targets.long().cuda(non_blocking=True)

                # First batch initializes prototypes before calling refine().
                if epoch == 0 and step == 0:
                    with torch.no_grad(), model.no_refinement():
                        _ = model(images)
                        z_init = model.input_projection(captured['fusion'])
                        model.refiner.pfd.bank.update(z_init, targets)
                    print('Prototype slots initialized:',
                          model.refiner.pfd.bank.initialized.sum().item(), flush=True)

                optimizer.zero_grad(set_to_none=True)
                logits_on = model(images)['pred']
                fusion = captured['fusion']
                z = model.input_projection(fusion)
                ce, dice = segmentation_loss(logits_on, targets)
                diffusion = model.refiner.pfd.diffusion_loss(z)

                # Preserve the frozen teacher's high-confidence original decisions.
                with torch.no_grad(), model.no_refinement():
                    logits_off = model(images)['pred']
                    logits_off = F.interpolate(logits_off, size=targets.shape[-2:],
                                               mode='bilinear', align_corners=True)
                    off_prob = logits_off.softmax(dim=1)
                    confidence = off_prob.max(dim=1).values
                    preserve = (confidence >= 0.7) & (targets != 255)
                on_large = F.interpolate(logits_on, size=targets.shape[-2:],
                                         mode='bilinear', align_corners=True)
                per_pixel = F.kl_div(on_large.log_softmax(dim=1), off_prob,
                                     reduction='none').sum(dim=1)
                protect = ((per_pixel * preserve.float()).sum() /
                           preserve.float().sum().clamp_min(1))
                loss = (ce + args.dice_weight * dice +
                        args.diff_weight * diffusion + args.protect_weight * protect)
                if not torch.isfinite(loss):
                    raise RuntimeError('Nonfinite loss')
                loss.backward()
                optimizer.step()
                # Bank must follow the changing projection's current feature distribution.
                with torch.no_grad():
                    z_updated = model.input_projection(fusion)
                    model.refiner.pfd.bank.update(z_updated, targets)
                running.append(float(loss.detach()))
                if step % 25 == 0:
                    print(f'epoch={epoch} step={step} loss={loss.item():.4f} '
                          f'ce={ce.item():.4f} dice={dice.item():.4f} '
                          f'diff={diffusion.item():.4f} protect={protect.item():.4f}',
                          flush=True)
                if args.max_steps and step + 1 >= args.max_steps:
                    break

            # Keep evaluation deterministic and choose exclusively from Val60.
            val_miou, val_iou = eval_miou(model, val_loader, epoch)
            print(f'EPOCH {epoch}: train_loss={np.mean(running):.5f} '
                  f'val_mIoU={val_miou * 100:.4f} '
                  f'val_BG={val_iou[0] * 100:.4f} '
                  f'val_FG={val_iou[1] * 100:.4f}', flush=True)
            state = {
                'epoch': epoch + 1,
                'host_checkpoint': args.host_checkpoint,
                'host_key': 'teacher_state',
                'pfd_adapter': model.adapter_state_dict(),
                'optimizer': optimizer.state_dict(),
                'val_miou': val_miou,
                'config': vars(args),
            }
            torch.save(state, output / 'last.pth')
            if val_miou > best:
                best = val_miou
                torch.save(state, output / 'best_pfd.pth')
                print(f'NEW BEST: {best * 100:.4f}%', flush=True)
            (output / 'summary.json').write_text(json.dumps({
                'epoch': epoch + 1, 'best_val_miou': best,
                'last_val_miou': val_miou, 'last_val_iou': val_iou
            }, indent=2))
    finally:
        capture_handle.remove()
        model.close()
        dist.destroy_process_group()


if __name__ == '__main__':
    main()
