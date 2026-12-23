"""Run the unmodified PFD v6 training recipe on ``dataset/ORSSD`` + ``splits/orssd_pre``.

This is a *driver only*: the model (``model/pfd.py``) and every loss/eval
function are imported from the original ``train_pfd.py``.  Nothing in the
original PFD v6 source or its checkpoints is modified; outputs go to a new
directory (default ``exp/PFD_v6_ORSSD_pre``).

The only new pieces are:
  * ``pfd_v6_pre/data.py`` -- reads the new split, converts GT 0/255 -> 0/1,
    and gives unlabeled rows an image-only batch (PFD v6 uses ``batch_u[0]``).
  * this script -- same loop, losses, weights, optimizer, and checkpointing
    as ``train_pfd.py``, plus ``--max-steps`` for a short smoke run.

Gate fix (2026-11-05): the original recipe optimizes only
``pfd.denoiser``, so the "learnable" ``refine_gate`` stays at its zero-init
constant ``sigmoid(-1) = 0.2689`` for the whole run.  This driver now adds
``pfd.refine_gate`` to the optimizer and logs the gate statistics every epoch.
``--freeze-gate`` restores the old behaviour (useful for reproducing
``exp/PFD_v6_ORSSD_pre``).
"""

import argparse
import random
import sys
from pathlib import Path

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from model.pfd import PFD  # noqa: E402
from pfd_v6_pre.data import ORSSDPreDataset  # noqa: E402
from train_pfd import (  # noqa: E402
    baseline_protection_loss,
    evaluate,
    load_baseline,
    prototype_alignment_loss,
    segmentation_loss,
)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', default='configs/ORSSD.yaml')
    parser.add_argument(
        '--baseline',
        default='exp/ORSSD_UniMatch_Baseline/best.pth'
    )
    parser.add_argument(
        '--labeled-id-path',
        default='splits/orssd_pre/labeled.txt'
    )
    parser.add_argument(
        '--unlabeled-id-path',
        default='splits/orssd_pre/unlabeled.txt'
    )
    parser.add_argument(
        '--val-id-path',
        default='splits/orssd_pre/val.txt'
    )
    parser.add_argument(
        '--data-root', default='.',
        help='Prefix for split rows; the new rows already start with '
             'dataset/ORSSD/..., so the default is "."'
    )
    parser.add_argument(
        '--gt-threshold', type=int, default=0,
        help='Binarise GT at raw >= N (0 = raw > 0). '
             'EORSSD masks are antialiased: use 128.'
    )
    parser.add_argument(
        '--save-path', default='exp/PFD_v6_ORSSD_pre'
    )
    parser.add_argument('--epochs', type=int, default=60)
    parser.add_argument('--batch-size', type=int, default=2)
    parser.add_argument('--lr', type=float, default=0.0001)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--num-workers', type=int, default=2)
    parser.add_argument(
        '--resume', default='',
        help='Checkpoint to resume from (model + optimizer + epoch).'
    )
    parser.add_argument(
        '--freeze-gate', action='store_true',
        help='Reproduce the old recipe: optimize the denoiser only, leaving '
             'refine_gate at its constant initialization.'
    )

    # Smoke / debugging only.  Zero means "use everything".
    parser.add_argument(
        '--max-steps', type=int, default=0,
        help='Stop after this many optimizer steps (0 = full epoch).'
    )
    parser.add_argument('--limit-labeled', type=int, default=0)
    parser.add_argument('--limit-unlabeled', type=int, default=0)
    parser.add_argument('--limit-val', type=int, default=0)
    return parser.parse_args()


def _limit(dataset, n):
    if n and n > 0:
        dataset.rows = dataset.rows[:n]
    return dataset


def main():
    args = parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    device = torch.device(args.device)
    cfg = yaml.safe_load(open(args.config))

    save_dir = Path(args.save_path)
    save_dir.mkdir(parents=True, exist_ok=True)

    model = load_baseline(cfg, args.baseline, device)

    pfd = PFD(
        channels=256,
        num_classes=cfg['nclass'],
        num_prototypes=4,
        alpha=0.3
    ).to(device)

    # The refine gate is a learnable reliability controller in the model, but
    # the original recipe never put it in the optimizer.  Include it.
    gate_params = (
        [] if args.freeze_gate
        else list(pfd.refine_gate.parameters())
    )
    optimizer = torch.optim.AdamW(
        list(pfd.denoiser.parameters()) + gate_params,
        lr=args.lr,
        weight_decay=0.0001
    )
    n_opt_params = sum(
        p.numel() for p in optimizer.param_groups[0]['params']
    )
    print(
        'Optimizer params: {:,} ({} gate tensor(s){})'.format(
            n_opt_params, len(gate_params),
            ', gate FROZEN' if args.freeze_gate else ''
        ),
        flush=True
    )

    # Per-epoch gate statistics (sigmoid output, training forwards only).
    gate_accum = []

    def _gate_hook(module, inputs, output):
        if module.training:
            g = torch.sigmoid(output)
            gate_accum.append((
                g.mean().item(), g.std().item(),
                g.min().item(), g.max().item(),
            ))

    pfd.refine_gate.register_forward_hook(_gate_hook)

    start_epoch = 0
    best_miou = -1.0
    if args.resume:
        resume_ckpt = torch.load(
            args.resume, map_location='cpu'
        )
        pfd.load_state_dict(resume_ckpt['pfd'])
        if 'optimizer' in resume_ckpt:
            try:
                optimizer.load_state_dict(resume_ckpt['optimizer'])
            except (ValueError, RuntimeError) as exc:
                print(
                    'WARNING: optimizer state is incompatible with the '
                    'current trainable parameters ({}); starting a fresh '
                    'optimizer.'.format(exc),
                    flush=True
                )
        start_epoch = int(resume_ckpt.get('epoch', -1)) + 1
        best_miou = float(resume_ckpt.get('val_miou', -1.0))

        # Keep the true best from this run rather than the latest val.
        best_path = save_dir / 'best_pfd.pth'
        if best_path.exists():
            best_ckpt = torch.load(best_path, map_location='cpu')
            best_miou = max(
                best_miou,
                float(best_ckpt.get('val_miou', -1.0))
            )

        print(
            'Resumed from {} | checkpoint epoch (0-based) {} | '
            'start epoch {} | best val mIoU {:.2f}'.format(
                args.resume,
                resume_ckpt.get('epoch'),
                start_epoch,
                best_miou
            ),
            flush=True
        )

    labeled_set = _limit(
        ORSSDPreDataset(
            args.data_root, args.labeled_id_path,
            mode='labeled', size=cfg['crop_size'],
            gt_threshold=args.gt_threshold
        ),
        args.limit_labeled
    )
    unlabeled_set = _limit(
        ORSSDPreDataset(
            args.data_root, args.unlabeled_id_path,
            mode='unlabeled', size=cfg['crop_size'],
            gt_threshold=args.gt_threshold
        ),
        args.limit_unlabeled
    )
    val_set = _limit(
        ORSSDPreDataset(
            args.data_root, args.val_id_path,
            mode='val', gt_threshold=args.gt_threshold
        ),
        args.limit_val
    )

    print(
        'Split sizes | labeled {} | unlabeled {} | val {}'.format(
            len(labeled_set), len(unlabeled_set), len(val_set)
        ),
        flush=True
    )

    labeled_loader = DataLoader(
        labeled_set,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True,
        drop_last=True
    )
    unlabeled_loader = DataLoader(
        unlabeled_set,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True,
        drop_last=True
    )
    val_loader = DataLoader(
        val_set,
        batch_size=1,
        shuffle=False,
        num_workers=1,
        pin_memory=True
    )

    print('Baseline frozen: True', flush=True)
    print(
        'PFD optimized parameters:',
        n_opt_params,
        flush=True
    )

    for epoch in range(start_epoch, args.epochs):
        pfd.train()
        losses = []
        step = 0
        gate_accum.clear()

        labeled_iter = iter(labeled_loader)
        epoch_done = False

        for batch_u in unlabeled_loader:
            try:
                images_l, masks_l = next(labeled_iter)
            except StopIteration:
                labeled_iter = iter(labeled_loader)
                images_l, masks_l = next(labeled_iter)

            images_l = images_l.to(device)
            masks_l = masks_l.to(device)

            # Only images; never read unlabeled GT.
            images_u = batch_u[0].to(device)

            with torch.no_grad():
                features_l = model.extract_features(images_l)
                features_u = model.extract_features(images_u)

                # Labeled GT updates the prototype bank.
                pfd.bank.update(features_l, masks_l)

            loss_l = pfd.diffusion_loss(features_l)
            loss_u = pfd.diffusion_loss(features_u)
            loss_diff = 0.5 * (loss_l + loss_u)

            loss_ce, loss_dice, refined_l = segmentation_loss(
                model, pfd, features_l, masks_l
            )

            loss_proto = prototype_alignment_loss(
                model, pfd, features_l, refined_l, masks_l
            )

            loss_protect = baseline_protection_loss(
                model, features_l, refined_l, masks_l,
                threshold=0.7
            )

            loss = (
                loss_ce +
                0.3 * loss_dice +
                0.5 * loss_protect +
                0.1 * loss_diff +
                0.05 * loss_proto
            )

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()

            losses.append((
                loss.item(),
                loss_diff.item(),
                loss_ce.item(),
                loss_dice.item(),
                loss_proto.item(),
                loss_protect.item()
            ))

            step += 1
            if args.max_steps and step >= args.max_steps:
                epoch_done = True
                break

        if not losses:
            raise RuntimeError(
                'No optimizer step ran; check split/loader sizes.'
            )

        miou, iou = evaluate(
            model, pfd, val_loader,
            device, cfg['nclass']
        )

        mean_losses = np.mean(losses, axis=0)
        print(
            'Epoch {:02d}/{:02d} | '
            'Total {:.5f} | Diff {:.5f} | '
            'CE {:.5f} | Dice {:.5f} | Proto {:.5f} | Protect {:.5f} | '
            'Val BG {:.2f} | Val FG {:.2f} | '
            'Val mIoU {:.2f} | Steps {}'.format(
                epoch + 1, args.epochs,
                *mean_losses,
                iou[0], iou[1], miou, len(losses)
            ),
            flush=True
        )

        if gate_accum:
            g = np.mean(
                np.asarray(gate_accum, dtype=np.float64), axis=0
            )
            print(
                '  gate | mean {:.4f} | std {:.4f} | min {:.4f} | '
                'max {:.4f} | W2 {:.3e} | b {:.4f}'.format(
                    g[0], g[1], g[2], g[3],
                    pfd.refine_gate[-1].weight.norm().item(),
                    pfd.refine_gate[-1].bias.item()
                ),
                flush=True
            )

        checkpoint = {
            'pfd': pfd.state_dict(),
            'optimizer': optimizer.state_dict(),
            'epoch': epoch,
            'val_miou': miou,
            'baseline_path': args.baseline,
            'config': cfg,
        }

        torch.save(
            checkpoint,
            save_dir / 'latest_pfd.pth'
        )

        if miou > best_miou:
            best_miou = miou
            torch.save(
                checkpoint,
                save_dir / 'best_pfd.pth'
            )
            print(
                'New best PFD: {:.2f}'.format(best_miou),
                flush=True
            )

        if args.max_steps and epoch_done:
            print(
                'Smoke run stopped after {} step(s).'.format(
                    args.max_steps
                ),
                flush=True
            )
            break

    print(
        'Training completed. Best val mIoU: {:.2f}'.format(
            best_miou
        ),
        flush=True
    )


if __name__ == '__main__':
    main()
