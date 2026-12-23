#!/bin/bash
# Sequential baseline + PFD-v6 campaign on the uploaded EORSSD split
# (dataset/EORSSD/{Labeled,Unlabeled,Val,Test}, splits/eorssd_pre).
# One GPU, so everything is serialized. Logs under
# exp/baselines_new_eorssd/logs.
#
# Same recipe and budget as exp/baselines_new_orssd/run_campaign.sh:
# 60 epochs for every method (UniMatch takes epochs from the config, the
# others from --epochs), PFD v6: 60 epochs, batch 2, lr 1e-4, seed 42.
# EORSSD masks carry antialiased boundaries, so every evaluation binarises
# GT at 128 (--gt-threshold 128); ORSSD runs keep the default raw > 0.
#
# Usage: ./run_campaign.sh [start_step]
# Steps: 0=unimatch 1=pfd_unimatch 2=stpp 3=pfd_stpp 4=u2pl 5=pfd_u2pl
#        6=corrmatch 7=pfd_corrmatch 8=unimatchv2 9=pfd_unimatchv2
#        10=final_evals
set -euo pipefail

BASE=/mnt/0C02D5D83B2F1942
P=$BASE/PFD_v6_recovered
U=$BASE/UniMatch-main
V2=$BASE/UniMatch-main-/uni_match_v2
E=$P/exp/baselines_new_eorssd
LOG=$E/logs
L=$P/splits/eorssd_pre/labeled.txt
UL=$P/splits/eorssd_pre/unlabeled.txt
VA=$P/splits/eorssd_pre/val.txt
TE=$P/splits/eorssd_pre/test.txt
START=${1:-0}
EPOCHS=${EPOCHS:-60}
GT_THRESH=128

mkdir -p "$LOG"

step() { [ "$1" -ge "$START" ]; }

if step 0; then
  echo "=== [0] UniMatch R50 (${EPOCHS} epochs) ==="
  cd "$U"
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  torchrun --nproc_per_node=1 --master_port=29630 unimatch.py \
    --config configs/eorssd_pre_r50.yaml \
    --labeled-id-path "$L" --unlabeled-id-path "$UL" --val-id-path "$VA" \
    --save-path "$E/unimatch_r50" > "$LOG/unimatch_r50.log" 2>&1
  cd "$P"
  python pfd_v6_pre/eval_baseline.py --config configs/EORSSD_r50.yaml \
    --checkpoint "$E/unimatch_r50/best.pth" --split "$TE" \
    --gt-threshold "$GT_THRESH" \
    --output "$E/eval_unimatch_r50" > "$LOG/eval_unimatch_r50.log" 2>&1
fi

if step 1; then
  echo "=== [1] PFD v6 on UniMatch R50 host ==="
  cd "$P"
  python pfd_v6_pre/train_pfd_v6_pre.py \
    --config configs/EORSSD_r50.yaml \
    --baseline "$E/unimatch_r50/best.pth" \
    --labeled-id-path "$L" --unlabeled-id-path "$UL" --val-id-path "$VA" \
    --data-root . --gt-threshold "$GT_THRESH" \
    --epochs "$EPOCHS" --batch-size 2 --lr 1e-4 --seed 42 \
    --save-path "$E/pfd_unimatch_r50" > "$LOG/pfd_unimatch_r50.log" 2>&1
fi

if step 2; then
  echo "=== [2] ST++ R50 (3 x ${EPOCHS} epochs) ==="
  cd "$U"
  torchrun --nproc_per_node=1 --master_port=29631 st_plusplus.py \
    --config configs/eorssd_pre_r50.yaml \
    --labeled-id-path "$L" --unlabeled-id-path "$UL" --val-id-path "$VA" \
    --pseudo-mask-path "$E/stpp_pseudo" --reliable-id-path "$E/stpp_reliable" \
    --save-path "$E/stpp_r50" --plus --epochs "$EPOCHS" \
    > "$LOG/stpp_r50.log" 2>&1
  cd "$P"
  python pfd_v6_pre/eval_baseline.py --config configs/EORSSD_r50.yaml \
    --checkpoint "$E/stpp_r50/retrain_all/best.pth" --split "$TE" \
    --gt-threshold "$GT_THRESH" \
    --output "$E/eval_stpp_r50" > "$LOG/eval_stpp_r50.log" 2>&1
fi

if step 3; then
  echo "=== [3] PFD v6 on ST++ host ==="
  cd "$P"
  python pfd_v6_pre/train_pfd_v6_pre.py \
    --config configs/EORSSD_r50.yaml \
    --baseline "$E/stpp_r50/retrain_all/best.pth" \
    --labeled-id-path "$L" --unlabeled-id-path "$UL" --val-id-path "$VA" \
    --data-root . --gt-threshold "$GT_THRESH" \
    --epochs "$EPOCHS" --batch-size 2 --lr 1e-4 --seed 42 \
    --save-path "$E/pfd_stpp_r50" > "$LOG/pfd_stpp_r50.log" 2>&1
fi

if step 4; then
  echo "=== [4] U2PL R50 ==="
  cd "$U"
  torchrun --nproc_per_node=1 --master_port=29632 u2pl.py \
    --config configs/eorssd_pre_r50.yaml \
    --labeled-id-path "$L" --unlabeled-id-path "$UL" --val-id-path "$VA" \
    --save-path "$E/u2pl_r50" --epochs "$EPOCHS" > "$LOG/u2pl_r50.log" 2>&1
  cd "$P"
  python pfd_v6_pre/eval_baseline.py --config configs/EORSSD_r50.yaml \
    --checkpoint "$E/u2pl_r50/best.pth" --split "$TE" \
    --gt-threshold "$GT_THRESH" \
    --output "$E/eval_u2pl_r50" > "$LOG/eval_u2pl_r50.log" 2>&1
fi

if step 5; then
  echo "=== [5] PFD v6 on U2PL host ==="
  cd "$P"
  python pfd_v6_pre/train_pfd_v6_pre.py \
    --config configs/EORSSD_r50.yaml \
    --baseline "$E/u2pl_r50/best.pth" \
    --labeled-id-path "$L" --unlabeled-id-path "$UL" --val-id-path "$VA" \
    --data-root . --gt-threshold "$GT_THRESH" \
    --epochs "$EPOCHS" --batch-size 2 --lr 1e-4 --seed 42 \
    --save-path "$E/pfd_u2pl_r50" > "$LOG/pfd_u2pl_r50.log" 2>&1
fi

if step 6; then
  echo "=== [6] CorrMatch R50 ==="
  cd "$U"
  torchrun --nproc_per_node=1 --master_port=29633 corrmatch.py \
    --config configs/eorssd_pre_r50.yaml \
    --labeled-id-path "$L" --unlabeled-id-path "$UL" --val-id-path "$VA" \
    --save-path "$E/corrmatch_r50" --epochs "$EPOCHS" > "$LOG/corrmatch_r50.log" 2>&1
  cd "$P"
  python pfd_v6_pre/eval_baseline.py --config configs/EORSSD_r50.yaml \
    --checkpoint "$E/corrmatch_r50/best.pth" --split "$TE" \
    --gt-threshold "$GT_THRESH" \
    --output "$E/eval_corrmatch_r50" > "$LOG/eval_corrmatch_r50.log" 2>&1
fi

if step 7; then
  echo "=== [7] PFD v6 on CorrMatch host ==="
  cd "$P"
  python pfd_v6_pre/train_pfd_v6_pre.py \
    --config configs/EORSSD_r50.yaml \
    --baseline "$E/corrmatch_r50/best.pth" \
    --labeled-id-path "$L" --unlabeled-id-path "$UL" --val-id-path "$VA" \
    --data-root . --gt-threshold "$GT_THRESH" \
    --epochs "$EPOCHS" --batch-size 2 --lr 1e-4 --seed 42 \
    --save-path "$E/pfd_corrmatch_r50" > "$LOG/pfd_corrmatch_r50.log" 2>&1
fi

if step 8; then
  echo "=== [8] UniMatchv2 DINOv2/DPT ==="
  cd "$V2"
  torchrun --nproc_per_node=1 --master_port=29634 unimatch_v2.py \
    --config configs/eorssd_pre_dinov2_base.yaml \
    --labeled-id-path "$L" --unlabeled-id-path "$UL" --val-id-path "$VA" \
    --save-path "$E/unimatchv2_dinov2" --epochs "$EPOCHS" \
    > "$LOG/unimatchv2_dinov2.log" 2>&1
fi

if step 9; then
  echo "=== [9] PFD v6 on UniMatchv2 DPT host ==="
  cd "$P"
  python pfd_v6_pre/train_pfd_v6_dpt.py \
    --config "$V2/configs/eorssd_pre_dinov2_base.yaml" \
    --baseline "$E/unimatchv2_dinov2/best.pth" \
    --labeled-id-path "$L" --unlabeled-id-path "$UL" --val-id-path "$VA" \
    --data-root . --gt-threshold "$GT_THRESH" \
    --epochs "$EPOCHS" --batch-size 2 --lr 1e-4 --seed 42 \
    --save-path "$E/pfd_unimatchv2_dinov2" \
    > "$LOG/pfd_unimatchv2_dinov2.log" 2>&1
fi

if step 10; then
  echo "=== [10] Final evaluations ==="
  cd "$P"
  python pfd_v6_pre/eval_baseline.py --config configs/EORSSD_r50.yaml \
    --checkpoint "$E/unimatch_r50/best.pth" --split "$TE" \
    --gt-threshold "$GT_THRESH" \
    --output "$E/eval_unimatch_r50" > "$LOG/eval_unimatch_r50.log" 2>&1
  python pfd_v6_pre/eval_pfd_v6_pre.py --fixed-gate 0.16 --config configs/EORSSD_r50.yaml \
    --baseline "$E/unimatch_r50/best.pth" \
    --checkpoint "$E/pfd_unimatch_r50/best_pfd.pth" --split "$TE" \
    --gt-threshold "$GT_THRESH" \
    --output "$E/eval_pfd_unimatch_r50" > "$LOG/eval_pfd_unimatch_r50.log" 2>&1
  python pfd_v6_pre/eval_pfd_v6_pre.py --fixed-gate 0.16 --config configs/EORSSD_r50.yaml \
    --baseline "$E/stpp_r50/retrain_all/best.pth" \
    --checkpoint "$E/pfd_stpp_r50/best_pfd.pth" --split "$TE" \
    --gt-threshold "$GT_THRESH" \
    --output "$E/eval_pfd_stpp_r50" > "$LOG/eval_pfd_stpp_r50.log" 2>&1
  python pfd_v6_pre/eval_pfd_v6_pre.py --fixed-gate 0.16 --config configs/EORSSD_r50.yaml \
    --baseline "$E/u2pl_r50/best.pth" \
    --checkpoint "$E/pfd_u2pl_r50/best_pfd.pth" --split "$TE" \
    --gt-threshold "$GT_THRESH" \
    --output "$E/eval_pfd_u2pl_r50" > "$LOG/eval_pfd_u2pl_r50.log" 2>&1
  python pfd_v6_pre/eval_pfd_v6_pre.py --fixed-gate 0.16 --config configs/EORSSD_r50.yaml \
    --baseline "$E/corrmatch_r50/best.pth" \
    --checkpoint "$E/pfd_corrmatch_r50/best_pfd.pth" --split "$TE" \
    --gt-threshold "$GT_THRESH" \
    --output "$E/eval_pfd_corrmatch_r50" > "$LOG/eval_pfd_corrmatch_r50.log" 2>&1
  python pfd_v6_pre/eval_dpt_baseline.py \
    --config "$V2/configs/eorssd_pre_dinov2_base.yaml" \
    --checkpoint "$E/unimatchv2_dinov2/best.pth" --split "$TE" \
    --data-root "$P" --gt-threshold "$GT_THRESH" \
    --output "$E/eval_unimatchv2_dinov2" \
    > "$LOG/eval_unimatchv2_dinov2.log" 2>&1
  python pfd_v6_pre/eval_pfd_v6_dpt.py --fixed-gate 0.16 \
    --backbone dinov2_base \
    --baseline "$E/unimatchv2_dinov2/best.pth" \
    --checkpoint "$E/pfd_unimatchv2_dinov2/best_pfd.pth" --split "$TE" \
    --data-root "$P" --gt-threshold "$GT_THRESH" \
    --output "$E/eval_pfd_unimatchv2_dinov2" \
    > "$LOG/eval_pfd_unimatchv2_dinov2.log" 2>&1
fi

echo "=== campaign steps from $START finished (epochs=$EPOCHS) ==="
