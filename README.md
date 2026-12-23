# PFD

**Prototype-Guided Feature Diffusion for Semi-Supervised Remote Sensing Salient Object Detection**

This research snapshot provides the common PFD v6 module and host-specific integration files for ORSSD and ORSI-4199. [Download the ORSSD and ORSI-4199 weights](https://github.com/zizizirrr/PFD/releases/tag/pfd-v6-weights). Full training requires a matching upstream detector, its frozen baseline checkpoint, and the dataset split files. Historical runs have not been independently reproduced from a clean checkout.

## Try the module

Install PyTorch in a Python environment and run `python smoke.py` on CPU. The test builds a two-class prototype bank with an ignored region and checks the output of a frozen classifier and feature refiner for shape and finite values.

```python
import torch
from pfd import PFD

refiner = PFD(channels=256, num_classes=2, num_prototypes=4, alpha=0.3)
state = torch.load("best_pfd.pth", map_location="cpu", weights_only=True)
refiner.load_state_dict(state["pfd"], strict=True)
refiner.eval()
# features and classifier come from the matching frozen detector
with torch.no_grad():
    refined = refiner(features, classifier=classifier)
    logits = classifier(refined)
```

The prototype bank uses labeled features during training. Evaluation uses the saved bank. The default diffusion schedule has 30 steps with sampling indices (25, 12, 0). The gate uses predictive entropy, local foreground probability changes and feature correction magnitude. U2PL stores a full adapter in `state["pfd_adapter"]`. Use its bridge loader to restore both projections and the refiner.

## Integrate a detector

Work in a disposable checkout of the relevant upstream project. Install its dependencies plus PyYAML, Pillow, NumPy and pysodmetrics. Some hosts also need einops and pretrained backbones. The directories in hosts are overlays. Preserve the upstream package structure, backbones, utility files and license notices. Check the dataset roots, split paths, seeds, classifier dimensions and output paths before running. Check all paths against your local checkout. Always pass the matching baseline, PFD weights and a fresh output directory explicitly.

| Upstream | Overlay | ORSSD training entry | ORSI-4199 training entry |
|---|---|---|---|
| [ST++](https://github.com/LiheYoung/ST-PlusPlus) | ST-PlusPlus-master | train_stpp_pfd_v6.py | train_stpp_orsi4199_pfd_v6.py |
| [U2PL](https://github.com/Haochen-Wang409/U2PL) | U2PL-main | train_u2pl_pfd_v6.py | train_orsi4199_pfd_v6.py |
| [CorrMatch](https://github.com/BBBBchan/CorrMatch) | CorrMatch | train_corrmatch_pfd_v6.py | train_orsi4199_pfd_v6.py |
| [UniMatch](https://github.com/LiheYoung/UniMatch) | UniMatch-main | train_pfd_gate_fromscratch.py | train_orsi4199_pfd_v6.py |
| [UniMatch V2](https://github.com/LiheYoung/UniMatch-V2) | UniMatch-V2-main | train_unimatchv2_pfd_v6.py | train_unimatchv2_orsi4199_pfd_v6.py |

Example from the root of a disposable UniMatch checkout, with PFD_ROOT set to the absolute path of this repository:

```bash
cp -R "$PFD_ROOT/hosts/UniMatch-main/." .
cp "$PFD_ROOT/pfd.py" model/pfd.py
export PYTHONPATH="$PWD:$PFD_ROOT:${PYTHONPATH:-}"
python train_pfd_gate_fromscratch.py --help
python eval_pfd_sod_miou.py --help
python eval_pfd_sod_all.py --help
```

Use the same layout for other hosts except U2PL, which expects pfd_migration/pfd.py. For ORSI-4199, use the shared orsi_common.py with eval_corrmatch.py or eval_unimatch.py from this repository, or the corresponding ST++, U2PL (fixed) and V2 evaluation scripts in hosts. Keep the host root on PYTHONPATH. For the archived V2 run use the seed-43 PFD checkpoint. For ORSSD U2PL use eval_u2pl_pfd_v6_fixed.py.

## Benchmark results

The tables reproduce the +PFD rows in the manuscript. IoU scores are percentages. Bold indicates the best displayed score in each column.

### ORSSD (200 test images)

| Framework | BG IoU ↑ | FG IoU ↑ | mIoU ↑ | Sα ↑ | max Fβ ↑ | max Eφ ↑ | MAE ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|
| ST++ +PFD | 96.42 | 71.21 | 83.82 | 0.8423 | 0.7723 | 0.9102 | 0.0334 |
| U²PL +PFD | 93.75 | 56.79 | 75.27 | 0.7391 | 0.6374 | 0.8083 | 0.0708 |
| CorrMatch +PFD | **97.93** | **81.71** | **89.82** | 0.8884 | 0.8428 | 0.9464 | 0.0197 |
| UniMatch +PFD | 97.51 | 78.92 | 88.22 | 0.8898 | 0.8418 | 0.9416 | 0.0175 |
| UniMatch V2 +PFD | 97.58 | 79.99 | 88.79 | **0.9194** | **0.8931** | **0.9781** | **0.0137** |

### EORSSD (600 test images)

| Framework | BG IoU ↑ | FG IoU ↑ | mIoU ↑ | Sα ↑ | max Fβ ↑ | max Eφ ↑ | MAE ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|
| ST++ +PFD | 98.30 | 70.57 | 84.43 | 0.8466 | 0.7371 | 0.8889 | 0.0207 |
| U²PL +PFD | 97.96 | 65.69 | 81.82 | 0.8062 | 0.6813 | 0.8738 | 0.0263 |
| CorrMatch +PFD | 98.33 | 69.02 | 83.67 | 0.8359 | 0.7219 | 0.8936 | 0.0209 |
| UniMatch +PFD | 98.52 | 73.41 | 85.96 | 0.8468 | 0.7364 | 0.8941 | 0.0179 |
| UniMatch V2 +PFD | **99.17** | **83.65** | **91.41** | **0.9168** | **0.8541** | **0.9580** | **0.0095** |

### ORSI-4199 (2,199 test images)

| Framework | BG IoU ↑ | FG IoU ↑ | mIoU ↑ | Sα ↑ | max Fβ ↑ | max Eφ ↑ | MAE ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|
| ST++ +PFD | 94.71 | 76.26 | 85.49 | 0.8139 | 0.7767 | 0.8932 | 0.0481 |
| U²PL +PFD | 94.43 | 75.71 | 85.07 | 0.8205 | 0.7949 | 0.8997 | 0.0503 |
| CorrMatch +PFD | 95.74 | 79.92 | 87.83 | 0.8524 | 0.8343 | 0.9234 | 0.0359 |
| UniMatch +PFD | 96.11 | 81.89 | 89.00 | 0.8531 | 0.8382 | 0.9307 | 0.0328 |
| UniMatch V2 +PFD | **97.38** | **87.58** | **92.48** | **0.8874** | **0.8855** | **0.9596** | **0.0229** |

The release covers ORSSD and ORSI-4199 only. Match the frozen host to the dataset and framework before loading a weights-only file. STPP denotes ST++.
