# PFD

**Prototype-Guided Feature Diffusion for Semi-Supervised Remote Sensing Salient Object Detection**

This repository provides the shared PFD v6 module and 15 inference checkpoints across five frameworks and three datasets. [Download the ORSSD, EORSSD, and ORSI-4199 weights](https://github.com/zizizirrr/PFD/releases/tag/pfd-v6-weights). Full training requires a matching upstream detector, its frozen baseline checkpoint, and the dataset split files. Historical runs have not been independently reproduced from a clean checkout.

## Try the module

Install PyTorch in a Python environment and run `python smoke.py` on CPU. The test builds a two-class prototype bank with an ignored region and checks the output of a frozen classifier and feature refiner for shape and finite values.

```python
import torch
from pfd import PFD

state = torch.load("EORSSD_UniMatch_PFD.pth", map_location="cpu", weights_only=True)
refiner = PFD(channels=state["pfd"]["bank.prototypes"].shape[-1], num_classes=2, num_prototypes=4, alpha=0.3)
refiner.load_state_dict(state["pfd"], strict=True)
refiner.eval()
# features and classifier come from the matching frozen detector
with torch.no_grad():
    refined = refiner(features, classifier=classifier)
    logits = classifier(refined)
```

The prototype bank uses labeled features during training. Evaluation uses the saved bank. The default diffusion schedule has 30 steps with sampling indices (25, 12, 0). The gate takes predictive entropy, local foreground probability changes and feature correction magnitude as inputs. All host networks remain frozen.

- **ORSSD and ORSI-4199** use a fixed gate of sigmoid(-1) (approximately 0.26894). ST++, CorrMatch, UniMatch, and UniMatch V2 optimize only the denoiser and use `state["pfd"]`. U2PL also optimizes two feature projections. Use its bridge loader to restore `state["pfd_adapter"]`.
- **EORSSD** uses a learned gate. All five checkpoints, including U2PL, use `state["pfd"]` as shown above. UniMatch V2 uses 128 feature channels and the other four hosts use 256. The training entries below cover ORSSD and ORSI-4199.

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

### ORSSD

| Framework | Year | Venue | Method | IoUbg ↑ | IoUfg ↑ | mIoU ↑ | Sα ↑ | max Fβ ↑ | max Eφ ↑ | MAE ↓ |
|---|---:|---|---|---:|---:|---:|---:|---:|---:|---:|
| ST++ | 2022 | CVPR | Baseline | 95.18 | 63.86 | 79.52 | 0.7784 | 0.7049 | 0.8592 | 0.0506 |
| ST++ | 2022 | CVPR | +PFD | **96.42** | **71.21** | **83.82** | **0.8423** | **0.7723** | **0.9102** | **0.0334** |
| U²PL | 2022 | CVPR | Baseline | **93.95** | 48.87 | 71.41 | 0.6501 | 0.5507 | 0.7736 | 0.1286 |
| U²PL | 2022 | CVPR | +PFD | 93.75 | **56.79** | **75.27** | **0.7391** | **0.6374** | **0.8083** | **0.0708** |
| CorrMatch | 2024 | CVPR | Baseline | 96.61 | 70.32 | 83.47 | 0.7850 | 0.7484 | 0.9014 | 0.0385 |
| CorrMatch | 2024 | CVPR | +PFD | **97.93** | **81.71** | **89.82** | **0.8884** | **0.8428** | **0.9464** | **0.0197** |
| UniMatch | 2023 | CVPR | Baseline | 96.76 | 71.87 | 84.31 | 0.8256 | 0.7587 | 0.9045 | 0.0378 |
| UniMatch | 2023 | CVPR | +PFD | **97.51** | **78.92** | **88.22** | **0.8898** | **0.8418** | **0.9416** | **0.0175** |
| UniMatch V2 | 2025 | IEEE TPAMI | Baseline | 96.89 | 74.96 | 85.93 | 0.8300 | 0.7804 | 0.9387 | 0.0369 |
| UniMatch V2 | 2025 | IEEE TPAMI | +PFD | **97.58** | **79.99** | **88.79** | **0.9194** | **0.8931** | **0.9781** | **0.0137** |

### EORSSD

| Framework | Year | Venue | Method | IoUbg ↑ | IoUfg ↑ | mIoU ↑ | Sα ↑ | max Fβ ↑ | max Eφ ↑ | MAE ↓ |
|---|---:|---|---|---:|---:|---:|---:|---:|---:|---:|
| ST++ | 2022 | CVPR | Baseline | 97.38 | 64.24 | 80.80 | 0.7530 | 0.6680 | 0.8480 | 0.0610 |
| ST++ | 2022 | CVPR | +PFD | **98.30** | **70.57** | **84.43** | **0.8466** | **0.7371** | **0.8889** | **0.0207** |
| U²PL | 2022 | CVPR | Baseline | 97.27 | 59.35 | 78.31 | 0.7170 | 0.6190 | 0.8240 | 0.0650 |
| U²PL | 2022 | CVPR | +PFD | **97.96** | **65.69** | **81.82** | **0.8062** | **0.6813** | **0.8738** | **0.0263** |
| CorrMatch | 2024 | CVPR | Baseline | 97.62 | 63.54 | 80.58 | 0.7760 | 0.6510 | 0.8670 | 0.0400 |
| CorrMatch | 2024 | CVPR | +PFD | **98.33** | **69.02** | **83.67** | **0.8359** | **0.7219** | **0.8936** | **0.0209** |
| UniMatch | 2023 | CVPR | Baseline | 97.99 | 67.30 | 82.65 | 0.8040 | 0.6870 | 0.8850 | 0.0290 |
| UniMatch | 2023 | CVPR | +PFD | **98.52** | **73.41** | **85.96** | **0.8468** | **0.7364** | **0.8941** | **0.0179** |
| UniMatch V2 | 2025 | IEEE TPAMI | Baseline | 98.93 | 81.13 | 90.03 | 0.8490 | 0.7610 | 0.9510 | 0.0150 |
| UniMatch V2 | 2025 | IEEE TPAMI | +PFD | **99.17** | **83.65** | **91.41** | **0.9168** | **0.8541** | **0.9580** | **0.0095** |

### ORSI-4199

| Framework | Year | Venue | Method | IoUbg ↑ | IoUfg ↑ | mIoU ↑ | Sα ↑ | max Fβ ↑ | max Eφ ↑ | MAE ↓ |
|---|---:|---|---|---:|---:|---:|---:|---:|---:|---:|
| ST++ | 2022 | CVPR | Baseline | 93.42 | 71.72 | 82.57 | 0.7679 | 0.7180 | 0.8516 | 0.0742 |
| ST++ | 2022 | CVPR | +PFD | **94.71** | **76.26** | **85.49** | **0.8139** | **0.7767** | **0.8932** | **0.0481** |
| U²PL | 2022 | CVPR | Baseline | 93.05 | 69.99 | 81.52 | 0.7708 | 0.7282 | 0.8539 | 0.0715 |
| U²PL | 2022 | CVPR | +PFD | **94.43** | **75.71** | **85.07** | **0.8205** | **0.7949** | **0.8997** | **0.0503** |
| CorrMatch | 2024 | CVPR | Baseline | 94.96 | 77.16 | 86.06 | 0.8230 | 0.7992 | 0.9022 | 0.0490 |
| CorrMatch | 2024 | CVPR | +PFD | **95.74** | **79.92** | **87.83** | **0.8524** | **0.8343** | **0.9234** | **0.0359** |
| UniMatch | 2023 | CVPR | Baseline | 95.19 | 78.04 | 86.61 | 0.8208 | 0.7985 | 0.9080 | 0.0465 |
| UniMatch | 2023 | CVPR | +PFD | **96.11** | **81.89** | **89.00** | **0.8531** | **0.8382** | **0.9307** | **0.0328** |
| UniMatch V2 | 2025 | IEEE TPAMI | Baseline | 96.88 | 85.45 | 91.17 | 0.8613 | 0.8493 | 0.9434 | 0.0343 |
| UniMatch V2 | 2025 | IEEE TPAMI | +PFD | **97.38** | **87.58** | **92.48** | **0.8874** | **0.8855** | **0.9596** | **0.0229** |
