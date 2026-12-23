# PFD

**Prototype-Guided Feature Diffusion for Semi-Supervised Remote Sensing Salient Object Detection**

This research snapshot provides the common PFD v6 module and host-specific integration files for ORSSD and ORSI-4199. It includes no images, model weights, private logs or manuscript. Full training requires a matching upstream detector, its frozen baseline checkpoint, and the dataset split files. Historical runs have not been independently reproduced from a clean checkout.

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

## ORSI-4199 · Test2199

Only +PFD results on the 2,199 ORSI-4199 test images are listed here. These are archived test scores. Validation mIoU is used for checkpoint selection only. No baseline scores or paired gains are reported here.

| Framework | Method | BG IoU (%) | FG IoU (%) | mIoU (%) | Sα | max Fβ | max Eφ | MAE |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| ST++ | PFD_v6 | 94.71 | 76.26 | 85.49 | 0.8139 | 0.7767 | 0.8932 | 0.0481 |
| U2PL | PFD_v6 | 94.43 | 75.71 | 85.07 | 0.8205 | 0.7949 | 0.8997 | 0.0503 |
| CorrMatch | PFD_v6 | 95.74 | 79.92 | 87.83 | 0.8524 | 0.8343 | 0.9234 | 0.0359 |
| UniMatch | PFD_v6 | 96.11 | 81.89 | 89.00 | 0.8531 | 0.8382 | 0.9307 | 0.0328 |
| UniMatch V2 | PFD_v6 | 97.38 | 87.58 | 92.48 | 0.8874 | 0.8855 | 0.9596 | 0.0229 |

UniMatch V2 uses the archived seed-43 PFD checkpoint.

[Test records](test2199.json) contain fractions, pooled counts, relative checkpoint and record paths, and SHA-256 digests for the five PFD weights. Run node verify-test2199.cjs to check the table without loading any weights. Read only the on record for U2PL and PFD_v6 for the other four hosts. The dataset identifier orssd in some YAML files is a legacy loader alias. For these runs the image directory must be ORSI-4199 and the test image count must be 2,199. Use the ORSI-4199 configs and separate output directories.
