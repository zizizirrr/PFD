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

Work in a disposable checkout of the relevant upstream project. Install its dependencies plus PyYAML, Pillow, NumPy and pysodmetrics. Some hosts also need einops and pretrained backbones. The directories in hosts are overlays. Preserve the upstream package structure, backbones, utility files and license notices. Check the dataset roots, split paths, seeds, classifier dimensions and output paths before running. Historical CLI defaults can refer to a different dataset or prior run. Always pass the matching baseline, PFD weights and a fresh output directory explicitly.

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

## Evaluation scope

Keep validation checkpoint selection separate from final reporting. The evaluation sets have 200 and 2,199 images respectively. Record background IoU, foreground IoU and their mean as percentages. Preserve the original evaluator for the saliency measures. This snapshot makes no claim of numerical parity with all manuscript rows. Exact launch commands for some historical runs remain unverified. Check upstream terms before redistribution.
