# PFD

**Prototype-Guided Feature Diffusion for Semi-Supervised Remote Sensing Salient Object Detection**

This repository provides the shared PFD module and 10 inference checkpoints across five frameworks for ORSSD and ORSI-4199. [Download the weights](https://github.com/zizizirrr/PFD/releases/tag/pfd-v6-weights). Full training requires a matching upstream detector, its frozen baseline checkpoint, and the dataset split files. Historical runs have not been independently reproduced from a clean checkout.

## Try the module

Install PyTorch in a Python environment and run `python smoke.py` on CPU. The test builds a two-class prototype bank with an ignored region and checks the output of a frozen classifier and feature refiner for shape and finite values.

```python
import torch
from pfd import PFD

state = torch.load("ORSSD_UniMatch_PFD_weights.pth", map_location="cpu", weights_only=True)
refiner = PFD(channels=state["pfd"]["bank.prototypes"].shape[-1], num_classes=2, num_prototypes=4, fixed_gate=state["fixed_gate"])
refiner.load_state_dict(state["pfd"], strict=True)
refiner.eval()
# features and classifier come from the matching frozen detector
with torch.no_grad():
    refined = refiner(features, classifier=classifier)
    logits = classifier(refined)
```

### Fixed inference coefficient

ORSSD, EORSSD and ORSI-4199 use the same effective coefficient **0.16**. The default inference path performs three deterministic updates at timesteps (25, 12, 0) and blends the recovered features with the original features:

$$f_{\mathrm{ref}} = f + 0.16\,(\hat f_0 - f).$$

The blend bypasses the spatial gate and its legacy multiplier. The frozen host and PFD tensors are unchanged. The training scripts explicitly pass `fixed_gate=None` to preserve the original training and validation recipe. During evaluation use the updated PFD module even with an older checkpoint. For old weights without metadata, omit the `fixed_gate` argument to use the default.

The [inference bundles](https://github.com/zizizirrr/PFD/releases/tag/pfd-v6-weights) contain the original tensors plus `fixed_gate`, `dataset` and `host` metadata. Use `state["pfd"]` for ST++, CorrMatch, UniMatch and UniMatch V2. For U2PL load `state["pfd_adapter"]` with the bridge. Its separate outer projection scale is retained. EORSSD results use 600 test images with ground truth thresholded at 128. Both EORSSD PFD evaluation scripts accept `--fixed-gate 0.16 --gt-threshold 128`. EORSSD weights are not included in this release.

## Integrate a detector

Run `python prepare_configs.py` from the repository root before copying any overlays. This restores the 60-epoch reference configurations without overwriting local edits.

For EORSSD, use `hosts/EORSSD` as the working directory. The ResNet-50 entry points are `pfd_v6_pre/train_pfd_v6_pre.py` and `pfd_v6_pre/eval_pfd_v6_pre.py`. For UniMatch V2, use `train_pfd_v6_dpt.py` and `eval_pfd_v6_dpt.py` in the same directory. Adapt the local paths in the DPT files and `runners/run_campaign.sh` before use.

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
| ST++ | 2022 | CVPR | +PFD | **96.45** | **71.32** | **83.89** | **0.8442** | **0.7753** | **0.9159** | **0.0321** |
| U²PL | 2022 | CVPR | Baseline | **93.95** | 48.87 | 71.41 | 0.6501 | 0.5507 | 0.7736 | 0.1286 |
| U²PL | 2022 | CVPR | +PFD | 93.83 | **57.04** | **75.43** | **0.7453** | **0.6451** | **0.8131** | **0.0684** |
| CorrMatch | 2024 | CVPR | Baseline | 96.61 | 70.32 | 83.47 | 0.7850 | 0.7484 | 0.9014 | 0.0385 |
| CorrMatch | 2024 | CVPR | +PFD | **97.90** | **81.57** | **89.73** | **0.8859** | **0.8420** | **0.9479** | **0.0194** |
| UniMatch | 2023 | CVPR | Baseline | 96.76 | 71.87 | 84.31 | 0.8256 | 0.7587 | 0.9045 | 0.0378 |
| UniMatch | 2023 | CVPR | +PFD | **97.59** | **79.48** | **88.53** | **0.8910** | **0.8419** | **0.9414** | **0.0168** |
| UniMatch V2 | 2025 | IEEE TPAMI | Baseline | 96.89 | 74.96 | 85.93 | 0.8300 | 0.7804 | 0.9387 | 0.0369 |
| UniMatch V2 | 2025 | IEEE TPAMI | +PFD | **97.58** | **80.00** | **88.79** | **0.9188** | **0.8931** | **0.9782** | **0.0136** |

### EORSSD

| Framework | Year | Venue | Method | IoUbg ↑ | IoUfg ↑ | mIoU ↑ | Sα ↑ | max Fβ ↑ | max Eφ ↑ | MAE ↓ |
|---|---:|---|---|---:|---:|---:|---:|---:|---:|---:|
| ST++ | 2022 | CVPR | Baseline | 97.38 | 64.24 | 80.81 | 0.7530 | 0.6680 | 0.8480 | 0.0610 |
| ST++ | 2022 | CVPR | +PFD | **98.30** | **70.64** | **84.47** | **0.8448** | **0.7379** | **0.8911** | **0.0199** |
| U²PL | 2022 | CVPR | Baseline | 97.27 | 59.35 | 78.31 | 0.7170 | 0.6190 | 0.8240 | 0.0650 |
| U²PL | 2022 | CVPR | +PFD | **97.98** | **65.94** | **81.96** | **0.8057** | **0.6789** | **0.8761** | **0.0252** |
| CorrMatch | 2024 | CVPR | Baseline | 97.62 | 63.54 | 80.58 | 0.7760 | 0.6510 | 0.8670 | 0.0400 |
| CorrMatch | 2024 | CVPR | +PFD | **98.31** | **68.86** | **83.59** | **0.8345** | **0.7215** | **0.8944** | **0.0207** |
| UniMatch | 2023 | CVPR | Baseline | 97.99 | 67.30 | 82.65 | 0.8040 | 0.6870 | 0.8850 | 0.0290 |
| UniMatch | 2023 | CVPR | +PFD | **98.51** | **73.40** | **85.95** | **0.8481** | **0.7374** | **0.8948** | **0.0179** |
| UniMatch V2 | 2025 | IEEE TPAMI | Baseline | 98.93 | 81.13 | 90.03 | 0.8490 | 0.7610 | 0.9510 | 0.0150 |
| UniMatch V2 | 2025 | IEEE TPAMI | +PFD | **99.17** | **83.67** | **91.42** | **0.9176** | **0.8544** | **0.9584** | **0.0096** |

### ORSI-4199

| Framework | Year | Venue | Method | IoUbg ↑ | IoUfg ↑ | mIoU ↑ | Sα ↑ | max Fβ ↑ | max Eφ ↑ | MAE ↓ |
|---|---:|---|---|---:|---:|---:|---:|---:|---:|---:|
| ST++ | 2022 | CVPR | Baseline | 93.42 | 71.72 | 82.57 | 0.7679 | 0.7180 | 0.8516 | 0.0742 |
| ST++ | 2022 | CVPR | +PFD | **94.74** | **76.29** | **85.51** | **0.8134** | **0.7746** | **0.8914** | **0.0450** |
| U²PL | 2022 | CVPR | Baseline | 93.05 | 69.99 | 81.52 | 0.7708 | 0.7282 | 0.8539 | 0.0715 |
| U²PL | 2022 | CVPR | +PFD | **94.49** | **75.63** | **85.06** | **0.8194** | **0.7937** | **0.9012** | **0.0470** |
| CorrMatch | 2024 | CVPR | Baseline | 94.96 | 77.16 | 86.06 | 0.8230 | 0.7992 | 0.9022 | 0.0490 |
| CorrMatch | 2024 | CVPR | +PFD | **95.71** | **79.72** | **87.72** | **0.8523** | **0.8353** | **0.9241** | **0.0352** |
| UniMatch | 2023 | CVPR | Baseline | 95.19 | 78.04 | 86.61 | 0.8208 | 0.7985 | 0.9080 | 0.0465 |
| UniMatch | 2023 | CVPR | +PFD | **96.11** | **81.78** | **88.94** | **0.8537** | **0.8389** | **0.9314** | **0.0321** |
| UniMatch V2 | 2025 | IEEE TPAMI | Baseline | 96.88 | 85.45 | 91.17 | 0.8613 | 0.8493 | 0.9434 | 0.0343 |
| UniMatch V2 | 2025 | IEEE TPAMI | +PFD | **97.38** | **87.58** | **92.48** | **0.8874** | **0.8855** | **0.9596** | **0.0228** |

## Upstream licenses

<details>
<summary>ST-PlusPlus-master</summary>

```text
MIT License

Copyright (c) 2021 Lihe Yang

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

</details>

<details>
<summary>U2PL-main</summary>

```text
                                 Apache License
                           Version 2.0, January 2004
                        http://www.apache.org/licenses/

   TERMS AND CONDITIONS FOR USE, REPRODUCTION, AND DISTRIBUTION

   1. Definitions.

      "License" shall mean the terms and conditions for use, reproduction,
      and distribution as defined by Sections 1 through 9 of this document.

      "Licensor" shall mean the copyright owner or entity authorized by
      the copyright owner that is granting the License.

      "Legal Entity" shall mean the union of the acting entity and all
      other entities that control, are controlled by, or are under common
      control with that entity. For the purposes of this definition,
      "control" means (i) the power, direct or indirect, to cause the
      direction or management of such entity, whether by contract or
      otherwise, or (ii) ownership of fifty percent (50%) or more of the
      outstanding shares, or (iii) beneficial ownership of such entity.

      "You" (or "Your") shall mean an individual or Legal Entity
      exercising permissions granted by this License.

      "Source" form shall mean the preferred form for making modifications,
      including but not limited to software source code, documentation
      source, and configuration files.

      "Object" form shall mean any form resulting from mechanical
      transformation or translation of a Source form, including but
      not limited to compiled object code, generated documentation,
      and conversions to other media types.

      "Work" shall mean the work of authorship, whether in Source or
      Object form, made available under the License, as indicated by a
      copyright notice that is included in or attached to the work
      (an example is provided in the Appendix below).

      "Derivative Works" shall mean any work, whether in Source or Object
      form, that is based on (or derived from) the Work and for which the
      editorial revisions, annotations, elaborations, or other modifications
      represent, as a whole, an original work of authorship. For the purposes
      of this License, Derivative Works shall not include works that remain
      separable from, or merely link (or bind by name) to the interfaces of,
      the Work and Derivative Works thereof.

      "Contribution" shall mean any work of authorship, including
      the original version of the Work and any modifications or additions
      to that Work or Derivative Works thereof, that is intentionally
      submitted to Licensor for inclusion in the Work by the copyright owner
      or by an individual or Legal Entity authorized to submit on behalf of
      the copyright owner. For the purposes of this definition, "submitted"
      means any form of electronic, verbal, or written communication sent
      to the Licensor or its representatives, including but not limited to
      communication on electronic mailing lists, source code control systems,
      and issue tracking systems that are managed by, or on behalf of, the
      Licensor for the purpose of discussing and improving the Work, but
      excluding communication that is conspicuously marked or otherwise
      designated in writing by the copyright owner as "Not a Contribution."

      "Contributor" shall mean Licensor and any individual or Legal Entity
      on behalf of whom a Contribution has been received by Licensor and
      subsequently incorporated within the Work.

   2. Grant of Copyright License. Subject to the terms and conditions of
      this License, each Contributor hereby grants to You a perpetual,
      worldwide, non-exclusive, no-charge, royalty-free, irrevocable
      copyright license to reproduce, prepare Derivative Works of,
      publicly display, publicly perform, sublicense, and distribute the
      Work and such Derivative Works in Source or Object form.

   3. Grant of Patent License. Subject to the terms and conditions of
      this License, each Contributor hereby grants to You a perpetual,
      worldwide, non-exclusive, no-charge, royalty-free, irrevocable
      (except as stated in this section) patent license to make, have made,
      use, offer to sell, sell, import, and otherwise transfer the Work,
      where such license applies only to those patent claims licensable
      by such Contributor that are necessarily infringed by their
      Contribution(s) alone or by combination of their Contribution(s)
      with the Work to which such Contribution(s) was submitted. If You
      institute patent litigation against any entity (including a
      cross-claim or counterclaim in a lawsuit) alleging that the Work
      or a Contribution incorporated within the Work constitutes direct
      or contributory patent infringement, then any patent licenses
      granted to You under this License for that Work shall terminate
      as of the date such litigation is filed.

   4. Redistribution. You may reproduce and distribute copies of the
      Work or Derivative Works thereof in any medium, with or without
      modifications, and in Source or Object form, provided that You
      meet the following conditions:

      (a) You must give any other recipients of the Work or
          Derivative Works a copy of this License; and

      (b) You must cause any modified files to carry prominent notices
          stating that You changed the files; and

      (c) You must retain, in the Source form of any Derivative Works
          that You distribute, all copyright, patent, trademark, and
          attribution notices from the Source form of the Work,
          excluding those notices that do not pertain to any part of
          the Derivative Works; and

      (d) If the Work includes a "NOTICE" text file as part of its
          distribution, then any Derivative Works that You distribute must
          include a readable copy of the attribution notices contained
          within such NOTICE file, excluding those notices that do not
          pertain to any part of the Derivative Works, in at least one
          of the following places: within a NOTICE text file distributed
          as part of the Derivative Works; within the Source form or
          documentation, if provided along with the Derivative Works; or,
          within a display generated by the Derivative Works, if and
          wherever such third-party notices normally appear. The contents
          of the NOTICE file are for informational purposes only and
          do not modify the License. You may add Your own attribution
          notices within Derivative Works that You distribute, alongside
          or as an addendum to the NOTICE text from the Work, provided
          that such additional attribution notices cannot be construed
          as modifying the License.

      You may add Your own copyright statement to Your modifications and
      may provide additional or different license terms and conditions
      for use, reproduction, or distribution of Your modifications, or
      for any such Derivative Works as a whole, provided Your use,
      reproduction, and distribution of the Work otherwise complies with
      the conditions stated in this License.

   5. Submission of Contributions. Unless You explicitly state otherwise,
      any Contribution intentionally submitted for inclusion in the Work
      by You to the Licensor shall be under the terms and conditions of
      this License, without any additional terms or conditions.
      Notwithstanding the above, nothing herein shall supersede or modify
      the terms of any separate license agreement you may have executed
      with Licensor regarding such Contributions.

   6. Trademarks. This License does not grant permission to use the trade
      names, trademarks, service marks, or product names of the Licensor,
      except as required for reasonable and customary use in describing the
      origin of the Work and reproducing the content of the NOTICE file.

   7. Disclaimer of Warranty. Unless required by applicable law or
      agreed to in writing, Licensor provides the Work (and each
      Contributor provides its Contributions) on an "AS IS" BASIS,
      WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or
      implied, including, without limitation, any warranties or conditions
      of TITLE, NON-INFRINGEMENT, MERCHANTABILITY, or FITNESS FOR A
      PARTICULAR PURPOSE. You are solely responsible for determining the
      appropriateness of using or redistributing the Work and assume any
      risks associated with Your exercise of permissions under this License.

   8. Limitation of Liability. In no event and under no legal theory,
      whether in tort (including negligence), contract, or otherwise,
      unless required by applicable law (such as deliberate and grossly
      negligent acts) or agreed to in writing, shall any Contributor be
      liable to You for damages, including any direct, indirect, special,
      incidental, or consequential damages of any character arising as a
      result of this License or out of the use or inability to use the
      Work (including but not limited to damages for loss of goodwill,
      work stoppage, computer failure or malfunction, or any and all
      other commercial damages or losses), even if such Contributor
      has been advised of the possibility of such damages.

   9. Accepting Warranty or Additional Liability. While redistributing
      the Work or Derivative Works thereof, You may choose to offer,
      and charge a fee for, acceptance of support, warranty, indemnity,
      or other liability obligations and/or rights consistent with this
      License. However, in accepting such obligations, You may act only
      on Your own behalf and on Your sole responsibility, not on behalf
      of any other Contributor, and only if You agree to indemnify,
      defend, and hold each Contributor harmless for any liability
      incurred by, or claims asserted against, such Contributor by reason
      of your accepting any such warranty or additional liability.

   END OF TERMS AND CONDITIONS

   APPENDIX: How to apply the Apache License to your work.

      To apply the Apache License to your work, attach the following
      boilerplate notice, with the fields enclosed by brackets "[]"
      replaced with your own identifying information. (Don't include
      the brackets!)  The text should be enclosed in the appropriate
      comment syntax for the file format. We also recommend that a
      file or class name and description of purpose be included on the
      same "printed page" as the copyright notice for easier
      identification within third-party archives.

   Copyright 2022 SenseTime

   Licensed under the Apache License, Version 2.0 (the "License");
   you may not use this file except in compliance with the License.
   You may obtain a copy of the License at

       http://www.apache.org/licenses/LICENSE-2.0

   Unless required by applicable law or agreed to in writing, software
   distributed under the License is distributed on an "AS IS" BASIS,
   WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
   See the License for the specific language governing permissions and
   limitations under the License.
```

</details>

<details>
<summary>UniMatch-main</summary>

```text
MIT License

Copyright (c) 2022 Lihe Yang

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

</details>

<details>
<summary>UniMatch-V2-main</summary>

```text
MIT License

Copyright (c) 2024 Lihe Yang

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

</details>
