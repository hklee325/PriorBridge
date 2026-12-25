# Environment and comparability

| Context | Recorded or verified stack |
| --- | --- |
| Reference environment locked for corrected evaluation | Windows 11 build 26200, 64-bit Python 3.12.13, PyTorch 2.12.1+cu132, torchvision 0.27.1+cu132, CUDA build 13.2, cuDNN 92000, RTX PRO 5000 Blackwell, NVIDIA driver 596.59 |
| Scientific Python in the reference lock | NumPy 2.3.5, SciPy 1.16.3, scikit-learn 1.7.2, Pillow 12.2.0, pandas 3.0.1, PyYAML 6.0.3, tqdm 4.70.0. The archived environment also included ImageHash, pytest, fvcore and thop. A package's presence in the lock does not by itself identify the operation counter used in Table S9. |
| Subsequent paper efficiency audit | Python 3.12.14, PyTorch 2.12.1+cu132, strict FP32, RTX PRO 5000 Blackwell. The stored figures use the recorded timing run. |
| Public-package checks | Windows with Python 3.12.14. CPU synthetic forward and numerical checks used torch 2.12.1+cu132 and torchvision 0.27.1+cu132. The aggregate figure checks used NumPy 2.3.5, Matplotlib 3.10.8, pypdfium2 5.13.0, Pillow 12.2.0 and locally installed Liberation Sans. No GPU or private model was used for these package checks. |

The historical v1.0.0 validation check of the 45 original selected checkpoints used Python 3.12.14, Windows 11 build 26300, NVIDIA driver 596.86, PyTorch 2.12.1+cu132 and torchvision 0.27.1+cu132 on the RTX PRO 5000 Blackwell. Validation forwards used float32 tensors without autocast. cuDNN TF32 was enabled, matmul TF32 was disabled, and cuDNN benchmarking was disabled. The efficiency table uses its separately recorded strict-FP32 settings.

The archived test intervention used the same accelerator model, PyTorch 2.12.1, CUDA 13.2, FP32 inputs and weights, batch size 16, no autocast, matrix-multiplication TF32 off and cuDNN TF32 on. Procedures for historical replay and private local runs are described in [the diagnostic guide](test_diagnostic.md).

The dependency files describe a usable installation target from the repository root. The numerical and plotting stacks were exercised using installed environments. A clean network installation, Linux, alternative accelerators and full training remain unverified. `requirements.txt` pins shared package release numbers. For the historical CUDA build, first install the cu132 PyTorch and torchvision wheels from the appropriate PyTorch package index. Preserve the driver/build details when comparing timings. The quantitative plots prefer Liberation Sans, followed by Arial and DejaVu Sans. Font choice can change glyph widths and raster output.
