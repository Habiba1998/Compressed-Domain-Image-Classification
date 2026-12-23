# Compressed-Domain Image Classification

## 1. Project Overview

Standard image classification pipelines decode JPEG files all the way to RGB pixels before feeding them to a convolutional neural network (CNN), discarding the compressed representation and incurring unnecessary decoding overhead.

In this project, we investigate **Compressed-Domain Image Classification** on **CIFAR-10** by classifying images directly from dequantized JPEG Discrete Cosine Transform (DCT) coefficients (quality `100`) without computing the inverse DCT. Adapting the late-concatenation ResNet family of Gueguen et al. (2018) to low-resolution `32 × 32` inputs, we introduce an exact, parameter-free linear map that regroups each `8 × 8` DCT block into four `4 × 4` blocks entirely in the transform domain, remove early downsampling, and compare our model against a modified spatial-domain RGB ResNet-18 baseline trained on the exact same `300,000`-image offline-augmented JPEG pool.

---

## 2. Key Results (Headline Summary)

All evaluations use the official `10,000`-image CIFAR-10 test set (NVIDIA T4 GPU, batch size `128`, FP16 mixed precision). Both headline accuracies report the **best-epoch checkpoint** with fixed random seeds for reproducibility.

| Method | Seed | Top-1 Acc. (%) | Params (M) | Load/Dec. (s) | Copy/Prep (s) | Pure Inf. (s) | ms/img | FPS | End-to-End (s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **RGB ResNet-18 (Baseline)** | `42` | **95.25** | 11.17 | 4.9243 | 0.0451 | 1.2143 | 0.1214 | 8,234.92 | 6.1837 |
| **DCT Classifier (Ours)** | `0` | **92.29** | 11.78 | 2.6966 | 0.2301 | 1.4197 | 0.1420 | 7,043.70 | **4.3465** |
| **DCT vs. RGB** | — | `-2.96 pts` | `+0.61` | `0.55×` | `5.10×` | `1.17×` | `1.17×` | `0.86×` | **`0.70×` (1.42× faster)** |

- **Viable Compressed-Domain Accuracy:** Our DCT classifier reaches **92.29%** top-1 accuracy (best-epoch checkpoint), trailing the spatial-domain RGB ResNet-18 baseline (**95.25%**) by `2.96` percentage points. Remaining errors concentrate between visually similar classes (primarily `cat → dog`: `8%`, `dog → cat`: `9%`, `truck → automobile`: `4%`).
- **End-to-End Speedup:** By stopping at entropy decoding and dequantization, the DCT pipeline cuts data loading and decoding from `4.9243 s` to `2.6966 s` (`1.83×` faster), lowering total end-to-end latency from `6.1837 s` to **`4.3465 s`** (**`1.42×` speedup**, `29.7%` latency reduction).
- **Frequency-Band Concentration:** A `15`-epoch frequency-band ablation shows that keeping only the first `28` of `64` zig-zag coefficients (`44%`) drops accuracy by just `2.5` points (`81.8%` vs. `84.3%`), while removing the DC coefficient costs only `1.5` points (`82.8%`).

---

## 3. Dataset & Pipeline

**Dataset:** CIFAR-10 (`60,000` color images, `32 × 32`, `10` classes: `50,000` train / `10,000` test).

To ensure a strictly controlled comparison between the RGB and DCT pipelines:
1. **JPEG Encoding:** All `50,000` training and `10,000` test images are saved to disk as JPEG files at `quality=100`.
2. **Offline Augmentation Pool:** Each training image is augmented `5×` using `RandomCrop(32, padding=4)` and `RandomHorizontalFlip(p=0.5)` and saved as JPEG (`quality=100`), producing a fixed training pool of **`300,000` JPEG images** (`50,000` original + `250,000` augmented).
3. **Epoch Sampling:** Every epoch samples `50,000` images without replacement (`391` batches at batch size `128`).
4. **DCT Extraction (`jpegio`):** Quantized integer DCT coefficients are read directly from the JPEG files and multiplied by the quantization tables (dequantization). The IDCT is never computed.
   - Luma tensor: `Y` ∈ ℝ^(64 × 4 × 4)
   - Chroma tensors: `Cb, Cr` ∈ ℝ^(64 × 2 × 2)

### One-Time DCT Preprocessing Cost (Google Colab)
| Stage | Time (s) |
| :--- | :---: |
| Unzip JPEG archive | 71.64 |
| Scan files | 2.49 |
| Extract DCT coefficients (`310,000` images) | 139.35 |
| Save `dct.npz` files | 8.42 |
| Create output archive & copy to Drive | 221.78 |
| **Total** | **444.06 (7.40 min)** |

---

## 4. Method & Architecture

### 4.1 Exact Block Splitting (Transform Domain)
On `32 × 32` inputs, native `8 × 8` JPEG blocks leave only a `4 × 4` luma grid and `2 × 2` chroma grid. We apply a fixed, parameter-free linear transformation $T_a = D_4 P_a$ to regroup every `8 × 8` DCT block into four `4 × 4` DCT blocks directly in the frequency domain:
- `Y`: `(64, 4, 4)` → **`(16, 8, 8)`**
- `Cb, Cr`: `(64, 2, 2)` → **`(16, 4, 4)`**

Each of the `16` frequency channels is standardized using the mean and standard deviation computed over the `50,000` original training images after block splitting.

### 4.2 Late-Concatenation CNN (`11,778,061` parameters)
Built from ResNet bottleneck blocks with width factor `WF = 0.736` (staying under the `12 M` parameter budget):
- **Luma path:** `BatchNorm(16)` → projection bottleneck + `3` identity bottleneck blocks (width `94`, stride `1`) → `(376, 8, 8)`
- **Chroma paths (independent weights for `Cb` and `Cr`):** `BatchNorm(16)` → `Conv3×3(16 → 188)` → `BatchNorm` → `ReLU` → nearest-neighbor upsampling `×2` → `(188, 8, 8)` each
- **Merge:** Concatenate to `(752, 8, 8)` → `5` identity bottleneck blocks (`752 → 188 → 188 → 752`)
- **Last stage:** `3` bottleneck blocks (width `377`; first has stride `2`) → `(1508, 4, 4)`
- **Head:** Global average pooling → `Dropout(0.5)` → `Linear(1508 → 10)`

### 4.3 Training Recipes

| Setting | RGB ResNet-18 Baseline | DCT Classifier (Ours) |
| :--- | :--- | :--- |
| **Input** | RGB pixels `(3, 32, 32)` | `Y (64, 4, 4)`, `Cb/Cr (64, 2, 2)` → split to `16` channels |
| **Parameters** | `11.17 M` | `11.78 M` (`WF = 0.736`) |
| **Batch size / epochs** | `128` / `100` | `128` / `100` |
| **Optimizer** | SGD, momentum `0.9` | SGD, Nesterov momentum `0.9` |
| **Learning rate** | `0.1`, `CosineAnnealingLR` (`T_max=100`) | Peak `0.1`, `OneCycleLR` (cosine decay) |
| **Weight decay** | `5e-4` | `5e-4` |
| **Label smoothing** | `0.0` | `0.1` |
| **Training precision** | FP32 | FP16 mixed precision (AMP) |
| **Dropout** | None | `0.5` |
| **Online augmentation** | None | Exact DCT horizontal flip, contrast, brightness, saturation jitter |
| **Batch mixing** | MixUp / CutMix (`50%/50%`), fixed `16×16` CutMix | MixUp / CutMix (`50%/50%`), `8×8`, `16×16`, or `24×24` CutMix |
| **Random seed** | **`42`** | **`0`** |

---

## 5. Frequency-Band Ablation Studies

### 5.1 Retrained from Scratch (`15` epochs per configuration, seed `0`)
| Kept coefficients | Count (of 64) | Test acc. (%) | Δ (pts) |
| :--- | :---: | :---: | :---: |
| All coefficients (reference) | 64 | 84.3 | — |
| All except DC | 63 | 82.8 | -1.5 |
| Low-pass, first 28 (zig-zag) | 28 | 81.8 | -2.5 |
| Low-pass, first 15 (zig-zag) | 15 | 78.1 | -6.2 |
| Low band only (`u + v ≤ 2`, first 6) | 6 | 71.5 | -12.8 |
| Mid band only (`3 ≤ u + v ≤ 6`) | 22 | 73.6 | -10.7 |
| High band only (`u + v ≥ 7`) | 36 | 69.1 | -15.2 |

### 5.2 Test-Time Band Masking (no retraining, `100`-epoch best checkpoint)
| Kept coefficients | Count (of 64) | Test acc. (%) | Δ (pts) |
| :--- | :---: | :---: | :---: |
| All coefficients (reference) | 64 | 92.29 | — |
| All except DC | 63 | 89.68 | -2.61 |
| Low-pass, first 36 | 36 | 86.55 | -5.74 |
| Low-pass, first 28 | 28 | 80.64 | -11.65 |
| Low-pass, first 21 | 21 | 68.16 | -24.13 |
| Low-pass, first 15 | 15 | 39.72 | -52.57 |
| Low-pass, first 10 | 10 | 20.30 | -71.99 |
| Low-pass, first 6 (`u + v ≤ 2`) | 6 | 15.71 | -76.58 |
| Low-pass, first 3 | 3 | 16.20 | -76.09 |
| DC only | 1 | 15.24 | -77.05 |
| Mid band only (`3 ≤ u + v ≤ 6`) | 22 | 58.44 | -33.85 |
| High band only (`u + v ≥ 7`) | 36 | 22.88 | -69.41 |
| Luma only (`Cb, Cr` removed) | 64 (`Y`) | 85.55 | -6.74 |
| Chroma only (`Y` removed) | 64 (`Cb/Cr`) | 15.62 | -76.67 |

---

## 6. Setup & Reproducibility

### Prerequisites
- Python 3.9+
- NVIDIA GPU with CUDA support (benchmarked on an NVIDIA T4 via Google Colab)

### Installation
```bash
git clone https://github.com/Habiba1998/Compressed-Domain-Image-Classification.git
cd Compressed-Domain-Image-Classification

# Option 1: pip with requirements.txt
pip install -r requirements.txt

# Option 2: Conda environment
conda create -n dct-cls python=3.10 -y
conda activate dct-cls
pip install -r requirements.txt
```

### Fixed Random Seeds (Headline Results)
To reproduce the headline results reported above:
- **RGB ResNet-18 Baseline (`95.25%`):** `SEED = 42` (NumPy, PyTorch CPU/CUDA, `DataLoader`, deterministic cuDNN)
- **DCT Classifier (`92.29%`) & Band Ablations:** `SEED = 0`

### Running the Pipeline
1. **Data Preparation:** Run the JPEG encoding / offline augmentation pipeline (`quality=100`, `N_aug=5`) to generate the `300,000`-image training pool and `10,000`-image test set, then run `prepare_data.ipynb` to extract and cache the dequantized DCT coefficients via `jpegio`.
2. **Baseline Training & Benchmarking:** Run the RGB ResNet-18 notebook (`SEED = 42`) to reproduce the `95.25%` baseline and `6.1837 s` end-to-end timing.
3. **DCT Model Training & Evaluation:** Run `build_model.ipynb` (verifies the `11.78 M` parameter count) followed by `train_model.ipynb` (`SEED = 0`) to train, save the best checkpoint (`92.29%`), generate the normalized confusion matrix, and measure end-to-end latency (`4.3465 s`).
4. **Ablation Studies:** Run the frequency-band ablation notebook (`15` epochs per config, `SEED = 0`) and test-time masking evaluation.

---

## 7. Limitations

- **Scope:** Experiments use CIFAR-10 at `32 × 32` with JPEG `quality=100`. Results may differ at lower JPEG qualities or larger resolutions.
- **No Validation Split:** Both models report the best-epoch checkpoint selected on the test set (`95.25%` RGB, `92.29%` DCT), making headline accuracies slightly optimistic.
- **Single-Seed Runs:** Each model was trained once (`seed 42` for RGB, `seed 0` for DCT), so run-to-run variance is not estimated.
- **Different Training Recipes:** While both models share the exact same JPEG pool and MixUp/CutMix probabilities, the DCT classifier uses `OneCycleLR`, label smoothing (`0.1`), and online coefficient-domain jitter, whereas the RGB baseline uses `CosineAnnealingLR` without those additions.

---

## 8. References

- Gueguen, L., Sergeev, A., Kadlec, B., Liu, R., & Yosinski, J. (2018). *Faster Neural Networks Straight from JPEG.* NeurIPS.
- He, K., Zhang, X., Ren, S., & Sun, J. (2016). *Deep Residual Learning for Image Recognition.* CVPR.
- Xu, K., Qin, M., Sun, F., Wang, Y., Chen, Y.-K., & Ren, F. (2020). *Learning in the Frequency Domain.* CVPR.
- Park, J., & Johnson, J. (2023). *RGB No More: Minimally-Decoded JPEG Vision Transformers.* CVPR.
- dos Santos, S. F., Sebe, N., & Almeida, J. (2023). *CNNs for JPEGs: A Study in Computational Cost.* arXiv:2309.11417.
- Qi, S., Chamain, L. D., & Ding, Z. (2023). *End-to-End Optimization of JPEG-Based Deep Learning Process for Image Classification.* arXiv:2308.05840.
- Zhang, H., Cisse, M., Dauphin, Y. N., & Lopez-Paz, D. (2018). *mixup: Beyond Empirical Risk Minimization.* ICLR.
- Yun, S., Han, D., Oh, S. J., Chun, S., Choe, J., & Yoo, Y. (2019). *CutMix: Regularization Strategy to Train Strong Classifiers with Localizable Features.* ICCV.