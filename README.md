# Compressed-Domain-Image-Classification

## 1. Project Overview

Image classification is a computer vision task that aims to assign a category label to an input image. Traditional image classification models operate on decoded RGB images, which requires JPEG images to be decompressed into the pixel domain before inference.

In this project, we investigate **Compressed-Domain Image Classification**, an approach that aims to classify images directly from JPEG Discrete Cosine Transform (DCT) coefficients without fully decoding them into RGB pixels.

We will use the CIFAR-10 dataset provided by TensorFlow/Keras and compare a conventional RGB-based classification model with a DCT-domain classifier. The main objective is to investigate the trade-off between classification accuracy and inference speed while exploring whether operating in the compressed domain can reduce computational overhead.

## 2. Project Objectives

- Extract JPEG DCT coefficients and prepare them as inputs for a compressed-domain classifier.
- Train a conventional ResNet-based model using decoded RGB images as the baseline.
- Design and train a classifier that operates directly on JPEG DCT coefficients.
- Compare the classification accuracy and inference time of both approaches.
- Investigate the importance of different DCT frequency bands through ablation experiments.
- Evaluate the potential benefits and limitations of compressed-domain image classification.

## 3. Dataset

**Dataset:** CIFAR-10

**Source:** TensorFlow/Keras (`tensorflow.keras.datasets.cifar10`)

CIFAR-10 is a standard image classification dataset containing 60,000 color images of size 32 × 32 pixels, divided into 10 classes.

The dataset contains:
- 50,000 training images.
- 10,000 test images.
- 10 object categories, including airplanes, cars, birds, cats, deer, dogs, frogs, horses, ships, and trucks.

The original CIFAR-10 images will be used to train and evaluate the RGB baseline. For the compressed-domain approach, images will be encoded as JPEG and their quantized DCT coefficients will be extracted directly from the JPEG files.

**Important:** The original CIFAR-10 images are not provided as JPEG files by TensorFlow/Keras. Therefore, JPEG encoding is required before extracting JPEG DCT coefficients. The JPEG quality setting and encoding procedure will be kept consistent throughout the experiments.

## 4. Proposed Approaches

### Approach 1: RGB-Domain Baseline

A ResNet-based classifier will be trained using decoded RGB images.

The pipeline is:

1. Load CIFAR-10 from TensorFlow/Keras.
2. Preprocess and normalize the RGB images.
3. Train the ResNet-based classifier.
4. Record test accuracy and inference time, including image decoding where applicable.

This model will serve as the reference for evaluating the compressed-domain approach.

### Approach 2: JPEG DCT-Domain Classification

A neural network will be trained using JPEG DCT coefficients rather than fully decoded RGB pixels.

The pipeline is:

1. Encode the CIFAR-10 images as JPEG.
2. Extract the quantized DCT coefficients from the JPEG files.
3. Prepare the coefficients in a suitable tensor representation.
4. Design and train a DCT-domain classifier.
5. Record test accuracy and inference time, including DCT extraction or parsing costs where applicable.

This approach aims to investigate whether image classification can be performed efficiently without reconstructing the complete RGB image.

### Approach 3: DCT Frequency-Band Ablation

An ablation study will investigate how different DCT frequency components affect classification performance.

We will compare models using:
- Low-frequency DCT coefficients.
- Low- and mid-frequency coefficients.
- A broader range of DCT coefficients.

The results will help identify which frequency components contribute most to classification accuracy and whether restricting the input to selected coefficients improves computational efficiency.

## 5. Evaluation Metrics

The two main approaches will be evaluated using the following metrics:

- **Classification accuracy:** The percentage of correctly classified test images.
- **Inference time:** The time required to process a fixed number of images.
- **Throughput:** The number of images processed per second.
- **Model parameters:** The number of trainable parameters, to help ensure a fair architectural comparison.
- **Frequency-band performance:** The change in accuracy and speed when different DCT frequency components are used.

All timing experiments will use consistent hardware, batch sizes, and measurement procedures. We will distinguish model-only inference time from end-to-end processing time, including JPEG decoding or coefficient extraction as appropriate.

## 6. Expected Outcomes

By the end of this project, we expect to:

- Develop a working JPEG DCT extraction pipeline.
- Train an RGB-domain baseline and a compressed-domain classifier.
- Compare their classification accuracy and processing speed.
- Determine the impact of DCT frequency selection on performance.
- Discuss the trade-off between computational efficiency and classification accuracy.

## 7. Implemented Work: DCT-Domain Classifier (Approach 2)

This section documents what was implemented for the DCT-domain classifier. The work is split into three notebooks, each with one main function. They run in order and pass data through files.

| Notebook | Main function | Purpose |
|---|---|---|
| `prepare_data.ipynb` | `prepare_data(...)` | Converts images into 8×8-block DCT coefficients (Y, Cb, Cr) and caches them |
| `build_model.ipynb` | `build_model(num_classes)` | Builds the `LateConcat` network, prints parameters per layer, checks the 12 M limit |
| `train_model.ipynb` | `train_model(...)`, `evaluate_and_plot(...)` | Trains with DCT-domain augmentation, saves the best checkpoint, produces the evaluation figures |

### 7.1 Data preparation (`prepare_data.ipynb`)

**Input.** A zip file (or folder) containing `train/`, `test/` and optionally `train_aug/` (generated augmented training images), one sub-folder per class. The split and class of each image are read from its folder names. Up to `MAX_AUG_PER_CLASS = 5000` randomly chosen images per class from `train_aug/` are added to the training set (fixed seed, so the subset is reproducible).

**Conversion pipeline** (per image):

1. Open the image as RGB and resize it to 64 × 64 (bicubic). CIFAR-10's 32 × 32 images are upscaled so that luma gives an 8 × 8 grid of blocks and chroma a 4 × 4 grid.
2. Convert RGB to YCbCr and subtract 128 (the JPEG level shift).
3. Subsample Cb and Cr by 2 in both directions (4:2:0), by averaging 2 × 2 pixels.
4. Apply an orthonormal 8 × 8 block DCT (`scipy.fft.dctn`, `norm="ortho"`) to each channel and round the coefficients to integers.
5. Store the result as float16 tensors, with the 64 frequencies of each block as channels.

**Output tensors:**

| Channel | Shape per image | Meaning |
|---|---|---|
| Y | (64, 8, 8) | 64 DCT frequencies for each of the 8 × 8 luma blocks |
| Cb | (64, 4, 4) | 64 DCT frequencies for each of the 4 × 4 chroma blocks |
| Cr | (64, 4, 4) | same as Cb |

The converted arrays are cached in `cifar10_dct_64.npz` (plus `cifar10_dct_64_test_items.json` with the test image paths), so the slow conversion runs only once.

**Note on JPEG coefficients.** The coefficients are computed from the decoded 64 × 64 pixels with the same steps as JPEG (level shift, YCbCr, 4:2:0, 8 × 8 DCT, rounding). They are **not** read from the entropy-coded bitstream, and the JPEG quantization tables are not applied. This keeps the input in the same block-frequency format that a JPEG decoder exposes, but it is not identical to parsing quantized coefficients from a `.jpg` file as described in Section 4.

### 7.2 Model (`build_model.ipynb`)

The classifier is a ResNet-style network called `LateConcat`, built from torchvision `Bottleneck` blocks. Luma and chroma are processed separately and fused late, once they reach the same spatial size (4 × 4).

```
Y  (64, 8, 8)  -> BatchNorm -> ConvBlock (stride 2) + 3 IdentityBlocks -> (376, 4, 4)
Cb (64, 4, 4)  -> BatchNorm -> Conv3x3 -> BatchNorm -> ReLU            -> (188, 4, 4)
Cr (64, 4, 4)  -> BatchNorm -> Conv3x3 -> BatchNorm -> ReLU            -> (188, 4, 4)

concat (752, 4, 4) -> 5 IdentityBlocks -> block 5 (ConvBlock stride 2 + 2 IdentityBlocks)
                   -> (1508, 2, 2) -> global average pooling -> Dropout(0.5) -> FC(1508 -> 10)
```

**Parameter budget.** The original configuration has 21,964,170 parameters. The model was scaled down to stay at or below **12,000,000 parameters** by multiplying all channel widths by a single width factor `WF = 0.736`, without changing the number of blocks or the layout (widths 128 / 256 / 512 become 94 / 188 / 377). Changing only `WF` makes the model larger or smaller.

| Layer | Parameters |
|---|---|
| `y_bn` | 128 |
| `y_path` | 600,848 |
| `cb` | 108,792 |
| `cr` | 108,792 |
| `rest4` | 3,015,520 |
| `block5` | 8,114,171 |
| `fc` | 15,090 |
| **Total** | **11,963,341 (11.96 M)** |

`build_model` prints this table when it runs and stops with an error if the total exceeds 12 M.

### 7.3 Training and evaluation (`train_model.ipynb`)

**Normalization.** Each of the 64 frequency channels of Y, Cb and Cr is standardized with the mean and standard deviation computed on the training set only.

**Augmentation applied directly on DCT coefficients** (training only). Because the DCT is linear, these operations match their pixel-domain versions:

- *Horizontal flip:* reverse the block order along the width and multiply each coefficient by (−1)^(horizontal frequency). A numerical self-test confirms this equals flipping the pixels.
- *Contrast jitter (luma):* scale all coefficients by a random factor in [0.8, 1.2].
- *Brightness jitter (luma):* add a random offset (up to ±200) to the DC coefficient only.
- *Saturation jitter:* scale the Cb and Cr coefficients by a random factor in [0.8, 1.2].
- *Gaussian noise:* add noise with standard deviation 0.1 to the normalized coefficients.
- *Block dropout:* zero out 10 % of the 8 × 8 blocks at random (all 64 frequencies of a block together).

**Optimization settings:**

| Setting | Value |
|---|---|
| Optimizer | SGD, momentum 0.9, Nesterov |
| Learning-rate schedule | OneCycleLR, max LR 0.1 |
| Weight decay | 1e-3 |
| Loss | Cross-entropy with label smoothing 0.1 |
| Dropout before the classifier | 0.5 |
| Batch size / epochs | 128 / 100 |
| Precision | Mixed precision (AMP) on GPU |
| Seed | 0 |

**Checkpointing and logging.** After every epoch the train/test loss and accuracy and the learning rate are appended to `history.json`. The checkpoint with the best test accuracy is saved to disk.

**Evaluation outputs** (`evaluate_and_plot`). It reloads the best checkpoint, then saves: learning curves (loss, accuracy, learning rate), per-class accuracy, a normalized confusion matrix, example predictions (random and misclassified), mean DCT energy maps for Y/Cb/Cr, and a CSV of the most confused class pairs.

### 7.4 How to run

1. Upload `cifar10_jpegs.zip` (with `train/`, `test/`, optionally `train_aug/`) to the working directory and set `RAW_PATH` in `prepare_data.ipynb`.
2. Run `prepare_data.ipynb`. It produces `cifar10_dct_64.npz` and `cifar10_dct_64_test_items.json`.
3. (Optional) Run `build_model.ipynb` to check the architecture and the parameter count.
4. Run `train_model.ipynb`. It trains, saves the best checkpoint, and writes the figures to the results folder.

Requirements: Python 3, PyTorch, torchvision, NumPy, SciPy, Pillow, tqdm, matplotlib. A GPU is recommended.

### 7.5 Results

| Model | Parameters | Test accuracy | Inference time / throughput |
|---|---|---|---|
| RGB ResNet baseline | _to be filled_ | _to be filled_ | _to be filled_ |
| DCT-domain `LateConcat` | 11,963,341 | _to be filled after training_ | _to be filled_ |

Inference time, throughput and the frequency-band ablation (Approach 3) are not measured by the notebooks above and still need to be added.

### 7.6 Limitations

- The test split is used to select the best checkpoint, so the reported test accuracy is slightly optimistic. A held-out validation split would give a cleaner estimate.
- The coefficients are recomputed from decoded pixels (see the note in 7.1), not parsed from JPEG files, so the extraction cost is not the cost of JPEG parsing.
- Images are upscaled from 32 × 32 to 64 × 64 before the DCT.

## 8. Reference
