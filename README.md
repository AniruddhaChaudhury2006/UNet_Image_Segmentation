# UNet_Image_Segmentation

# Image Segmentation of Pets using U-Net on Oxford-IIIT Pet Dataset

This repository contains a complete, end-to-end TensorFlow implementation of the **U-Net architecture** for semantic image segmentation using the **Oxford-IIIT Pet Dataset** via TensorFlow Datasets (TFDS).

## Table of Contents
1. [Project Overview](#project-overview)
2. [Dataset](#dataset)
3. [U-Net Architecture](#u-net-architecture)
4. [Data Pipeline & Preprocessing](#data-pipeline--preprocessing)
5. [Training & Loss Configuration](#training--loss-configuration)
6. [Results & Metrics](#results--metrics)
7. [How to Run](#how-to-run)

---

## Project Overview
Semantic segmentation is the task of clustering parts of an image together which belong to the same object class. In this project, we segment pet images into three pixel-level classes:
* **Class 1 (Value 0):** Pixel belonging to the pet (foreground).
* **Class 2 (Value 1):** Pixel bordering the pet (boundary).
* **Class 3 (Value 2):** Pixel belonging to the background.

## Dataset
We use the **Oxford-IIIT Pet Dataset** containing images of 37 pet breeds (cats and dogs). Each image is accompanied by a ground truth pixel-level segmentation mask.
* **Train Split:** 3,680 images
* **Test Split:** 3,669 images
* **Resolution:** Resized dynamically to $128 \times 128$ for U-Net compatibility.

## U-Net Architecture
Our implementation constructs a symmetric encoder-decoder network with skip connections, preserving spatial information across resolutions:

```
Input (128x128x3)
   │
   ├───> [Downsampling Block 1] ────── Skip Connection ─────> [Upsampling Block 9] ───> Logits
   │          │                                                     ▲
   │          ▼                                                     │
   ├───> [Downsampling Block 2] ────── Skip Connection ─────> [Upsampling Block 8]
   │          │                                                     ▲
   │          ▼                                                     │
   ├───> [Downsampling Block 3] ────── Skip Connection ─────> [Upsampling Block 7]
   │          │                                                     ▲
   │          ▼                                                     │
   └───> [Downsampling Block 4] ────── Skip Connection ─────> [Upsampling Block 6]
              │                                                     ▲
              ▼                                                     │
         [Bottleneck / Double Conv (1024 Filters)] ─────────────────┘
```

## Data Pipeline & Preprocessing
To maximize training throughput, the pipeline incorporates:
* **Normalization:** Scales pixel values from $[0, 255]$ to $[0.0, 1.0]$.
* **Augmentation:** Random horizontal flipping applied simultaneously to both images and masks.
* **Performance Optimization:** Leverages `.cache()`, `.shuffle(1000)`, `.batch(64)`, and `.prefetch(AUTOTUNE)` to minimize CPU-to-GPU bottlenecking.

## Training & Loss Configuration
* **Optimizer:** Adam
* **Loss Function:** `SparseCategoricalCrossentropy(from_logits=True)` to dynamically handle raw logits directly from the output layer, avoiding gradient saturation.
* **Epochs:** 20
* **Batch Size:** 64

## Results & Metrics
The model rapidly converged over 20 epochs, successfully mitigating the common background collapse issue:
* **Training Accuracy:** ~88%
* **Validation Accuracy:** ~87%

### Metrics Progress

| Epoch | Training Loss | Validation Loss | Training Accuracy | Validation Accuracy |
| :---: | :-----------: | :-------------: | :---------------: | :-----------------: |
| 1     | 0.9121        | 0.8963          | 57.66%            | 57.30%              |
| 10    | 0.3954        | 0.3805          | 83.86%            | 84.59%              |
| 20    | 0.3002        | 0.3330          | 87.66%            | 86.75%              |

## How to Run
Clone and run the code cells sequentially inside your Google Colab notebook. Make sure your runtime environment has GPU acceleration enabled for faster execution.
