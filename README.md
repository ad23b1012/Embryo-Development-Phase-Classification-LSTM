# Human Embryo Phase Classification — CNN + LSTM

> Temporal sequence-based classification of 16 human embryo developmental phases  
> using a MobileNetV2 spatial encoder and a 2-layer LSTM temporal encoder,  
> trained with a custom CDF-based ordinal loss function.

---

## Table of Contents

1. [Project Overview](#1-project-overview)
2. [Dataset](#2-dataset)
3. [Why CNN + LSTM](#3-why-cnn--lstm)
4. [Architecture](#4-architecture)
5. [Loss Function](#5-loss-function)
6. [Data Pipeline](#6-data-pipeline)
7. [Training Strategy](#7-training-strategy)
8. [Results](#8-results)
9. [File Structure](#9-file-structure)
10. [How to Run](#10-how-to-run)
11. [Configuration Reference](#11-configuration-reference)

---

## 1. Project Overview

Embryo viability assessment in IVF clinics relies on time-lapse imaging — cameras capture embryo development every few minutes over several days. Clinicians must manually identify which **developmental phase** the embryo has reached at each point in time. This is tedious, subjective, and operator-dependent.

This project automates that classification. Given a short sliding window of consecutive frames from a time-lapse embryo video, the model predicts which of **16 developmental phases** the embryo is currently in.

### The 16 Phases (in strict biological order)

| Index | Phase | Description |
|-------|-------|-------------|
| 0  | `tPB2`  | Second polar body extrusion |
| 1  | `tPNa`  | Pronuclei appearing |
| 2  | `tPNf`  | Pronuclei fading |
| 3  | `t2`    | 2-cell stage |
| 4  | `t3`    | 3-cell stage |
| 5  | `t4`    | 4-cell stage |
| 6  | `t5`    | 5-cell stage |
| 7  | `t6`    | 6-cell stage |
| 8  | `t7`    | 7-cell stage |
| 9  | `t8`    | 8-cell stage |
| 10 | `t9+`   | 9+ cell stage |
| 11 | `tM`    | Morula |
| 12 | `tSB`   | Start blastulation |
| 13 | `tB`    | Blastocyst |
| 14 | `tEB`   | Expanded blastocyst |
| 15 | `tHB`   | Hatching blastocyst |

These phases are **biologically ordered** — an embryo always progresses forward through this sequence and never skips or reverses. This ordering is a critical constraint that the loss function explicitly exploits.

---

## 2. Dataset

- **Source:** [Embryo Dataset on Kaggle](https://www.kaggle.com/datasets/abhishekbuddiga06/embryo-dataset)
- **Videos:** ~704 time-lapse embryo recordings
- **Annotations:** Per-video CSV files with `(phase, start_frame, end_frame)` rows
- **Images:** JPEG frames extracted from time-lapse videos, stored per embryo folder

### Class Imbalance

The dataset is **heavily imbalanced** by design — phases like `tHB` (hatching blastocyst) are biologically rare and very few embryos reach that stage in vitro. The table below shows a representative distribution:

| Phase | Approx. train frames |
|-------|---------------------|
| `t9+` | ~36,000 |
| `tPNa`| ~30,000 |
| `tHB` | ~89 |

This imbalance is addressed by **balanced class weights** clipped to `[0.3, 5.0]` to prevent rare classes from producing catastrophically large gradients.

---

## 3. Why CNN + LSTM

### The core question: why not just classify single frames?

A single-frame classifier asks: *"What does this frame look like?"*  
Our model asks: *"Given the last 8 frames of how this embryo has been evolving, what phase has it just reached?"*

The difference matters because many embryo phases **look nearly identical in a single frame**. An embryo entering `t5` and one leaving `t5` can produce frames that are visually indistinguishable. Only by observing the **trajectory** — how the cell structure has been changing over time — can the correct phase be confidently assigned.

### Why not ConvLSTM?

A ConvLSTM maintains the full spatial feature map `(H × W)` through every LSTM timestep. Its gates operate on entire feature maps rather than flat vectors. This is the right choice when **where** something is in the frame evolves over time — cloud movement prediction, video segmentation, optical flow.

For embryo phase classification we do not care about spatial tracking. We care about **what the embryo looks like** at each frame and **how that appearance is changing**. The right decomposition is:

| Component | Role | Why |
|-----------|------|-----|
| CNN | Spatial encoder | Compresses `(3, H, W)` → 1280-d vector capturing *what* the frame looks like |
| LSTM | Temporal encoder | Reasons over ordered sequence of vectors, capturing *how* appearance changes |

ConvLSTM would be 10–20× more memory-heavy for no accuracy gain on this task.

### Why not a Transformer?

Vision Transformers require large datasets and long training to outperform CNNs. Our per-class counts are in the thousands to tens-of-thousands range — not the millions needed for ViT to shine. Additionally, our sequences are short (`SEQ_LEN=8`) and strictly ordered, which is exactly the use case LSTMs were designed for. The LSTM hidden state accumulates a compact temporal summary without the quadratic attention cost.

### Why MobileNetV2 as the CNN backbone?

| Backbone | Parameters | ImageNet Top-1 | Why chosen |
|----------|-----------|----------------|------------|
| ResNet-50 | 25M | 76.1% | Too heavy for T4 with SEQ_LEN=8 |
| EfficientNet-B4 | 19M | 83.0% | Good but slower per frame |
| **MobileNetV2** | **3.4M** | **71.8%** | Fast per-frame, fits 8 frames × 16 batch in GPU RAM |

With `BATCH_SIZE=16` and `SEQ_LEN=8`, each forward pass processes `16×8 = 128` frames simultaneously through the CNN. MobileNetV2's depthwise separable convolutions make this feasible on a 15GB T4.

### What the LSTM hidden state represents

After the CNN encodes each frame to a 1280-d vector, the LSTM processes the sequence of 8 such vectors. Its hidden state at each step accumulates a **running summary of developmental trajectory**:

```
Frame 1 → h₁ : "embryo looks like early t4"
Frame 2 → h₂ : "still t4 but cells slightly more defined"
...
Frame 8 → h₈ : "trajectory is consistent with t5 transition" → predict t5
```

The final hidden state `h₈` is what gets classified. This is the **nowcasting formulation** — predict the current phase given recent history.

---

## 4. Architecture

```
Input  (B, T, 3, 112, 112)          B=batch, T=SEQ_LEN=8
  │
  ├─ reshape → (B·T, 3, 112, 112)
  │
  ├─ MobileNetV2 features           shared weights across all T frames
  │    └─ 19 inverted residual blocks
  │    └─ AdaptiveAvgPool2d(1)
  │    └─ output: (B·T, 1280)
  │
  ├─ reshape → (B, T, 1280)         restore temporal dimension
  │
  ├─ LSTM
  │    input_size  = 1280
  │    hidden_size = 256
  │    num_layers  = 2
  │    dropout     = 0.3  (between layers)
  │    bidirectional = False         unidirectional = nowcasting
  │    └─ final hidden state hn[-1] : (B, 256)
  │
  ├─ Dropout(0.3)
  │
  └─ Linear(256 → NUM_CLASSES)      logits (B, 16)
```

### Key design decisions

**Unidirectional LSTM:** We use last-frame labelling — the label assigned to each window is the phase of the *last* frame. A unidirectional LSTM is the correct choice because it reads frames in order and its final hidden state represents the state *at* the last frame, not the middle. A bidirectional LSTM would require centre-frame labelling.

**Shared CNN weights:** The same MobileNetV2 backbone processes every frame in the window. This is not just a memory saving — it enforces that the model learns a consistent visual feature space across all timesteps, so the LSTM is comparing like-with-like when it reasons about change.

**Two LSTM layers:** The first layer captures low-level temporal patterns (is the cell count increasing?). The second layer captures higher-order dynamics (is the rate of change accelerating?). Dropout between layers prevents co-adaptation.

---

## 5. Loss Function

### Why not just cross-entropy?

Standard cross-entropy treats all misclassifications equally. But predicting `t4` for an embryo that is actually in `t5` is a much smaller error than predicting `tHB`. The phases form a strict biological sequence — errors should be penalised proportionally to how far away they are in phase-space.

### FinalOrdinalLoss — three components

```
L_total = L_ce  +  λ · mean(L_focal · L_ord)
```

#### Component 1 — Weighted Cross-Entropy with Label Smoothing

```python
L_ce = CrossEntropyLoss(weight=class_weights, label_smoothing=0.1)
```

- `class_weights` corrects for the severe class imbalance (tHB has ~89 frames vs t9+ with ~36,000)
- `label_smoothing=0.1` prevents the model from becoming overconfident — it distributes 10% of the probability mass across all other classes, improving generalisation
- Weights are clipped to `[0.3, 5.0]` to prevent rare classes producing catastrophically large gradients

#### Component 2 — Focal Confidence Penalty

```python
p_y   = softmax(logits)[batch_idx, y]        # probability assigned to true class
focal = (1 - p_y) ** γ                        # γ = 2.0
```

When the model is already confident about the correct class (`p_y → 1`), `focal → 0` and the ordinal term is suppressed. When the model is uncertain (`p_y → 0`), `focal → 1` and the ordinal term is amplified. This **focuses ordinal correction on uncertain predictions** and prevents it from destabilising well-learned classes.

#### Component 3 — CDF Ordinal Distance

```python
cdf_pred = cumsum(softmax(logits), dim=1)
cdf_true = (class_indices >= y).float()       # step function at true class
L_ord    = mean((cdf_pred - cdf_true)² )
```

This is the core ordinal term. The CDF of a perfect prediction at class `y` is a step function jumping from 0 to 1 at position `y`. If the model places probability mass far from `y` — say predicting `tHB` when the true phase is `tPNa` — the CDF difference is large across many positions, producing a large penalty.

Contrast with a prediction that is wrong by one phase: the CDF difference is small and localised. The quadratic penalty therefore naturally encodes **phase distance** without requiring an explicit distance matrix.

#### Why λ = 0.1 and not 0.5?

The CDF ordinal term sums errors across all 16 class positions simultaneously, producing gradients roughly 4–8× larger than a distance-based ordinal term at the same λ. At `λ=0.5` and random initialisation, the ordinal term overwhelms cross-entropy before the model has learned anything, causing training to collapse to Val F1 = 0.0000. Setting `λ=0.1` lets cross-entropy stabilise the model in early epochs, after which the ordinal term refines predictions toward biologically consistent phase assignments.

---

## 6. Data Pipeline

### Step 1 — Build DataFrame

All frames within every annotated phase range are loaded. No intra-video sub-sampling is ever performed — the full temporal resolution of every video is preserved.

```
annotation CSV:  phase=t5, start=120, end=145
→ frames 120, 121, 122, ..., 144 all loaded
```

### Step 2 — Embryo-Level Split

The train/val/test split is on **embryo identity**, never on individual frames. This is non-negotiable — frames from the same embryo are highly temporally correlated. Splitting on frames would cause data leakage where the model sees nearly identical images at training time and evaluation time.

```
704 embryos → 70% train | 15% val | 15% test
                (no embryo appears in more than one split)
```

**Rare class guarantee:** Embryos containing `tHB` frames are force-assigned to train before the random split. Since `tHB` has only ~89 frames across 5 embryos, a random split would likely put all of them in val or test, making it impossible for the model to learn this class.

### Step 3 — Sequence Construction

A sliding window of `SEQ_LEN=8` frames is extracted from each embryo independently with `SEQ_STRIDE=4`:

```
Embryo frames: [f0, f1, f2, f3, f4, f5, f6, f7, f8, f9, f10, f11, ...]

Window 0: [f0..f7]  → label = phase(f7)
Window 1: [f4..f11] → label = phase(f11)
Window 2: [f8..f15] → label = phase(f15)
```

Overlapping windows (`stride < seq_len`) increase the number of training sequences by reusing frames with different context, which is especially important for rare phases where total frame count is low.

### Step 4 — Augmentation

Training augmentation is applied per-frame inside the Dataset:

| Transform | Purpose |
|-----------|---------|
| `CenterCrop(112)` | Remove border artefacts from time-lapse optics |
| `RandomHorizontalFlip(0.5)` | Embryo orientation is arbitrary |
| `RandomVerticalFlip(0.2)` | Less common but valid |
| `RandomRotation(15°)` | Embryo can rotate slightly in well |
| `ColorJitter(0.2, 0.2, 0.2)` | Normalise for microscope illumination variation |
| `RandomErasing(0.1)` | Simulate partial occlusion / debris |
| `Normalize([0.5], [0.5])` | Centre pixel values around zero |

Val and test use only `CenterCrop + ToTensor + Normalize` — no stochastic transforms.

---

## 7. Training Strategy

### Optimiser — Adam

Adam with `lr=3e-4` and `weight_decay=1e-4`. Weight decay provides L2 regularisation, preventing large weights on the fully connected head from overfitting to the training split.

### Learning Rate Schedule — CosineAnnealingLR

```
LR decays from 3e-4 → 1e-6 following a cosine curve over NUM_EPOCHS
```

Cosine annealing avoids the sharp LR drops of step schedulers that can destabilise LSTM hidden states. The smooth decay allows the model to converge gradually without oscillating.

### Mixed Precision — AMP

```python
with torch.amp.autocast("cuda"):
    logits = model(seqs)
    loss   = loss_fn(logits, labels)
```

AMP runs the forward pass in `float16` and the loss scaling / gradient update in `float32`. This roughly doubles throughput on T4 GPUs while maintaining numerical stability via `GradScaler`.

### Gradient Clipping

```python
torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
```

Clips the global gradient norm to 1.0 before every optimiser step. LSTMs are prone to exploding gradients during backpropagation through time — this is essential for stable training with 2 LSTM layers.

### Early Stopping

```
patience = 4 epochs
metric   = validation weighted F1
```

If val F1 does not improve by at least `1e-4` for 4 consecutive epochs, training stops and the best weights are restored. This prevents overfitting on the training split while allowing up to 12 epochs if the model keeps improving.

### Reproducibility

```python
random.seed(42)
np.random.seed(42)
torch.manual_seed(42)
torch.cuda.manual_seed_all(42)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark     = False
```

Full determinism is enforced across Python, NumPy, and PyTorch so results are exactly reproducible across runs.

---

## 8. Results

| Metric | Value |
|--------|-------|
| Test Accuracy | **0.3448** |
| Test F1 (weighted) | **0.3585** |

### Comparison with baseline

| Model | Loss | Test F1 |
|-------|------|---------|
| CNN+LSTM (baseline) | CrossEntropy | 0.3314 |
| CNN+LSTM (baseline) | HybridLoss | 0.3369 |
| **CNN+LSTM (this work)** | **FinalOrdinalLoss** | **0.3585** |

The FinalOrdinalLoss outperforms both baseline variants by exploiting the strict biological ordering of phases — a property neither standard cross-entropy nor the distance-based hybrid loss fully captures.

---

## 9. File Structure

```
embryo_final.py                  ← complete training notebook (14 cells)
README.md                        ← this file

/kaggle/input/
  embryo-dataset/
    embryo_dataset/              ← per-embryo image folders
    embryo_dataset_annotations/  ← per-embryo phase CSV files

/kaggle/working/
  embryo_cnn_lstm_final_ordinal.pth   ← saved model checkpoint
```

### Checkpoint contents

```python
{
  "model_state_dict": ...,    # CNNLSTMClassifier weights (unwrapped)
  "history"         : [...],  # per-epoch loss / acc / f1
  "loss_type"       : "FinalOrdinalLoss",
  "test_acc"        : 0.3448,
  "test_f1"         : 0.3585,
  "config"          : {
      "SEQ_LEN", "SEQ_STRIDE", "IMG_SIZE", "CROP_SIZE",
      "LSTM_HIDDEN", "LSTM_LAYERS", "LSTM_DROPOUT",
      "FREEZE_UP_TO", "NUM_CLASSES", "VIDEO_SAMPLE_FRAC", "PHASES"
  }
}
```

---

## 10. How to Run

### Requirements

```
torch >= 2.0
torchvision
scikit-learn
pandas
numpy
tqdm
matplotlib
seaborn
Pillow
kagglehub
```

### Steps

**1. Download data**
```python
import kagglehub
kagglehub.dataset_download('abhishekbuddiga06/embryo-dataset')
```

**2. Run cells in order**

Each cell is self-contained and clearly labelled. Run them top to bottom:

| Cell | Purpose |
|------|---------|
| 0 | Kaggle data import |
| 1 | Imports and reproducibility seed |
| 2 | All hyperparameters — edit here only |
| 3 | Build flat DataFrame of all frames |
| 4 | Embryo-level train/val/test split |
| 5 | Sliding window sequence construction |
| 6 | Balanced class weights with clipping |
| 7 | Dataset class and DataLoaders |
| 8 | CNNLSTMClassifier model definition |
| 9 | FinalOrdinalLoss definition |
| 10 | Train/evaluate utility functions + EarlyStopping |
| 11 | Training loop with AMP + scheduler |
| 12 | Test evaluation and per-class report |
| 13 | Loss curves, confusion matrix, per-class F1 chart |
| 14 | Save checkpoint to `/kaggle/working/` |

**3. To reduce training time (if needed)**

Edit Cell 2 in this order of preference:

```python
BATCH_SIZE        = 8     # 1. reduce batch size
SEQ_LEN           = 4     # 2. shorter sequences
VIDEO_SAMPLE_FRAC = 0.75  # 3. fewer videos (loses tHB — update Cell 4 accordingly)
IMG_SIZE          = 64    # 4. smaller images (last resort)
```

### Loading the checkpoint for inference

```python
ckpt = torch.load("/kaggle/working/embryo_cnn_lstm_final_ordinal.pth")

# Restore config
cfg     = ckpt["config"]
PHASES  = cfg["PHASES"]

# Rebuild model
model = CNNLSTMClassifier(
    num_classes  = cfg["NUM_CLASSES"],
    hidden_size  = cfg["LSTM_HIDDEN"],
    num_layers   = cfg["LSTM_LAYERS"],
    dropout      = cfg["LSTM_DROPOUT"],
    freeze_up_to = cfg["FREEZE_UP_TO"],
)
model.load_state_dict(ckpt["model_state_dict"])
model.eval()
```

---

## 11. Configuration Reference

| Parameter | Default | Description |
|-----------|---------|-------------|
| `VIDEO_SAMPLE_FRAC` | `1.0` | Fraction of embryo videos to use |
| `SEQ_LEN` | `8` | Frames per input window |
| `SEQ_STRIDE` | `4` | Step between consecutive windows |
| `IMG_SIZE` | `112` | Resize target before crop |
| `CROP_SIZE` | `112` | Final crop size fed to CNN |
| `BATCH_SIZE` | `16` | Training batch size |
| `NUM_EPOCHS` | `12` | Maximum training epochs |
| `LR` | `3e-4` | Adam learning rate |
| `WEIGHT_DECAY` | `1e-4` | L2 regularisation |
| `NUM_WORKERS` | `4` | DataLoader worker processes |
| `PATIENCE` | `4` | Early stopping patience |
| `LSTM_HIDDEN` | `256` | LSTM hidden state size |
| `LSTM_LAYERS` | `2` | Number of LSTM layers |
| `LSTM_DROPOUT` | `0.3` | Dropout between LSTM layers |
| `FREEZE_UP_TO` | `0` | Freeze first N MobileNetV2 blocks |
| `LAMBDA_ORD` | `0.1` | Weight of ordinal loss term |
| `GAMMA` | `2.0` | Focal penalty exponent |

---

## Design Decisions Summary

| Decision | Choice | Reason |
|----------|--------|--------|
| Spatial encoder | MobileNetV2 | Lightweight, fast per-frame, fits 8×16 in T4 RAM |
| Temporal encoder | 2-layer LSTM | Short ordered sequences, no need for attention |
| Sequence labelling | Last-frame | Correct for unidirectional nowcasting LSTM |
| Loss function | FinalOrdinalLoss | Exploits biological phase ordering |
| λ value | 0.1 (not 0.5) | CDF term is 4–8× stronger than distance-based ordinal |
| Class weight clip | [0.3, 5.0] | tHB weight would be ~1500 unconstrained |
| Split strategy | Embryo-level | Frame-level split = severe data leakage |
| tHB handling | Force to train | Only 5 embryos contain tHB — random split loses them |
| Augmentation | 6 transforms | Embryo orientation arbitrary; illumination varies |
| Gradient clip | 1.0 | LSTM backprop through time is prone to exploding gradients |
