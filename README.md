<div align="center">

# VBT-xAI

### Framework of CBAM-EfficientNet and Vision Transformer Representations for Explainable Brain Tumor MRI Classification

*A multi-dimensional audit of evaluation integrity, classifier stability and transfer, and the trustworthiness of seven explanation methods*

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![timm](https://img.shields.io/badge/timm-EfficientNet%20%7C%20ViT-FFD21E)](https://github.com/huggingface/pytorch-image-models)
[![XAI](https://img.shields.io/badge/XAI-7%20methods%20audited-8A2BE2)](#10-xai-audit)
[![External](https://img.shields.io/badge/External%20validation-3%20datasets-0A7BBB)](#9-external-validation)
[![Colab](https://img.shields.io/badge/Run%20on-Google%20Colab-F9AB00?logo=googlecolab&logoColor=white)](https://colab.research.google.com/github/YOUR-USERNAME/VBT-xAI_BrainTumor-MRI_Br35H/blob/main/notebooks/VBT-xAI_Br35H_end_to_end.ipynb)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

[Overview](#1-overview) •
[Highlights](#2-highlights) •
[Layout](#3-repository-layout) •
[Installation](#4-installation) •
[Data](#5-data) •
[Architecture](#6-model-architecture) •
[Pipeline](#7-pipeline) •
[Results](#8-results) •
[External](#9-external-validation) •
[XAI audit](#10-xai-audit) •
[Cost](#11-computational-cost) •
[Citation](#14-citation)

</div>

---

## 1. Overview

Explainable AI (XAI) is widely used to explain deep-learning brain tumor MRI classifiers, but the explanations are seldom validated, and accuracy is often overstated because copies of the same scan appear in both the training and test sets. This repository contains the code for a **multi-dimensional audit framework** that tests:

1. **Evaluation integrity:** how much duplicate removal and scan-cluster-disjoint splitting change the measured performance.
2. **Stability and transfer:** retraining on five seeds and applying the model, unchanged, to three external public datasets.
3. **Trustworthiness of seven explanation methods:** faithfulness (insertion and deletion against random baselines), plausibility (pointing game against expert tumor outlines), shortcut-learning probes and cost.

The audited model, **VBT-xAI**, is a gated cross-attention fusion of a CBAM-enhanced EfficientNet-B0 and a ViT-Small/16, trained on Br35H.

**Key findings**

- With a random split, **93.6%** of the test images had a copy of the same scan in the training data. Accuracy was 99.29% on those images but **93.10%** on the unseen ones.
- Under full leakage control, the model reached **97.70%** accuracy (AUC 0.9979) on 435 test images, and **97.79 ± 0.49%** over five seeds.
- Without retraining, it detected **89.75%** of the tumors in Figshare and **89.34%** in the Br35H-disjoint part of the Kaggle test set (391 of its 400 no-tumor images matched a Br35H image). Performance on BraTS 2020 slices dropped to chance level.
- **Faithfulness and plausibility dissociated:** attention rollout localized 71.9% of Br35H tumors but failed the insertion test, whereas Integrated Gradients passed both faithfulness tests but localized tumors only at chance level. **GradientSHAP** was the only method that passed every test on all four datasets.
- Background-only images were classified above chance (AUC 0.72): the dataset contains non-anatomical shortcuts that accuracy does not reveal.

> All results come from public datasets. External multi-institutional validation and expert clinical evaluation are required before any clinical use.

## 2. Highlights

| Component | Details |
|---|---|
| CNN pathway | EfficientNet-B0 (ImageNet) → CBAM (r = 16, k = 7) → GAP → 512-d projection |
| ViT pathway | ViT-Small-Patch16-224 (ImageNet) → [CLS] → 512-d projection |
| Fusion | 8-head cross-attention (Q = CNN, K = V = ViT) + FFN, plus softmax gate: `z = g1·cf + g2·vf + z_attn` |
| Loss | 0.5 × label-smoothed CE (0.05) + 0.5 × focal loss + 0.3 × mean auxiliary-branch loss, all class-weighted |
| Leakage control | MD5 exact-duplicate removal, pHash (Hamming ≤ 5) near-duplicates, scan-cluster-disjoint split, measured leakage per protocol |
| Validation | Independent test set, 5-fold scan-cluster-grouped CV, 5 seeds, 8-variant ablation, TTA, 3 external datasets |
| XAI methods | Grad-CAM++, Score-CAM, ViT attention rollout, Integrated Gradients, GradientSHAP, occlusion, LIME |
| XAI audit | Insertion / deletion vs. uniform and in-brain random maps, pointing game vs. expert outlines, Wilcoxon / binomial tests with Holm, Kendall τ of method rankings across datasets |
| Cost | 30.03 M parameters, 5.01 GMACs, 20.3 ms per image (batch 1) on an NVIDIA L4; trained in 10.8 min |

## 3. Repository layout

<details>
<summary><b>Click to expand the file tree</b></summary>

```text
VBT-xAI_BrainTumor-MRI_Br35H/
├── notebooks/
│   └── VBT-xAI_Br35H_end_to_end.ipynb   # full pipeline: data → training → evaluation → XAI → audit → report
├── src/
│   ├── model.py                         # CBAM, CNN/ViT branches, cross-attention fusion, HybridModel
│   ├── losses.py                        # SmoothCE, FocalLoss, CombLoss, AdamW groups, warm-up+cosine, EMA
│   ├── metrics.py                       # Wilson CI, scan-cluster bootstrap AUC, all reported metrics
│   ├── br35h_data.py                    # expert tumor masks (VIA), scan clusters, leakage flags, brain mask
│   └── xai_faithfulness_eval.py         # insertion/deletion, pointing game, statistics, XAI tables
├── docs/
│   └── figures/                         # figures used in this README
├── results/                             # created at run time (git-ignored)
├── requirements.txt
├── LICENSE
└── README.md
```

</details>

The notebook is self-contained: it writes `br35h_data.py` and `xai_faithfulness_eval.py` to the runtime itself (Cell 4b). The files in `src/` are the same code, provided so the model, metrics and audit can be read, imported and reused outside the notebook.

## 4. Installation

**Option A: Google Colab (recommended)**

1. Click the **Open in Colab** badge above.
2. *Runtime → Change runtime type* → a GPU (the paper used an NVIDIA L4; a T4 also works).
3. Add your Kaggle credentials as Colab Secrets (`KAGGLE_USERNAME`, `KAGGLE_KEY`, with notebook access switched on). The notebook explains how.
4. Run Cell 1 (mounts Google Drive) and Cell 2 (installs libraries), then *Runtime → Restart session* and continue from Cell 1.

**Option B: local machine**

```bash
git clone https://github.com/YOUR-USERNAME/VBT-xAI_BrainTumor-MRI_Br35H.git
cd VBT-xAI_BrainTumor-MRI_Br35H
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Locally, skip the Colab-only cells (`google.colab` imports, Drive mount) and set `Config.DATASET_PATH`, `Config.CHECKPOINT` and `Config.RESULTS` in Cell 5 to local folders.

## 5. Data

| Dataset | Role | Images used (tumor / no tumor) | Tumor masks |
|---|---|---|---|
| [Br35H](https://www.kaggle.com/datasets/ahmedhamada0/brain-tumor-detection) | Training, validation, internal test | 2,936 after deduplication; test 233 / 202 | Expert outlines ([Br35H-Mask-RCNN](https://github.com/AhmedHamada0/Brain-Tumor-Detection-Dataset)) |
| [Figshare](https://figshare.com/articles/dataset/brain_tumor_dataset/1512427) (E1) | External test | 3,064 / 0 (233 patients) | Manual outlines |
| [Kaggle Brain Tumor MRI](https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset) (E2) | External test | 1,200 / 400; Br35H-disjoint 1,116 / 9 | None |
| [BraTS 2020](https://www.kaggle.com/datasets/awsaf49/brats20-dataset-training-validation) (E3) | Domain-shift test | 360 / 360 per modality (FLAIR, T1-CE; 120 cases) | Expert segmentations |

Cell 3 downloads Br35H with the Kaggle API; Cell 15c fetches the Br35H expert outlines; Cell 20 downloads and prepares the three external datasets.

**Leakage control.** Br35H contains many copies of the same scan, most of them re-encoded, rescaled or mirrored rather than byte-identical. Before splitting, the pipeline:

1. removes exact MD5 duplicates (1 byte-identical copy; 2,999 images left);
2. finds near-duplicates with perceptual hashing (pHash, Hamming distance ≤ 5): 666 groups, and the redundant copies in the ten largest groups (63 images) are removed, leaving 2,936 images;
3. groups all remaining images, including rescaled and mirrored copies, into **630 scan clusters** (MD5, pHash, mirrored pHash, pixel correlation);
4. splits **by cluster** (seed 42) and asserts that no cluster appears in more than one split.

| Split | Images | Share |
|---|---|---|
| Training | 2,001 | 68.2% |
| Validation | 500 | 17.0% |
| Test | 435 (233 tumor, 202 no tumor; 95 scan clusters) | 14.8% |

A post-hoc check found that 2 of the 435 test images (one scan) still had a copy in the training or validation data, so the main XAI results were repeated on the remaining 433 images. The test set is isolated before model development and used only for the final evaluation. Br35H has no patient identifiers, so scan clusters are the closest available proxy for patients.

**Augmentation (training set only):** horizontal flip (p = 0.5); shift 8%, scale 12%, rotation ±15° (p = 0.6); one of CLAHE, brightness/contrast ±25% or gamma 80–120 (p = 0.6); Gaussian noise (p = 0.25); coarse dropout of up to six 19 × 19 patches (p = 0.25). Vertical flips and hue/saturation changes are not used because they are implausible for axial grayscale MRI. Validation, test and external images are only resized to 224 × 224 and normalised.

For the Kaggle set, overlap with Br35H is measured with pHash (including mirrored copies), and the Br35H-disjoint subset is reported as the primary result.

> [!WARNING]
> The code is MIT-licensed; none of the datasets are redistributed here. Download them from their sources and follow their licences and terms of use.

## 6. Model architecture

<p align="center">
  <img src="docs/figures/fig1_architecture.jpg" width="900" alt="VBT-xAI architecture">
</p>

<p align="center"><b>Figure 1.</b> VBT-xAI: local anatomical pathway (EfficientNet-B0 + CBAM), global context pathway (ViT-Small/16), attention-based fusion (8 heads), learnable gating, auxiliary classifiers and the combined loss.</p>

| Setting | Value |
|---|---|
| Input | 224 × 224 RGB, ImageNet normalisation |
| CNN backbone | `efficientnet_b0` (timm, pretrained) + CBAM on the 7 × 7 × 1280 map |
| ViT backbone | `vit_small_patch16_224` (timm, pretrained), 197 tokens, d = 384, 12 layers |
| Fusion dimension | 512 |
| Cross-attention | 8 heads, dropout 0.1, FFN expansion 4, GELU |
| Gate | Linear(1024 → 2) + softmax |
| Head | LayerNorm → Linear(512 → 256) → GELU → Dropout(0.4) → Linear(256 → 2) |
| Optimizer | AdamW, LR 1e-5 (fusion / gate / head), 1e-6 (backbones), weight decay 1e-5 |
| Schedule | 3-epoch linear warm-up, then cosine decay |
| Training | batch 16, max 50 epochs, gradient clipping 1.0, mixed precision, EMA 0.999 |
| Early stopping | patience 8 on validation AUC; the best-validation-AUC checkpoint is tested once |
| Augmentation (train only) | flip, shift-scale-rotate, CLAHE / brightness-contrast / gamma, Gaussian noise, coarse dropout (see Section 5) |

> [!NOTE]
> Each branch contributes a single 512-d token, so the attention softmax in the cross-attention block is taken over one key and equals 1. The module therefore acts as a learned transformation of the ViT vector combined with the CNN vector through residual connections, not as a spatial attention map.

Load a trained checkpoint outside the notebook:

```python
import sys, torch
sys.path.insert(0, "src")
from model import HybridModel, ModelWrapper

model = HybridModel(pretrained=False)
ckpt = torch.load("best_model.pth", map_location="cpu", weights_only=False)
model.load_state_dict(ckpt["state"])
model.eval()
logits = ModelWrapper(model)(torch.randn(1, 3, 224, 224))
```

## 7. Pipeline

Run the notebook top to bottom after a fresh runtime restart. Only results produced this way should be reported.

| Step | Notebook cell | What it does |
|---|---|---|
| 0 | Cells 1–2 | Mount Drive, check GPU, install libraries |
| 1 | Cell 3 | Download Br35H from Kaggle |
| 2 | Cells 4, 4b | Imports; write the data-audit and XAI-evaluation modules |
| 3 | Cell 5 | Configuration (`Config`) |
| 4 | Cell 6 | Explore, de-duplicate, build scan clusters, split, augment, DataLoaders |
| 5 | Cells 7–9 | Build the model, loss, optimizer, scheduler, EMA; train with early stopping |
| 6 | Cell 10 | Test-set evaluation, training curves, confusion matrix, ROC |
| 7 | Cells 11–13 | Qualitative XAI: Grad-CAM++ / Score-CAM, LIME, SHAP, occlusion |
| 8 | Cell 14 | 5-fold scan-cluster-grouped cross-validation *(heavy)* |
| 9 | Cell 15 | 8-variant ablation study, t-SNE / UMAP *(heavy)* |
| 10 | Cell 15b | Shortcut-learning probe (brain-only, background-only, skull-masked inputs) |
| 11 | Cell 15c | Quantitative XAI audit on Br35H (faithfulness and plausibility) |
| 12 | Cell 16 | Test-time augmentation, bootstrap CIs, report, ONNX export |
| 13 | Complexity cells | Parameters, GMACs, latency, memory, XAI cost per image |
| 14 | Cell 17 | Shared helpers: one training protocol, metrics, prediction |
| 15 | Cell 18 | Leakage-control analysis: protocols A / B / C with measured leakage |
| 16 | Cell 19 | Five-seed evaluation (optional matched-protocol ablation with McNemar tests on real predictions) |
| 17 | Cell 20 | External validation on Figshare, Kaggle and BraTS 2020 (no retraining) |
| 18 | Cell 21 | XAI audit on the external datasets; Kendall τ of method rankings |
| 19 | Cell 22 | Export the new tables as CSV and LaTeX |

<details>
<summary><b>Key configuration flags (Cell 5)</b></summary>

| Flag | Default | Meaning |
|---|---|---|
| `LOW_MEMORY_MODE` | `True` | EfficientNet-B0 + ViT-Small (paper setting) |
| `RUN_HEAVY_CELLS` | `True` | Run K-fold CV and the ablation study (several hours). Set `False` for a quick end-to-end check |
| `SCAN_GROUP_SPLIT` | `True` | Split by scan cluster. `False` lets copies of the same scan leak into the test set |
| `XAI_MAX_IMAGES` | `None` | Whole test set for Cell 15c; an integer runs a seeded subset |
| `SEED` | `42` | Global seed |

Cell 19 has its own flags: `SEEDS = [42, 7, 123, 2024, 3407]` and `RUN_MATCHED_ABLATION`. Cell 21 uses `N_XAI_EXT = 100` tumor slices per external dataset.

</details>

> [!NOTE]
> The near-duplicate pruning step removes redundant copies from the ten largest near-duplicate groups, whose order is not fixed, so separate sessions removed 63 or 81 images and produced slightly different splits (435 vs. 425 test images). The conclusions do not depend on this, but exact reproduction of every number requires making that step deterministic.

## 8. Results

### Leakage control (same model and training protocol, seed 42)

| Metric | (A) No control | (B) MD5 only | (C) Full control |
|---|---|---|---|
| Test images | 450 | 450 | 425 |
| Leaked test images | 93.6% | 92.4% | 0.0% |
| Accuracy | 98.89% | 99.33% | 97.41% |
| AUC | 0.9981 | 0.9976 | 0.9951 |
| Accuracy on leaked test images (n) | 99.29% (421) | 99.76% (416) | – |
| Accuracy on non-leaked test images (n) | 93.10% (29) | 94.12% (34) | 97.41% (425) |

(A) all files, random image-level split; (B) MD5 duplicates removed, random image-level split; (C) MD5 + pHash removal, scan-cluster-disjoint split. Performance on random splits of Br35H largely measures recognition of scans already seen in training.

### Independent test set (n = 435 images, 95 scan clusters)

| Metric | Value |
|---|---|
| Accuracy (95% Wilson CI) | **97.70%** (95.82–98.75) |
| AUC-ROC (95% bootstrap CI) | **0.9979** (0.9956–0.9996) |
| Weighted F1-score | 0.9770 |
| Weighted precision / recall | 0.9770 / 0.9770 |
| Balanced accuracy | 0.9766 |
| Matthews correlation coefficient | 0.9538 |
| Cohen's κ | 0.9538 |
| Errors | 10 (6 false positives, 4 missed tumors) |

**5-fold cross-validation** (training + validation data only, n = 2,501, scan-cluster-grouped): accuracy 0.9759 ± 0.0145, AUC 0.9979 ± 0.0014, F1 0.9760 ± 0.0145, MCC 0.9509 ± 0.0297.

**Test-time augmentation** (5 deterministic views): accuracy 97.70% → 98.62%, AUC 0.9979 → 0.9986. Single-pass inference is reported as the primary result.

### Five random seeds (protocol-C split, n = 425; 264 tumor, 161 no tumor)

| Seed | Accuracy (%) | Sensitivity | Specificity | AUC | F1-score | MCC | Cohen's κ | Errors |
|---|---|---|---|---|---|---|---|---|
| 7 | 97.88 | 0.9811 | 0.9752 | 0.9957 | 0.9788 | 0.9551 | 0.9551 | 9 |
| 42 | 97.41 | 0.9773 | 0.9689 | 0.9946 | 0.9741 | 0.9451 | 0.9451 | 11 |
| 123 | 98.35 | 0.9848 | 0.9814 | 0.9974 | 0.9835 | 0.9651 | 0.9650 | 7 |
| 2024 | 98.12 | 0.9735 | 0.9938 | 0.9948 | 0.9812 | 0.9607 | 0.9603 | 8 |
| 3407 | 97.18 | 0.9773 | 0.9627 | 0.9973 | 0.9718 | 0.9400 | 0.9400 | 12 |
| **Mean ± SD** | **97.79 ± 0.49** | **0.9788 ± 0.0043** | **0.9764 ± 0.0119** | **0.9960 ± 0.0014** | **0.9779 ± 0.0049** | **0.9532 ± 0.0105** | **0.9531 ± 0.0104** | **9.4 ± 2.1** |

Seeds 7, 123 and 3407 selected their final or penultimate epoch, so their training may not have converged within the 50-epoch budget.

<details>
<summary><b>Ablation study</b> (n = 435, single seed per variant)</summary>

| Variant | Val. AUC | Test AUC (95% CI) | Test accuracy, % (95% CI) | F1 |
|---|---|---|---|---|
| (1) CNN baseline (EfficientNet-B0) | 0.9981 | 0.9967 (0.9914–1.0000) | 96.78 (94.67–98.07) | 0.9678 |
| (2) CNN + CBAM | 0.9985 | 0.9967 (0.9916–1.0000) | 97.24 (95.24–98.42) | 0.9724 |
| (3) ViT baseline (ViT-S/16) | 0.9999 | 0.9996 (0.9979–1.0000) | 97.47 (95.53–98.58) | 0.9747 |
| (4) CNN + ViT (concatenation) | 0.9998 | 0.9996 (0.9979–1.0000) | 98.39 (96.72–99.22) | 0.9839 |
| (5) CNN + ViT + cross-attention | 1.0000 | 0.9995 (0.9974–1.0000) | 96.55 (94.39–97.90) | 0.9654 |
| (6) CNN + ViT + gating | 0.9999 | 0.9986 (0.9953–1.0000) | 96.78 (94.67–98.07) | 0.9677 |
| (7) CNN + ViT + cross-attention + gating | 1.0000 | 0.9994 (0.9971–1.0000) | 97.47 (95.53–98.58) | 0.9747 |
| (8) VBT-xAI (complete) | 0.9999 | 0.9979 (0.9956–0.9996) | 97.70 (95.82–98.75) | 0.9770 |

Variants (1)–(7): single learning rate 1e-5, patience 10, no EMA; (8): differential learning rates, EMA, patience 8. The transformer pathway raises the AUC, but the differences in accuracy (at most 8 of 435 images) are of the order of the seed-to-seed range, so the ablation does not establish an independent benefit of CBAM, cross-attention or gating.

</details>

### Shortcut-learning probe (200 test images)

| Input | Accuracy | AUC |
|---|---|---|
| Original MRI | 0.9850 | 0.9986 |
| Brain region only | 0.9550 | 0.9955 |
| Skull-masked | 0.9450 | 0.9889 |
| Background only | 0.6650 | 0.7176 |

Predictions rely mainly on the brain region, but background-only images are classified above chance: Br35H contains non-anatomical cues a model can exploit.

<p align="center">
  <img src="docs/figures/fig2_training_evaluation.jpg" width="900" alt="Training curves, confusion matrix and ROC">
</p>
<p align="center"><b>Figure 2.</b> Loss and accuracy curves, confusion matrix, ROC curve and learning-rate schedule.</p>

## 9. External validation

The Br35H checkpoint is applied unchanged (no retraining, recalibration or threshold tuning; threshold 0.5).

| Metric | Br35H test (reference) | E1 Figshare (233 patients) | E2 Kaggle, all | E2 Kaggle, Br35H-disjoint | E3 BraTS FLAIR | E3 BraTS T1-CE |
|---|---|---|---|---|---|---|
| Images (tumor / no tumor) | 233 / 202 | 3,064 / 0 | 1,200 / 400 | 1,116 / 9 | 360 / 360 | 360 / 360 |
| Accuracy | 97.70% | 89.75% | 91.75% | 88.80% | 62.50% | 46.67% |
| AUC | 0.9979 | – | 0.9873 | 0.7398ᵃ | 0.7148 | 0.4504 |
| Sensitivity | 0.9828 | 0.8975 | 0.9000 | 0.8934 | 0.7556 | 0.3500 |
| Specificity | 0.9703 | – | 0.9700 | 0.2222ᵃ | 0.4944 | 0.5833 |
| MCC | 0.9538 | – | 0.8093 | 0.0332ᵃ | 0.2590 | −0.0686 |

Figshare has tumor images only, so AUC, specificity and MCC are undefined. ᵃ Based on 9 no-tumor images; not interpretable. The full Kaggle set is inflated by overlap with Br35H (391 of 400 no-tumor images). The model transfers reasonably to other 2-D clinical slices, but not to skull-stripped, co-registered research volumes (BraTS).

## 10. XAI audit

<p align="center">
  <img src="docs/figures/fig3_xai_examples.jpg" width="850" alt="XAI examples">
</p>
<p align="center"><b>Figure 3.</b> True positives, a false negative, true negatives and a false positive (rows) explained by seven methods (columns). Green contours mark expert tumor outlines.</p>

**Audit criteria**

| Dimension | Test | Pass criterion |
|---|---|---|
| Faithfulness | Insertion and deletion AUC (50 steps, blur baseline) vs. an in-brain random map | Holm-adjusted one-sided Wilcoxon p < 0.05 on scan-cluster means, separately for insertion and deletion |
| Plausibility | Pointing game (15-px tolerance) and energy-in-mask vs. expert tumor outlines | Hit rate above the in-brain chance level (one-sided binomial test, Holm, p < 0.05) |
| Shortcut sensitivity | Prediction on background-only, brain-only and skull-masked inputs | Background-only AUC close to 0.5 |
| Transfer | The same tests on external datasets with expert masks (Figshare, BraTS) | Verdict unchanged; method ranking stable (Kendall τ) |
| Cost | Model passes and seconds per image | Reported; used for deployment advice |

**Br35H: faithfulness and localisation** (all 435 test images, 95 scan clusters; pointing game on the 128 tumor images with an expert outline, 15-px tolerance)

| Method | Ins ↑ (T) | Del ↓ (T) | Ins ↑ (NT) | Del ↓ (NT) | Gap − random | p ins / p del | Pointing hit (n = 128) |
|---|---|---|---|---|---|---|---|
| Grad-CAM++ | 0.951 | 0.928 | 0.773 | 0.528 | +0.015 | 1.000 / 0.001 | 45.3% |
| Score-CAM | 0.950 | 0.928 | 0.780 | 0.533 | +0.016 | 1.000 / 0.002 | 51.6% |
| Attention rollout (ViT) | 0.952 | 0.877 | 0.732 | 0.647 | −0.031 | 1.000 / 0.026 | 71.9% |
| Integrated Gradients | 0.965 | 0.604 | 0.966 | 0.285 | +0.399 | <0.001 / <0.001 | 27.3% |
| GradientSHAP | 0.965 | 0.806 | 0.952 | 0.471 | +0.198 | <0.001 / <0.001 | **81.2%** |
| Occlusion | 0.962 | 0.891 | 0.794 | 0.541 | +0.045 | 1.000 / <0.001 | 37.5% |
| LIME | 0.967 | 0.753 | 0.903 | 0.255 | +0.305 | 0.022 / <0.001 | 43.8% |
| Random (uniform) | 0.945 | 0.946 | 0.830 | 0.829 | −0.111 | ref. | 9.9% |
| Random (in-brain) | 0.945 | 0.926 | 0.889 | 0.673 | +0.000 | ref. | 21.4% |

Insertion / deletion AUC with a blur baseline on tumor (T) and no-tumor (NT) images. Gap − random: (insertion − deletion) minus the same gap for the in-brain random map, over all test images. p: one-sided Wilcoxon test against the in-brain random map on scan-cluster means, Holm-adjusted. Chance level of the pointing game: 22.2%.

**Audit verdicts on Br35H**

| Method | Insertion | Deletion | Pointing hit, % (p) | Faithful | Plausible | Verdict (cost, s/image) |
|---|---|---|---|---|---|---|
| Grad-CAM++ | fail | pass | 45.3 (<0.001) | no | yes | Partly faithful, localizes (0.07) |
| Score-CAM | fail | pass | 51.6 (<0.001) | no | yes | Partly faithful, localizes; costliest (3.14) |
| Attention rollout | fail | pass | 71.9 (<0.001) | no | yes | Plausible but not faithful (0.02) |
| Integrated Gradients | pass | pass | 27.3 (0.10) | yes | no | Faithful but not plausible (0.18) |
| **GradientSHAP** | pass | pass | 81.2 (<0.001) | yes | yes | **Passes all; recommended (0.18)** |
| Occlusion | fail | pass | 37.5 (<0.001) | no | yes | Partly faithful, localizes (0.39) |
| LIME | pass | pass | 43.8 (<0.001) | yes | yes | Passes all (1.39) |

<details>
<summary><b>XAI audit on external data</b> (100 tumor slices per dataset, expert masks)</summary>

| Method | Figshare Ins. / Del. | Hit (%) | BraTS FLAIR Ins. / Del. | Hit (%) | BraTS T1-CE Ins. / Del. | Hit (%) |
|---|---|---|---|---|---|---|
| Grad-CAM++ | 0.894 / 0.812 | 19* | 0.890 / 0.752 | 33 | 0.767 / 0.457 | 28 |
| Score-CAM | 0.899 / 0.807 | 23* | 0.900 / 0.747 | 48* | 0.768 / 0.457 | 26 |
| Attention rollout | 0.906 / 0.752 | 16* | 0.910 / 0.742 | 90* | 0.776 / 0.451 | 54* |
| Integrated Gradients | 0.970 / 0.271 | 33* | 0.965 / 0.326 | 34 | 0.959 / 0.103 | 42* |
| GradientSHAP | 0.957 / 0.471 | 40* | 0.961 / 0.528 | 68* | 0.925 / 0.175 | 42* |
| Occlusion | 0.934 / 0.697 | 19* | 0.930 / 0.633 | 60* | 0.866 / 0.302 | 25 |
| LIME | 0.952 / 0.574 | 15* | 0.933 / 0.452 | 59* | 0.875 / 0.235 | 18 |
| Random (in-brain) | 0.874 / 0.728 | 5 | 0.902 / 0.774 | 29 | 0.749 / 0.489 | 25 |

Chance levels: Figshare 8.9%, BraTS FLAIR 26.9%, BraTS T1-CE 26.8%. \* Hit rate above chance (one-sided binomial test, Holm, p < 0.05). The p-values for insertion and deletion are in the paper.

</details>

The attribution maps show association, not causation, and have not been reviewed by radiologists.

## 11. Computational cost

Measured on an NVIDIA L4 (24 GB), FP32, 224 × 224 input.

| Module | Params (M) | GMACs | Share of MACs |
|---|---|---|---|
| EfficientNet-B0 backbone | 4.008 | 0.398 | 7.9% |
| CBAM (C = 1280, r = 16, k = 7) | 0.205 | 0.0005 | 0.0% |
| CNN projection (1280 → 512) | 0.658 | 0.0007 | 0.0% |
| ViT-Small/16 backbone | 21.666 | 4.608 | 92.0% |
| ViT projection (384 → 512) | 0.198 | 0.0002 | 0.0% |
| Fusion, gating and head | 3.288 | 0.0033 | 0.1% |
| Auxiliary heads (training only) | 0.002 | – | 0.0% |
| **Complete VBT-xAI** | **30.025** | **5.011** | 100% |

| Measurement | Value |
|---|---|
| GFLOPs per image | 10.02 |
| Model size (FP32 weights) | 120.5 MB |
| Inference latency, batch 1 | 20.3 ms (49 images/s); peak GPU memory 1.74 GB |
| Inference throughput, batch 16 / 32 | 458 / 449 images/s |
| Training step, batch 16 | 122.7 ms; peak GPU memory 4.42 GB |
| Training time | 16.2 s per epoch; 10.8 min in total (early stop at epoch 40) |

<details>
<summary><b>Cost of each XAI method per image</b></summary>

| Method | Network passes per image | Time (s/image) |
|---|---|---|
| Attention rollout | 1 forward | 0.023 ± 0.001 |
| Grad-CAM++ | 1 forward + 1 backward | 0.066 ± 0.001 |
| Integrated Gradients | 32 forward + backward | 0.175 ± 0.003 |
| GradientSHAP | 32 forward + backward | 0.181 ± 0.003 |
| Occlusion | 170 forward | 0.390 ± 0.003 |
| LIME | 500 forward + linear fit | 1.390 ± 0.011 |
| Score-CAM | 1,281 forward | 3.138 ± 0.016 |
| All seven methods | ≈2,000 passes | 5.36 |

Mean ± s.d. over 10 test images, after one warm-up image.

</details>

GradientSHAP, the only method that passed every test, costs 0.18 s per image and can accompany every prediction.

## 12. Outputs

Paths are set in Cell 5 (`Config.CHECKPOINT`, `Config.RESULTS`; Google Drive by default).

```text
brain_tumor_results/
├── checkpoints/
│   └── best_model.pth                  # {'epoch', 'state', 'auc'}
└── results/
    ├── *.png                           # training curves, XAI panels, t-SNE, UMAP
    ├── xai_final_blur/                 # Br35H XAI audit: per-image scores, summary, table, provenance.json
    ├── complexity/                     # params_flops.csv, inference_latency.csv, xai_cost.csv, summary.json
    └── revision/
        ├── leakage_control.csv         # Cell 18
        ├── multiseed.csv               # Cell 19
        ├── external_validation.csv     # Cell 20
        ├── xai_ext_summary_*.csv       # Cell 21
        ├── pred_*.npy                  # real test predictions of every run
        └── table_*.csv / table_*.tex   # Cell 22: tables for the manuscript
```

## 13. Notes and limitations

- Br35H has no patient identifiers, so scan clusters are the closest available proxy for subjects.
- Confidence intervals and pointing-game tests treat test images as independent; with 95 scan clusters they are somewhat optimistic.
- Ablation variants used different optimization settings from the complete model and a single seed each.
- Validation AUC saturated near 1.0 early in training, so checkpoint selection by validation AUC was weakly determined; several ablation variants selected checkpoints from epochs 6–11.
- Audit verdicts of borderline methods may change between training runs; the audit should be repeated across seeds.
- The near-duplicate pruning is not deterministic across sessions (see the note in Section 7).
- External validation is limited: Figshare has no tumor-free images, the Kaggle set overlaps with Br35H, and BraTS differs in preprocessing.
- Explanations are not causal and have not been evaluated by radiologists.

## 14. Citation

If you use this code, please cite:

```bibtex
@article{afzal2026vbtxai,
  title   = {Framework of {CBAM}-{EfficientNet} and Vision Transformer Representations
             for Explainable Brain Tumor {MRI} Classification},
  author  = {Afzal, Zeshan and Nauman, Muhammad and Aslam, Saba and
             Sid'El Moctar, Sidi Mohamed and Rasool, Abdur and Bunterngchit, Chayut},
  journal = {Under review},
  year    = {2026}
}

@misc{hamada2020br35h,
  title  = {Br35H :: Brain Tumor Detection 2020},
  author = {Hamada, Ahmed},
  year   = {2020},
  howpublished = {\url{https://www.kaggle.com/datasets/ahmedhamada0/brain-tumor-detection}}
}
```

Please also cite the Figshare (Cheng et al.), Kaggle Brain Tumor MRI (Nickparvar) and BraTS 2020 datasets if you use the external validation.

## 15. Acknowledgements

[Br35H](https://www.kaggle.com/datasets/ahmedhamada0/brain-tumor-detection) and its expert annotations, [Figshare brain tumor dataset](https://figshare.com/articles/dataset/brain_tumor_dataset/1512427), [Brain Tumor MRI Dataset](https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset), BraTS 2020, [timm](https://github.com/huggingface/pytorch-image-models), [pytorch-grad-cam](https://github.com/jacobgil/pytorch-grad-cam), [Captum](https://captum.ai/), [SHAP](https://github.com/shap/shap), [LIME](https://github.com/marcotcr/lime), [fvcore](https://github.com/facebookresearch/fvcore) and [PyTorch](https://pytorch.org/).

**Contact:** Zeshan Afzal (shanansari@gmail.com)

## 16. License

Released under the [MIT License](LICENSE).
