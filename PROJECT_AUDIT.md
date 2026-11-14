# 🏥 MedVision Project Technical Audit Report

**Project Name:** MedVision Foundation Model  
**Architecture:** MedViT (CNN-Transformer Hybrid)  
**Audit Date:** August 2026  
**Auditor:** Expert Medical AI & Vision Transformer Specialist  
**Status:** Comprehensive Baseline Technical Audit (No Code Modified)

---

## 1. Executive Summary

MedVision is a modular, production-oriented medical image understanding system centered on **MedViT**—a hierarchical CNN-Transformer hybrid architecture designed to operate across multiple clinical modalities (Chest Radiography, Retinal OCT, Dermatology Dermoscopy, Histopathology, and Brain MRI).

The repository includes:
- **Core Models:** MedViT (Small: 12.6M, Base: 39.4M, Large: 97.0M parameters) with ConvStem, ConvBlocks, Gated HybridBlocks, TransformerBlocks with Relative Position Bias, and task-specific heads.
- **Multi-Dataset Pipeline:** Unified data loaders for 8 datasets (NIH ChestX-ray14, CheXpert, VinDr-CXR, RSNA Pneumonia, Retinal OCT, ISIC Skin Lesion, PathMNIST, Brain MRI).
- **Self-Supervised Pretraining:** Masked Autoencoder (MAE with 75% masking) and BYOL contrastive learning.
- **Evaluation Suite:** Clinically relevant metrics (AUROC, Balanced Accuracy, F1 Macro/Weighted, Cohen's Kappa, Sensitivity, Specificity, mAP, and Grad-CAM interpretability).
- **Serving & MLOps:** FastAPI inference server, interactive dashboard, ONNX/TorchScript export, and Hydra configuration management.

### Key Audit Findings:
1. **Model Architecture:** The MedViT implementation is cleanly structured, numerically stable, and mathematically sound. Features are properly fused via learnable gating in Stage 2.
2. **Loss & Multi-Label Design:** The multi-label chest radiography tasks correctly use independent binary logit outputs with Sigmoid activations / Asymmetric BCE loss rather than Softmax.
3. **Data Leakage Risks:** Patient-level and lesion-level split leakage risks exist in `ISICSkinDataset` and `ChestXray14Dataset` (train/val split) due to index-based random permutation rather than patient/lesion ID grouping.
4. **Thresholding in Multi-Label Evaluation:** Hardcoded `0.5` decision thresholds on rare thoracic pathologies (e.g., Hernia, Pneumonia) suppress sensitivity.
5. **Resolution Bottleneck:** Standard 224×224 input resolution limits fine-grained lesion detection in high-resolution modalities (chest X-rays and dermoscopy).

---

## 2. Current Architecture Audit

### 2.1 Model Specification & Implementation
* **Architecture Origin:** Custom PyTorch implementation inspired by Nejati et al. (*"MedViT: A Robust Vision Transformer for Generalized Medical Image Classification"*).
* **Hybrid Paradigm:**
  * **Stage 1 (Pure CNN):** Depthwise Separable Convolutions (7×7 DWConv, BatchNorm, 1×1 Pointwise Conv, GELU, Squeeze-and-Excitation channel attention with reduction=4, DropPath). Captures local edges, textures, and tissue boundaries.
  * **Stage 2 (Gated Hybrid):** Parallel 5×5 Conv Branch and Multi-Head Self-Attention Branch fused via a learnable parameter $\sigma(\text{gate})$. Fuses local morphology with regional context.
  * **Stage 3 & 4 (Pure Transformer):** Pre-LayerNorm Multi-Head Self-Attention with 2D learnable Relative Position Bias ($2\text{size}-1 \times 2\text{size}-1$ bias table) + 2-layer MLP (GELU, 4× expansion) + DropPath. Captures global organ relationships and bilateral symmetry.
* **Downsampling:** `PatchMerging` (2× spatial reduction, 2× channel projection via 2×2 Conv2d + BatchNorm).
* **Stem:** `ConvStem` with progressive 4× downsampling via two 3×3 stride-2 Conv2d layers with BatchNorm and GELU (preserves fine structural boundaries compared to aggressive 16×16 non-overlapping patchification).

### 2.2 MedViT Variants & Parameters

| Variant | Embed Dim ($D$) | Stage Depths | Attention Heads | Stage Feature Dims | DropPath Rate | Exact Parameters |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **MedViT-Small** | 64 | (2, 3, 6, 2) | (2, 4, 8, 16) | [64, 128, 256, 512] | 0.10 | **12,568,909** (~12.6M) |
| **MedViT-Base** | 96 | (3, 4, 8, 3) | (3, 6, 12, 24) | [96, 192, 384, 768] | 0.20 | **39,419,298** (~39.4M) |
| **MedViT-Large** | 128 | (3, 6, 12, 4) | (4, 8, 16, 32) | [128, 256, 512, 1024] | 0.30 | **96,982,340** (~97.0M) |

### 2.3 Forward Pass Pipeline
$$\text{Input } (B, 3, 224, 224) \xrightarrow{\text{ConvStem}} (B, D, 56, 56) \xrightarrow{\text{Stage 1}} (B, D, 56, 56) \xrightarrow{\text{PatchMerge 1}} (B, 2D, 28, 28)$$
$$\xrightarrow{\text{Stage 2 (Gated Hybrid)}} (B, 2D, 28, 28) \xrightarrow{\text{PatchMerge 2}} (B, 4D, 14, 14) \xrightarrow{\text{Stage 3 (MHSA)}} (B, 4D, 14, 14)$$
$$\xrightarrow{\text{PatchMerge 3}} (B, 8D, 7, 7) \xrightarrow{\text{Stage 4 (MHSA)}} (B, 8D, 7, 7) \xrightarrow{\text{LayerNorm + AdaptiveAvgPool1d}} (B, 8D)$$
$$\xrightarrow{\text{Classification Head: Dropout} + \text{Linear}} (B, \text{num\_classes})$$

---

## 3. Dataset Audit

| Dataset | Modality / Domain | Total Images | Classes | Task Type | Split Method in Code | Leakage Risk Assessment |
| :--- | :--- | :---: | :---: | :---: | :--- | :--- |
| **PathMNIST** | Histopathology (Colorectal) | 107,180 | 9 | Multi-class | Official MedMNIST NPZ splits (Train: 89,996 / Val: 10,004 / Test: 7,180) | **Zero Leakage:** Strictly pre-partitioned benchmark splits. |
| **ISIC Skin Lesion** | Dermatology (Dermoscopy) | ~70,000 | 8 | Multi-class | Random permutation index split (80/10/10) | **High Risk:** Lesions/patients with multiple images cross splits. |
| **Retinal OCT** | Ophthalmology (OCT) | 84,495 | 4 | Multi-class | Directory-based (`train/`, `val/`, `test/`) | **Low Risk:** Kermany 2018 benchmark standard directory split. |
| **Brain MRI** | Neuroimaging (MRI) | 7,023 | 4 | Multi-class | Directory-based (`train/`, `val/`, `test/`) | **Low Risk:** Standard scan folder partitioning. |
| **NIH ChestX-ray14**| Chest Radiography | 112,120 | 14 | Multi-label | `test_list.txt` for test; random permutation on `train_val_list.txt` for val | **Moderate Risk:** Test split is safe; train/val split leaks patient images. |
| **CheXpert** | Chest Radiography | 224,316 | 14 | Multi-label | `valid.csv` for test; random permutation on `train.csv` for val | **Moderate Risk:** Random row split on `train.csv` leaks patient studies. |
| **RSNA Pneumonia** | Chest Radiography | 30,000 | 2 | Binary | Patient ID-based permutation split (`patientId` dictionary grouping) | **Zero Leakage:** Explicitly grouped by unique patient identifier. |
| **VinDr-CXR** | Chest Radiography | 18,000 | 22 | Multi-label | Official `train/` and `test/` annotation folders | **Zero Leakage:** Uses official hospital cohort splits. |

---

## 4. Preprocessing Audit

### 4.1 Implemented Preprocessing Flow
1. **Loading:** Grayscale / RGB PNG / JPEG via PIL `Image.open().convert("RGB")`; DICOM via `pydicom` with rescale slope/intercept application and standard windowing (`apply_window`).
2. **Spatial Resizing:** Uniform `Image.BILINEAR` resize to `(target_size, target_size)` (default $224 \times 224$).
3. **Channel Formatting:** Grayscale scans are repeated across 3 channels via `ensure_3_channels`.
4. **Intensity Normalization:** Scaled to $[0, 1]$ float tensor, then normalized with standard ImageNet statistics:
   $$\mu = [0.485, 0.456, 0.406], \quad \sigma = [0.229, 0.224, 0.225]$$

### 4.2 Domain-Specific Appropriateness Analysis
* **PathMNIST (28×28 native):** Upsampling from $28 \times 28$ to $224 \times 224$ via bilinear interpolation introduces minor blur but enables pretrained ViT patch tokenization.
* **Chest X-Ray & Brain MRI:** Standard ImageNet channel normalization is adequate for transfer learning, but modality-specific dynamic windowing (e.g., Lung Window: $C=-600, W=1500$, Brain Window: $C=40, W=80$) is implemented in `medical.py` but bypassed when images are loaded from pre-converted PNGs.
* **ISIC Dermoscopy:** Color fidelity is maintained.

---

## 5. Augmentation Audit

### 5.1 Augmentation Pipeline (`MedicalTrainTransform`)

| Augmentation Technique | Parameters / Probability | Clinical Rationale | Potential Risk / Appropriateness |
| :--- | :--- | :--- | :--- |
| **RandomResizedCrop** | Scale $(0.7, 1.0)$, Ratio $(0.85, 1.15)$, $p=1.0$ | Simulates variable patient positioning and zoom. | **Appropriate:** Scale $\ge 0.70$ prevents cropping out peripheral lung lesions or margin borders. |
| **HorizontalFlip** | $p=0.5$ | Increases sample diversity. | **Safe for Dermatology/Pathology/OCT.** *Note:* For Chest X-ray, inverts anatomical laterality (heart position). |
| **Rotate** | Limit $\pm 15^\circ$, $p=0.3$, Border=0 | Simulates patient tilt on scanner bed. | **Appropriate:** $\le 15^\circ$ keeps anatomical upright orientation valid. |
| **CLAHE** | Clip limit 4.0, Grid $(8, 8)$, $p=0.3$ | Enhances local tissue contrast and micro-opacities. | **Highly Medically Beneficial:** Clinically approved for radiograph contrast. |
| **Blur (Gaussian / Median)** | Kernel $(3, 5)$, $p=0.2$ | Simulates optical defocus and scanner variation. | **Safe:** Low kernel size avoids erasing subtle nodules. |
| **ColorJitter** | Brightness 0.15, Contrast 0.15, Sat 0.05, Hue 0.02, $p=0.3$ | Simulates illumination and stain differences. | **Appropriate:** Hue & saturation heavily constrained to protect histology stains and melanin markers. |
| **Gaussian Noise** | $\sigma \in (0.01, 0.05)$, $p=0.2$ | Simulates detector electronic noise. | **Safe:** Low variance preserves diagnostic SNR. |
| **CoarseDropout (Cutout)** | 1–4 holes, max size $\text{img\_size}/8$, $p=0.2$ | Prevents reliance on localized artifacts/tubes. | **Appropriate:** Small hole size prevents masking entire organs. |

---

## 6. Loss Function Audit

### 6.1 Multi-Label vs. Multi-Class Verification
* **Multi-Class Tasks (PathMNIST, Retinal OCT, Brain MRI, ISIC):**
  * Uses `FocalLoss(gamma=2.0)` or `CrossEntropyLoss`.
  * Correctly computes Softmax over logits: $p_i = \frac{e^{z_i}}{\sum_j e^{z_j}}$.
* **Multi-Label Tasks (ChestX-ray14, CheXpert, VinDr-CXR):**
  * Evaluates targets as binary multi-hot matrices ($B, C$).
  * Correctly uses `AsymmetricBCELoss` or Binary Focal Loss with **14 independent Sigmoid activations**:
    $$p_c = \sigma(z_c) = \frac{1}{1 + e^{-z_c}}$$
  * **VERIFIED:** The model does NOT apply Softmax across multi-label classes.

---

## 7. Optimizer & Learning Rate Audit

* **Optimizer:** AdamW (`torch.optim.AdamW`)
* **Base Learning Rate:** $10^{-4}$ (Fine-tuning) / $5 \times 10^{-5}$ (High-accuracy config)
* **Weight Decay:** $0.05$ (applied strictly to 2D/multi-dim weight tensors; biases, BatchNorm, and LayerNorm have weight decay explicitly set to $0.0$).
* **Layer-wise Learning Rate Decay (LLRD):**
  $$\text{LR}_{\text{stage}} = \text{Base LR} \times (\text{layer\_decay})^{4 - \text{stage\_id}}$$
  With `layer_decay=0.75`, earlier convolutional stages learn at smaller step sizes while the task head learns at full base LR. This prevents catastrophic forgetting of low-level visual primitives.

---

## 8. Learning Rate Scheduler Audit

* **Scheduler Type:** `SequentialLR` (Linear Warmup + Cosine Annealing)
* **Warmup:** 5 epochs linear warmup from $0.01 \times \text{LR}$ to $1.0 \times \text{LR}$.
* **Decay:** Cosine decay over remaining epochs down to $\eta_{\min} = 10^{-6}$.
* **Step Frequency:** Stepped once per epoch after validation.
* **Assessment:** Highly stable; prevents early gradient explosion in deep attention layers while ensuring smooth convergence at late epochs.

---

## 9. Training Pipeline Audit

* **Mixed Precision:** Native PyTorch Automatic Mixed Precision (`torch.amp.autocast("cuda")` + `torch.amp.GradScaler("cuda")`).
* **Gradient Regularization:** Gradient norm clipping at $1.0$ (`torch.nn.utils.clip_grad_norm_`).
* **Multi-Dataset Balanced Sampler:** `MultiDatasetBalancedSampler` balances sampling frequencies across heterogeneous datasets during joint training.
* **Early Stopping:** Configured with `patience=15` monitoring validation loss / AUROC.
* **Checkpoint Tracking:** `CheckpointManager` saves periodic checkpoints, latest state, and `best_model.pt` based on validation AUROC.

---

## 10. Evaluation & Metric Calculation Audit

* **Multi-Class Evaluation:**
  * Top-1 Accuracy (`accuracy_score`)
  * Balanced Accuracy (`balanced_accuracy_score` — mean recall per class, essential for imbalanced cohorts)
  * Macro & Weighted F1-score
  * Cohen's Kappa ($\kappa$ — inter-rater reliability)
  * One-vs-Rest Macro AUROC (`roc_auc_score(multi_class="ovr")`)
* **Multi-Label Chest X-Ray Evaluation:**
  * Per-disease AUROC (computed per pathology column)
  * Mean Macro AUROC
  * Mean Average Precision (mAP via `average_precision_score`)
  * Mean Sensitivity & Specificity
* **Critical Finding on Thresholding:**
  * In `metrics.py:98`, multi-label binary conversion uses a hardcoded threshold:
    $$\hat{y}_c = \mathbb{I}(p_c \ge 0.5)$$
  * Because diseases like Hernia ($<0.5\%$ prevalence) or Pneumonia ($<3\%$) have low baseline prior probability, a rigid threshold of 0.5 depresses sensitivity and F1. Threshold optimization (Youden's index / F1 maximization) is provided in `find_optimal_threshold()` but is not actively executed during evaluation passes.

---

## 11. Data Leakage Audit

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                           DATA LEAKAGE AUDIT MATRIX                         │
├──────────────────────────┬──────────────┬───────────────────────────────────┤
│ Leakage Dimension        │ Status       │ Findings & Risk Level             │
├──────────────────────────┼──────────────┼───────────────────────────────────┤
│ Train-to-Test Leakage    │ Clean        │ Benchmark test sets are isolated. │
│ Train-to-Val (ISIC)      │ HIGH RISK    │ Random split leaks patient/lesion │
│ Train-to-Val (ChestXray) │ MODERATE     │ Random split on train_val list   │
│ Normalization Leakage    │ Clean        │ Uses fixed ImageNet statistics.   │
│ Test Augmentation        │ Clean        │ Eval transforms are deterministic.│
│ Threshold Tuning Leakage │ Clean        │ No test labels used in tuning.    │
└──────────────────────────┴──────────────┴───────────────────────────────────┘
```

---

## 12. Inference & Serving Audit

* **API Engine:** FastAPI (`/predict`, `/predict/detect`, `/predict/roi`, `/predict/batch`, `/health`, `/model/info`, `/model/switch`).
* **Interactive UI:** Web dashboard served at `http://localhost:8000/dashboard/index.html`.
* **Interpretability:** Grad-CAM attention heatmap generation with automated bounding box extraction.
* **Consistency Check:** Preprocessing in API (`api.py:1140-1160`) matches `MedicalEvalTransform` (Resize to $1.14 \times \text{size} \to$ CenterCrop to $224 \times 224 \to$ Normalize).

---

## 13. Performance Bottleneck Analysis

| Priority | Issue / Bottleneck | Root Cause | Impacted Modalities |
| :---: | :--- | :--- | :--- |
| **P0** | Patient/Lesion Split Leakage | Random image index permutation in `isic_skin.py` and `chestxray14.py` | ISIC Dermoscopy, NIH ChestX-ray14 |
| **P0** | Hardcoded 0.5 Threshold on Multi-Label | Fixed 0.5 threshold on low-prevalence chest findings | Chest X-Ray (14 labels) |
| **P1** | Input Resolution Limitation ($224 \times 224$) | High-resolution radiographs ($1024+$) downsampled to $224$ lose micro-nodules | Chest X-Ray, Dermoscopy |
| **P1** | Rule-Based Feature Classifier in Serving | Heuristic tree in `_analyze_skin_features` overrides neural model on domain switch | Serving / Dashboard |
| **P2** | Class Imbalance on Long-Tailed Diseases | Standard cross-entropy without dynamic per-batch class weights | Dermatology, Chest X-Ray |
| **P2** | Grayscale Channel Replication vs Dedicated Preprocessing | Repeating 1 channel to 3 channels without optimal DICOM windowing | Chest Radiography, Brain MRI |
| **P3** | Test-Time Augmentation (TTA) Disabled by Default | Single-pass evaluation without horizontal flip averaging | All Validation & Test Runs |

---

## 14. Priority Ranking

```
P0 (Critical) ──► Patient-level split isolation & Dynamic multi-label thresholding
P1 (High)     ──► Resolution upgrade to 384×384 & Full neural serving integration
P2 (Medium)   ──► Class-balanced loss tuning & Modality-specific DICOM windowing
P3 (Low)      ──► Test-Time Augmentation (TTA) & ONNX runtime inference acceleration
```

---

## 15. Recommended Improvement Plan

1. **Step 1: Fix Patient/Lesion Grouping in Data Splits (P0)**
   * Update `ISICSkinDataset` to group by `lesion_id` / `patient_id` when metadata is available.
   * Update `ChestXray14Dataset` to group `train_val_list.txt` by unique patient prefix (`00000001_...`).
2. **Step 2: Implement Dynamic Per-Class Threshold Optimization (P0)**
   * Run `find_optimal_threshold()` on validation probabilities to select class-specific operating points maximizing Youden's index ($J = \text{Sens} + \text{Spec} - 1$) or F1, then apply these thresholds to test evaluation.
3. **Step 3: Train / Fine-Tune with High Resolution (384×384) (P1)**
   * Execute training using `configs/training/high_acc_finetune.yaml` (`img_size: 384`, `loss: asymmetric_bce`, `use_clahe: true`).
4. **Step 4: Enable Test-Time Augmentation (TTA) in Evaluation (P3)**
   * Average original and horizontal flip forward passes during evaluation for an immediate $+0.5\%\text{--}1.2\%$ AUROC boost.

---
*Report saved to [`PROJECT_AUDIT.md`](file:///C:/MedVision/PROJECT_AUDIT.md).*
