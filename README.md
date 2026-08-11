# 🏥 MedVision Foundation Model

> **Large-Scale Multi-Dataset Medical Image Understanding**

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://python.org)
[![PyTorch 2.2+](https://img.shields.io/badge/pytorch-2.2+-ee4c2c.svg)](https://pytorch.org)
[![License](https://img.shields.io/badge/license-Apache%202.0-green.svg)](LICENSE)

A production-grade medical image foundation model trained on **700K+ images** across multiple clinical domains using a **CNN-Transformer hybrid (MedViT)** architecture with self-supervised pretraining, distributed training, and full MLOps support.

---

## ✨ Key Features

| Feature | Details |
|:---|:---|
| 🧠 **MedViT Architecture** | CNN-Transformer hybrid with 4 hierarchical stages (25M–110M params) |
| 📊 **700K+ Images** | 7 datasets across chest X-ray, retinal OCT, dermatology, pathology |
| 🔬 **Self-Supervised Pretraining** | MAE (Masked Autoencoder) + BYOL contrastive learning |
| ⚡ **Distributed Training** | PyTorch DDP/FSDP with mixed precision (BF16/FP16) |
| 📈 **Medical Metrics** | AUROC, sensitivity/specificity, Cohen's Kappa, Grad-CAM |
| 🚀 **Production Ready** | FastAPI serving, ONNX export, Docker containers |
| ⚙️ **Config Management** | Hydra-based hierarchical configuration |

---

## 🏗️ Architecture

```
Input (B, 3, 224, 224)
    │
    ▼
ConvStem ─── 4× downsample ──→ (B, D, 56, 56)
    │
    ▼
Stage 1: ConvBlocks ─────────── Local features (edges, textures)
    │ PatchMerging
    ▼
Stage 2: HybridBlocks ──────── Local + Global fusion (gated)
    │ PatchMerging
    ▼
Stage 3: TransformerBlocks ──── Global attention (organ relationships)
    │ PatchMerging
    ▼
Stage 4: TransformerBlocks ──── Deep global reasoning
    │
    ▼
Global Avg Pool → Classification Head
```

**Three variants:**
- **MedViT-S** (25M params) — Single GPU / edge deployment
- **MedViT-B** (60M params) — Balanced performance *(recommended)*
- **MedViT-L** (110M params) — Maximum accuracy

---

## 📦 Datasets

| Dataset | Domain | Images | Task | Storage |
|:---|:---|---:|:---|---:|
| NIH ChestX-ray14 | Chest X-ray | 112,120 | Multi-label (14) | 42 GB |
| CheXpert | Chest X-ray | 224,316 | Multi-label (14) | 11 GB |
| VinDr-CXR | Chest X-ray | 18,000 | Multi-label (22) | 3 GB |
| RSNA Pneumonia | Chest X-ray | 30,000 | Binary | 4 GB |
| RetinalOCT | Retinal OCT | 84,495 | Multi-class (4) | 5.5 GB |
| ISIC Skin Lesion | Dermatology | 70,000+ | Multi-class (8) | 9 GB |
| PathMNIST | Pathology | 107,180 | Multi-class (9) | 0.2 GB |
| Brain MRI | Neuroimaging | 7,023 | Multi-class (4) | 1.2 GB |
| **Total** | | **~652K+** | | **~76 GB** |

---

## 🚀 Quick Start

### Installation

```bash
# Clone repository
git clone https://github.com/your-org/MedVision.git
cd MedVision

# Install dependencies
pip install -e ".[full]"
```

### Download Data

```bash
# List available datasets
python scripts/download_datasets.py --list

# Auto-download PathMNIST (smallest, for testing)
python scripts/download_datasets.py --dataset pathmnist

# Download all (prints manual instructions for restricted datasets)
python scripts/download_datasets.py --all
```

### Training

```bash
# Train with default config (MedViT-Base, all datasets)
python train.py

# Train small model for quick testing
python train.py model=medvit_small training.batch_size=64

# Multi-GPU distributed training
torchrun --nproc_per_node=4 train.py

# Self-supervised pretraining (MAE)
python pretrain.py training=pretrain_mae

# Self-supervised pretraining (BYOL)
python pretrain.py training=pretrain_contrastive
```

### Evaluation

```bash
python evaluate.py model.checkpoint=outputs/best_model.pt
```

### Serving

```bash
# Start API server
python serve.py --checkpoint outputs/best_model.pt --port 8000

# Test with curl
curl -X POST "http://localhost:8000/predict" -F "file=@test_xray.png"
```

---

## 📁 Project Structure

```
MedVision/
├── configs/                  # Hydra configs (model, data, training)
├── medvision/                # Core package
│   ├── models/               # MedViT architecture
│   ├── data/                 # Multi-dataset pipeline
│   ├── training/             # Trainer, distributed, losses
│   ├── pretraining/          # MAE + BYOL self-supervised
│   ├── evaluation/           # Metrics + Grad-CAM
│   ├── serving/              # FastAPI + ONNX export
│   └── utils/                # Logging, DICOM, registry
├── scripts/                  # Download & preprocessing
├── tests/                    # Unit tests
├── docker/                   # Containerization
├── train.py                  # Training entry point
├── pretrain.py               # Pretraining entry point
├── evaluate.py               # Evaluation entry point
└── serve.py                  # API server entry point
```

---

## ⚙️ Configuration

MedVision uses [Hydra](https://hydra.cc/) for configuration. Override any parameter from the CLI:

```bash
# Change model variant
python train.py model=medvit_large

# Adjust learning rate and batch size
python train.py training.lr=5e-5 training.batch_size=16

# Use single dataset
python train.py data=chestxray14
```

---

## 🧪 Testing

```bash
# Run all tests
pytest tests/ -v

# Run specific test suite
pytest tests/test_models.py -v

# Skip slow/GPU tests
pytest tests/ -v -m "not slow and not gpu"
```

---

## 🐳 Docker

```bash
# Build training image
docker build -f docker/Dockerfile.train -t medvision:train .

# Build serving image
docker build -f docker/Dockerfile.serve -t medvision:serve .

# Run API server
docker run -p 8000:8000 medvision:serve
```

---

## 📜 License

Apache License 2.0

---

## 📚 References

- MedViT: [Nejati et al., "MedViT: A Robust Vision Transformer for Generalized Medical Image Classification"](https://arxiv.org/abs/2302.09462)
- MAE: [He et al., "Masked Autoencoders Are Scalable Vision Learners"](https://arxiv.org/abs/2111.06377)
- BYOL: [Grill et al., "Bootstrap Your Own Latent"](https://arxiv.org/abs/2006.07733)
- CheXpert: [Irvin et al., "CheXpert: A Large Chest Radiograph Dataset"](https://arxiv.org/abs/1901.07031)
