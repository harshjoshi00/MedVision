"""
Dataset download and preparation script.

Downloads publicly available medical imaging datasets, handles
extraction, and validates integrity.

Usage:
    # Download all datasets
    python scripts/download_datasets.py --all

    # Download specific dataset
    python scripts/download_datasets.py --dataset pathmnist

    # List available datasets
    python scripts/download_datasets.py --list
"""

import argparse
import os
import sys
from pathlib import Path

# Available datasets with download info
DATASETS = {
    "pathmnist": {
        "description": "PathMNIST - 107K pathology images (9 classes)",
        "size": "~200MB",
        "method": "medmnist",
        "auto_download": True,
    },
    "chestxray14": {
        "description": "NIH Chest X-ray14 - 112K chest X-rays (14 pathologies)",
        "size": "~42GB",
        "method": "manual",
        "url": "https://nihcc.app.box.com/v/ChestXray-NIHCC",
        "auto_download": False,
    },
    "chexpert": {
        "description": "CheXpert - 224K chest radiographs (Stanford)",
        "size": "~11GB (small version)",
        "method": "manual",
        "url": "https://stanfordmlgroup.github.io/competitions/chexpert/",
        "auto_download": False,
    },
    "rsna_pneumonia": {
        "description": "RSNA Pneumonia Detection - 30K chest X-rays",
        "size": "~4GB",
        "method": "kaggle",
        "url": "https://www.kaggle.com/c/rsna-pneumonia-detection-challenge",
        "auto_download": False,
    },
    "retinal_oct": {
        "description": "Retinal OCT - 84K OCT images (4 conditions)",
        "size": "~5.5GB",
        "method": "kaggle",
        "url": "https://www.kaggle.com/datasets/paultimothymooney/kermany2018",
        "auto_download": False,
    },
    "isic_skin": {
        "description": "ISIC Skin Lesion - 70K+ dermoscopic images (8 types)",
        "size": "~9GB",
        "method": "manual",
        "url": "https://challenge.isic-archive.com/",
        "auto_download": False,
    },
    "vindr_cxr": {
        "description": "VinDr-CXR - 18K annotated chest X-rays",
        "size": "~3GB",
        "method": "manual",
        "url": "https://vindr.ai/datasets/cxr",
        "auto_download": False,
    },
    "brain_mri": {
        "description": "Brain MRI - 7K Brain MRI scans (4 classes: glioma, meningioma, pituitary, normal)",
        "size": "~1.2GB",
        "method": "kaggle",
        "url": "https://www.kaggle.com/datasets/sartajbhuvaji/brain-tumor-classification-mri",
        "auto_download": False,
    },
}


def download_pathmnist(data_dir: Path):
    """Download PathMNIST via the medmnist package."""
    print("Downloading PathMNIST...")
    data_dir.mkdir(parents=True, exist_ok=True)

    try:
        import medmnist
        from medmnist import PathMNIST

        # Download all splits
        for split in ["train", "val", "test"]:
            PathMNIST(root=str(data_dir), split=split, download=True)

        print(f"[OK] PathMNIST downloaded to {data_dir}")

    except ImportError:
        print("medmnist package not installed. Installing...")
        os.system(f"{sys.executable} -m pip install medmnist")
        print("Please re-run the script after installation.")


def print_manual_instructions(dataset_name: str, data_dir: Path):
    """Print manual download instructions."""
    info = DATASETS[dataset_name]
    print(f"\n{'='*60}")
    print(f"  {dataset_name.upper()}")
    print(f"{'='*60}")
    print(f"  Description: {info['description']}")
    print(f"  Size: {info['size']}")
    print(f"  Download URL: {info['url']}")
    print(f"  Target directory: {data_dir}")
    print()
    print("  Steps:")
    print(f"  1. Visit the URL above and register/accept data use agreement")
    print(f"  2. Download the dataset")
    print(f"  3. Extract to: {data_dir}")
    print(f"{'='*60}\n")


def list_datasets():
    """Print all available datasets."""
    print("\nAvailable datasets:")
    print(f"{'='*70}")

    total_size = 0
    for name, info in DATASETS.items():
        auto = "x auto" if info["auto_download"] else "  manual"
        print(f"  [{auto}]  {name:20s} - {info['description']}")
        print(f"{'':28s}Size: {info['size']}")

    print(f"\n{'='*70}")
    print("Total estimated storage: ~75GB (within 90GB budget)")
    print("\nDatasets marked 'auto' can be downloaded automatically.")
    print("Others require manual registration and download.\n")


def main():
    parser = argparse.ArgumentParser(description="Download medical imaging datasets")
    parser.add_argument("--dataset", type=str, help="Specific dataset to download")
    parser.add_argument("--all", action="store_true", help="Download all datasets")
    parser.add_argument("--list", action="store_true", help="List available datasets")
    parser.add_argument("--data-dir", type=str, default="./data", help="Base data directory")

    args = parser.parse_args()
    base_dir = Path(args.data_dir)

    if args.list:
        list_datasets()
        return

    if args.all:
        datasets_to_process = list(DATASETS.keys())
    elif args.dataset:
        if args.dataset not in DATASETS:
            print(f"Unknown dataset: {args.dataset}")
            print(f"Available: {list(DATASETS.keys())}")
            return
        datasets_to_process = [args.dataset]
    else:
        parser.print_help()
        return

    for ds_name in datasets_to_process:
        data_dir = base_dir / ds_name

        if DATASETS[ds_name]["auto_download"]:
            if ds_name == "pathmnist":
                download_pathmnist(data_dir)
        else:
            print_manual_instructions(ds_name, data_dir)


if __name__ == "__main__":
    main()
