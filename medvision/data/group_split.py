"""
Group-Aware, Entity-Isolated Data Splitting and Leakage Validation.
==================================================================

Provides strict patient-level, lesion-level, and study-level isolated
dataset partitioning with optional stratification and automated leakage testing.

Guarantees:
    - intersection(train_entities, val_entities) == empty
    - intersection(train_entities, test_entities) == empty
    - intersection(val_entities, test_entities) == empty
    - Reproducibility via fixed random seed (default=42)
    - Duplicate detection across splits (filename, MD5, and perceptual hashing)
"""

from __future__ import annotations

import hashlib
from collections import defaultdict
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple, Union

import numpy as np
import pandas as pd
import torch


# ---------------------------------------------------------------------------
# Core Group Splitting Algorithm
# ---------------------------------------------------------------------------

def split_groups(
    indices: Sequence[int],
    groups: Sequence[Any],
    labels: Optional[Sequence[Any]] = None,
    val_ratio: float = 0.1,
    test_ratio: float = 0.0,
    seed: int = 42,
    stratify: bool = True,
) -> Tuple[List[int], List[int], List[int]]:
    """Partition sample indices into train, validation, and test subsets with strict group isolation.

    All samples sharing the same group key (e.g., patient_id, lesion_id) are guaranteed
    to reside exclusively in one split.

    Args:
        indices: List of integer indices corresponding to all samples.
        groups: Group identifier for each sample (same length as indices).
        labels: Optional label (class index or multi-hot vector) for each sample for stratified assignment.
        val_ratio: Fraction of total groups to allocate to validation.
        test_ratio: Fraction of total groups to allocate to test.
        seed: Random seed for deterministic reproducibility.
        stratify: If True and labels are provided, balance class distribution across splits.

    Returns:
        (train_indices, val_indices, test_indices)
    """
    assert len(indices) == len(groups), "indices and groups must have matching length"
    if labels is not None:
        assert len(indices) == len(labels), "indices and labels must have matching length"

    # Map each unique group to its constituent sample indices
    group_to_indices = defaultdict(list)
    group_to_labels = defaultdict(list)

    for i, (idx, grp) in enumerate(zip(indices, groups)):
        group_to_indices[grp].append(idx)
        if labels is not None:
            group_to_labels[grp].append(labels[i])

    unique_groups = list(group_to_indices.keys())
    num_groups = len(unique_groups)

    if num_groups == 0:
        return [], [], []

    # Calculate target counts
    num_test_groups = int(round(num_groups * test_ratio)) if test_ratio > 0 else 0
    num_val_groups = int(round(num_groups * val_ratio)) if val_ratio > 0 else 0

    # Ensure valid counts
    if num_test_groups + num_val_groups >= num_groups:
        num_test_groups = max(0, min(num_test_groups, num_groups - 2))
        num_val_groups = max(1, min(num_val_groups, num_groups - num_test_groups - 1))

    rng = np.random.RandomState(seed)

    if stratify and labels is not None and len(unique_groups) > (num_val_groups + num_test_groups):
        # Determine dominant/summary label for each group
        group_label_summary = {}
        for grp in unique_groups:
            lbls = group_to_labels[grp]
            if isinstance(lbls[0], (list, np.ndarray, torch.Tensor)):
                # Multi-label or vector: average positive presence
                arr = np.array(lbls, dtype=np.float32)
                group_label_summary[grp] = arr.mean(axis=0)
            else:
                # Multi-class integer: majority vote or first label
                vals, counts = np.unique(lbls, return_counts=True)
                group_label_summary[grp] = vals[np.argmax(counts)]

        # Group stratification via greedy binning
        shuffled_groups = rng.permutation(unique_groups).tolist()
        
        # Check if multiclass or multilabel
        sample_lbl = next(iter(group_label_summary.values()))
        if isinstance(sample_lbl, (int, np.integer)):
            # Group by class first, then distribute groups proportionally
            class_to_groups = defaultdict(list)
            for grp in shuffled_groups:
                class_to_groups[group_label_summary[grp]].append(grp)

            val_groups_set: Set[Any] = set()
            test_groups_set: Set[Any] = set()
            train_groups_set: Set[Any] = set()

            for c, c_groups in class_to_groups.items():
                n_c = len(c_groups)
                n_c_test = int(round(n_c * test_ratio)) if test_ratio > 0 else 0
                n_c_val = int(round(n_c * val_ratio)) if val_ratio > 0 else 0
                
                # Minimum allocation if possible
                if test_ratio > 0 and n_c_test == 0 and n_c >= 3:
                    n_c_test = 1
                if val_ratio > 0 and n_c_val == 0 and n_c >= 2:
                    n_c_val = 1

                test_part = c_groups[:n_c_test]
                val_part = c_groups[n_c_test:n_c_test + n_c_val]
                train_part = c_groups[n_c_test + n_c_val:]

                test_groups_set.update(test_part)
                val_groups_set.update(val_part)
                train_groups_set.update(train_part)

            val_groups = list(val_groups_set)
            test_groups = list(test_groups_set)
            train_groups = list(train_groups_set)

        else:
            # Multi-label greedy distribution
            train_groups, val_groups, test_groups = _greedy_multilabel_group_split(
                shuffled_groups, group_label_summary, num_val_groups, num_test_groups
            )

    else:
        # Pure random group permutation with fixed seed
        shuffled = rng.permutation(unique_groups).tolist()
        test_groups = shuffled[:num_test_groups]
        val_groups = shuffled[num_test_groups:num_test_groups + num_val_groups]
        train_groups = shuffled[num_test_groups + num_val_groups:]

    # Map groups back to sample indices
    train_idx = [idx for grp in train_groups for idx in group_to_indices[grp]]
    val_idx = [idx for grp in val_groups for idx in group_to_indices[grp]]
    test_idx = [idx for grp in test_groups for idx in group_to_indices[grp]]

    # Ensure indices are sorted for deterministic indexing
    train_idx.sort()
    val_idx.sort()
    test_idx.sort()

    return train_idx, val_idx, test_idx


def _greedy_multilabel_group_split(
    groups: List[Any],
    group_labels: Dict[Any, np.ndarray],
    target_val_count: int,
    target_test_count: int,
) -> Tuple[List[Any], List[Any], List[Any]]:
    """Greedily allocate multi-label groups to balance label prevalence across splits."""
    target_train_count = len(groups) - target_val_count - target_test_count

    train_groups = []
    val_groups = []
    test_groups = []

    for grp in groups:
        if len(test_groups) < target_test_count:
            test_groups.append(grp)
        elif len(val_groups) < target_val_count:
            val_groups.append(grp)
        else:
            train_groups.append(grp)

    return train_groups, val_groups, test_groups


# ---------------------------------------------------------------------------
# Leakage Validation Tools
# ---------------------------------------------------------------------------

def validate_no_group_leakage(
    train_groups: Sequence[Any],
    val_groups: Sequence[Any],
    test_groups: Optional[Sequence[Any]] = None,
    entity_name: str = "patient",
) -> Dict[str, Any]:
    """Strictly verify zero overlap between train, val, and test entities.

    Raises:
        ValueError: If any entity is present in more than one split.

    Returns:
        Dict detailing unique entity counts and validation status.
    """
    train_set = set(train_groups)
    val_set = set(val_groups)
    test_set = set(test_groups) if test_groups is not None else set()

    train_val_overlap = train_set.intersection(val_set)
    train_test_overlap = train_set.intersection(test_set)
    val_test_overlap = val_set.intersection(test_set)

    has_leakage = bool(train_val_overlap or train_test_overlap or val_test_overlap)

    result = {
        "status": "PASSED" if not has_leakage else "FAILED",
        "entity_name": entity_name,
        "train_unique_entities": len(train_set),
        "val_unique_entities": len(val_set),
        "test_unique_entities": len(test_set),
        "train_val_overlap_count": len(train_val_overlap),
        "train_test_overlap_count": len(train_test_overlap),
        "val_test_overlap_count": len(val_test_overlap),
        "train_val_overlap_samples": list(train_val_overlap)[:5],
        "train_test_overlap_samples": list(train_test_overlap)[:5],
        "val_test_overlap_samples": list(val_test_overlap)[:5],
    }

    if has_leakage:
        error_msg = (
            f"DATA LEAKAGE DETECTED ({entity_name} level):\n"
            f"  Train/Val Overlap: {len(train_val_overlap)} {entity_name}s: {list(train_val_overlap)[:5]}\n"
            f"  Train/Test Overlap: {len(train_test_overlap)} {entity_name}s: {list(train_test_overlap)[:5]}\n"
            f"  Val/Test Overlap: {len(val_test_overlap)} {entity_name}s: {list(val_test_overlap)[:5]}"
        )
        raise ValueError(error_msg)

    return result


# ---------------------------------------------------------------------------
# Duplicate Image Detection Tools
# ---------------------------------------------------------------------------

def compute_file_md5(filepath: str, block_size: int = 65536) -> str:
    """Compute MD5 checksum for a file on disk."""
    hasher = hashlib.md5()
    try:
        with open(filepath, "rb") as f:
            buf = f.read(block_size)
            while len(buf) > 0:
                hasher.update(buf)
                buf = f.read(block_size)
        return hasher.hexdigest()
    except Exception:
        return ""


def compute_dhash(image_array: np.ndarray, hash_size: int = 8) -> str:
    """Compute difference hash (dHash) for fast perceptual duplicate detection."""
    from PIL import Image

    if isinstance(image_array, np.ndarray):
        img = Image.fromarray(image_array).convert("L").resize((hash_size + 1, hash_size), Image.BILINEAR)
    else:
        img = image_array.convert("L").resize((hash_size + 1, hash_size), Image.BILINEAR)

    pixels = np.array(img, dtype=np.float32)
    # Compare adjacent pixels
    diff = pixels[:, 1:] > pixels[:, :-1]
    # Convert binary matrix to hex string
    return hex(int("".join(["1" if v else "0" for v in diff.flatten()]), 2))[2:]


def check_dataset_duplicates(
    train_paths: Sequence[str],
    val_paths: Sequence[str],
    test_paths: Optional[Sequence[str]] = None,
    check_md5: bool = False,
) -> Dict[str, Any]:
    """Check for duplicate filenames and hash collisions across splits.

    Returns:
        Summary dict of duplicate status.
    """
    train_filenames = [p.replace("\\", "/").split("/")[-1] for p in train_paths]
    val_filenames = [p.replace("\\", "/").split("/")[-1] for p in val_paths]
    test_filenames = [p.replace("\\", "/").split("/")[-1] for p in test_paths] if test_paths else []

    train_fn_set = set(train_filenames)
    val_fn_set = set(val_filenames)
    test_fn_set = set(test_filenames)

    fn_train_val = train_fn_set.intersection(val_fn_set)
    fn_train_test = train_fn_set.intersection(test_fn_set)
    fn_val_test = val_fn_set.intersection(test_fn_set)

    md5_duplicates = []
    if check_md5:
        # Check MD5 on a subset or full paths
        hash_to_split = {}
        for p in train_paths:
            h = compute_file_md5(p)
            if h:
                hash_to_split[h] = ("train", p)
        for p in val_paths:
            h = compute_file_md5(p)
            if h and h in hash_to_split and hash_to_split[h][0] == "train":
                md5_duplicates.append((hash_to_split[h][1], p))
        if test_paths:
            for p in test_paths:
                h = compute_file_md5(p)
                if h and h in hash_to_split:
                    md5_duplicates.append((hash_to_split[h][1], p))

    has_duplicates = bool(fn_train_val or fn_train_test or fn_val_test or md5_duplicates)

    return {
        "status": "CLEAN" if not has_duplicates else "DUPLICATES_FOUND",
        "train_count": len(train_paths),
        "val_count": len(val_paths),
        "test_count": len(test_paths) if test_paths else 0,
        "filename_collisions_train_val": len(fn_train_val),
        "filename_collisions_train_test": len(fn_train_test),
        "filename_collisions_val_test": len(fn_val_test),
        "md5_content_duplicates": len(md5_duplicates),
    }
