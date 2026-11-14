"""
Automated unit tests for data split isolation and leakage prevention using standard library unittest.
"""

import unittest
from pathlib import Path
import numpy as np
import pandas as pd
import torch

from medvision.data.group_split import (
    split_groups,
    validate_no_group_leakage,
    compute_file_md5,
    compute_dhash,
    check_dataset_duplicates,
)


class TestGroupSplitting(unittest.TestCase):
    """Test core group-aware splitting algorithms."""

    def test_zero_group_leakage_synthetic(self):
        # 100 images belonging to 20 patients (5 images per patient)
        patient_ids = [f"patient_{i // 5:03d}" for i in range(100)]
        indices = list(range(100))
        labels = [i % 4 for i in range(100)]

        train_idx, val_idx, test_idx = split_groups(
            indices=indices,
            groups=patient_ids,
            labels=labels,
            val_ratio=0.15,
            test_ratio=0.15,
            seed=42,
            stratify=True,
        )

        train_patients = {patient_ids[i] for i in train_idx}
        val_patients = {patient_ids[i] for i in val_idx}
        test_patients = {patient_ids[i] for i in test_idx}

        # Zero overlap assertions
        self.assertEqual(len(train_patients.intersection(val_patients)), 0, "Train-Val patient leakage!")
        self.assertEqual(len(train_patients.intersection(test_patients)), 0, "Train-Test patient leakage!")
        self.assertEqual(len(val_patients.intersection(test_patients)), 0, "Val-Test patient leakage!")

        # All indices accounted for without duplicate sample assignment
        total_assigned = len(train_idx) + len(val_idx) + len(test_idx)
        self.assertEqual(total_assigned, 100)
        self.assertEqual(len(set(train_idx).intersection(set(val_idx))), 0)

    def test_reproducibility_with_fixed_seed(self):
        patient_ids = [f"patient_{i // 3:03d}" for i in range(60)]
        indices = list(range(60))

        train_1, val_1, test_1 = split_groups(indices, patient_ids, seed=42, val_ratio=0.2, test_ratio=0.2)
        train_2, val_2, test_2 = split_groups(indices, patient_ids, seed=42, val_ratio=0.2, test_ratio=0.2)

        self.assertEqual(train_1, train_2)
        self.assertEqual(val_1, val_2)
        self.assertEqual(test_1, test_2)

    def test_validation_function_detects_leakage(self):
        # Valid non-overlapping sets
        train_p = ["p1", "p2", "p3"]
        val_p = ["p4", "p5"]
        test_p = ["p6", "p7"]
        res = validate_no_group_leakage(train_p, val_p, test_p)
        self.assertEqual(res["status"], "PASSED")

        # Overlapping sets should raise ValueError
        val_p_leaked = ["p3", "p4"]  # p3 is in both train and val
        with self.assertRaises(ValueError):
            validate_no_group_leakage(train_p, val_p_leaked, test_p)


class TestISICPatientLesionHierarchy(unittest.TestCase):
    """Test ISIC Dermoscopy hierarchy: patient_id -> lesion_id -> image_id."""

    def test_isic_hierarchy_leakage_prevention(self):
        # Create synthetic metadata representing multiple lesions per patient and multiple images per lesion
        data = []
        for p_num in range(15):
            p_id = f"IP_{p_num:04d}"
            for l_num in range(2):
                l_id = f"IL_{p_num:04d}_{l_num}"
                for img_num in range(2):
                    img_id = f"ISIC_{p_num:04d}_{l_num}_{img_num}"
                    data.append({
                        "image": img_id,
                        "patient_id": p_id,
                        "lesion_id": l_id,
                        "label": p_num % 8,
                    })

        df = pd.DataFrame(data)
        indices = list(range(len(df)))
        groups = [f"patient_{row.patient_id}" for _, row in df.iterrows()]
        labels = df["label"].tolist()

        train_idx, val_idx, test_idx = split_groups(
            indices=indices,
            groups=groups,
            labels=labels,
            val_ratio=0.2,
            test_ratio=0.2,
            seed=42,
            stratify=True,
        )

        train_df = df.iloc[train_idx]
        val_df = df.iloc[val_idx]
        test_df = df.iloc[test_idx]

        train_pts = set(train_df["patient_id"])
        val_pts = set(val_df["patient_id"])
        test_pts = set(test_df["patient_id"])

        train_les = set(train_df["lesion_id"])
        val_les = set(val_df["lesion_id"])
        test_les = set(test_df["lesion_id"])

        # Patient isolation
        self.assertEqual(len(train_pts.intersection(val_pts)), 0, "Patient leakage in ISIC!")
        self.assertEqual(len(train_pts.intersection(test_pts)), 0, "Patient leakage in ISIC!")
        self.assertEqual(len(val_pts.intersection(test_pts)), 0, "Patient leakage in ISIC!")

        # Lesion isolation
        self.assertEqual(len(train_les.intersection(val_les)), 0, "Lesion leakage in ISIC!")
        self.assertEqual(len(train_les.intersection(test_les)), 0, "Lesion leakage in ISIC!")
        self.assertEqual(len(val_les.intersection(test_les)), 0, "Lesion leakage in ISIC!")


class TestChestXrayPatientIsolation(unittest.TestCase):
    """Test NIH ChestX-ray14 patient ID extraction and train/val split isolation."""

    def test_chestxray_patient_isolation(self):
        filenames = []
        for pid in range(1, 31):
            for img_idx in range(3):
                filenames.append(f"{pid:08d}_{img_idx:03d}.png")

        patient_ids = [fname.split("_")[0] for fname in filenames]
        labels = [np.random.randint(0, 2, 14).astype(np.float32) for _ in filenames]

        indices = list(range(len(filenames)))
        train_idx, val_idx, _ = split_groups(
            indices=indices,
            groups=patient_ids,
            labels=labels,
            val_ratio=0.2,
            test_ratio=0.0,
            seed=42,
            stratify=True,
        )

        train_fnames = [filenames[i] for i in train_idx]
        val_fnames = [filenames[i] for i in val_idx]

        train_p = {f.split("_")[0] for f in train_fnames}
        val_p = {f.split("_")[0] for f in val_fnames}

        self.assertEqual(len(train_p.intersection(val_p)), 0, "Patient overlap between train and val in ChestX-ray14!")


class TestCheXpertPatientStudyIsolation(unittest.TestCase):
    """Test Stanford CheXpert patient and study path isolation."""

    def test_chexpert_path_extraction_and_isolation(self):
        paths = []
        for p in range(1, 21):
            pid = f"patient{p:05d}"
            for s in range(1, 3):
                sid = f"study{s}"
                for v in ["view1_frontal.jpg", "view2_lateral.jpg"]:
                    paths.append(f"CheXpert-v1.0-small/train/{pid}/{sid}/{v}")

        import re
        patient_ids = [re.search(r"(patient\d+)", p).group(1) for p in paths]
        study_ids = [f"{re.search(r'(patient\d+)', p).group(1)}_{re.search(r'(study\d+)', p).group(1)}" for p in paths]

        indices = list(range(len(paths)))
        train_idx, val_idx, _ = split_groups(
            indices=indices,
            groups=patient_ids,
            val_ratio=0.2,
            test_ratio=0.0,
            seed=42,
        )

        train_patients = {patient_ids[i] for i in train_idx}
        val_patients = {patient_ids[i] for i in val_idx}

        train_studies = {study_ids[i] for i in train_idx}
        val_studies = {study_ids[i] for i in val_idx}

        self.assertEqual(len(train_patients.intersection(val_patients)), 0, "Patient leakage in CheXpert!")
        self.assertEqual(len(train_studies.intersection(val_studies)), 0, "Study leakage in CheXpert!")


class TestDuplicateDetection(unittest.TestCase):
    """Test duplicate image and filename detection utilities."""

    def test_duplicate_filename_detection(self):
        train_p = ["/data/train/img1.png", "/data/train/img2.png"]
        val_p = ["/data/val/img2.png", "/data/val/img3.png"]

        res = check_dataset_duplicates(train_p, val_p)
        self.assertEqual(res["status"], "DUPLICATES_FOUND")
        self.assertEqual(res["filename_collisions_train_val"], 1)

    def test_dhash_perceptual_similarity(self):
        arr1 = np.ones((64, 64, 3), dtype=np.uint8) * 255
        arr2 = np.ones((64, 64, 3), dtype=np.uint8) * 255
        h1 = compute_dhash(arr1)
        h2 = compute_dhash(arr2)
        self.assertEqual(h1, h2)


if __name__ == "__main__":
    unittest.main()
