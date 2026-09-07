"""Unit and Invariant Tests for RAM-H1200 Stage 3.1:
Authoritative Patient Count, Duplicate Detection, and Cross-Patient/Cross-Split Integrity.
"""
from __future__ import annotations

import hashlib
from pathlib import Path
import numpy as np
import pandas as pd
import pytest
from PIL import Image

from dataset_ram_h1200 import RAMH1200Dataset


def test_authoritative_patient_count():
    """Verify authoritative patient count and cohort distribution from manifest."""
    man_path = Path("artifacts/ram_h1200/embeddings/image_embedding_manifest.csv")
    assert man_path.exists(), "Manifest must exist"
    
    man = pd.read_csv(man_path)
    assert len(man) == 1200, f"Expected 1200 images, got {len(man)}"
    assert man["patient_id"].nunique() == 218, f"Authoritative patient count must be 218, got {man[patient_id].nunique()}"
    
    counts = man["patient_id"].value_counts()
    assert counts.min() == 1
    assert counts.max() == 42
    assert pytest.approx(counts.mean(), 0.001) == 5.5046
    assert counts.median() == 2.0


def test_duplicate_detection():
    """Verify detection and pixel/hash identity of all 6 duplicate pairs."""
    dup_path = Path("artifacts/ram_h1200/duplicate_resolution.csv")
    assert dup_path.exists(), "duplicate_resolution.csv must exist"
    
    dup_df = pd.read_csv(dup_path)
    assert len(dup_df) == 6, f"Expected exactly 6 duplicate pairs, got {len(dup_df)}"
    assert dup_df["pixel_identical"].all(), "All duplicate pairs must have identical pixels"
    assert dup_df["md5_identical"].all(), "All duplicate pairs must have identical MD5 hashes"
    assert (dup_df["embedding_cosine_sim"] >= 0.99999).all(), "All duplicate pairs must have identical embeddings"
    assert (dup_df["embedding_l2_diff"] == 0.0).all(), "Embedding L2 difference must be 0"


def test_cross_patient_duplicate_detection():
    """Verify forensic classification of same-patient vs cross-patient duplicates."""
    dup_df = pd.read_csv("artifacts/ram_h1200/duplicate_resolution.csv")
    
    same_patient_pairs = dup_df[dup_df["same_patient"] == True]
    cross_patient_pairs = dup_df[dup_df["same_patient"] == False]
    
    assert len(same_patient_pairs) == 4, f"Expected 4 same-patient duplicate pairs, got {len(same_patient_pairs)}"
    assert len(cross_patient_pairs) == 2, f"Expected 2 cross-patient duplicate pairs, got {len(cross_patient_pairs)}"
    
    # Verify patients involved in same-patient duplicates (P0052 and P0098)
    pids_same = set(same_patient_pairs["patient_id_1"]) | set(same_patient_pairs["patient_id_2"])
    assert pids_same == {52, 98}
    
    # Verify patients involved in cross-patient duplicates (P0178 and P0068)
    pids_cross = set(cross_patient_pairs["patient_id_1"]) | set(cross_patient_pairs["patient_id_2"])
    assert pids_cross == {178, 68}


def test_cross_split_duplicate_detection():
    """Verify that zero duplicates cross patient-disjoint splits."""
    dup_df = pd.read_csv("artifacts/ram_h1200/duplicate_resolution.csv")
    
    # In patient_disjoint split, all 6 pairs must reside within the same split partition
    assert dup_df["same_disjoint_split"].all(), "No duplicate pair may cross patient-disjoint splits"
    
    # Check that cross-patient duplicates are strictly isolated to train partition
    cross_patient_pairs = dup_df[dup_df["same_patient"] == False]
    for _, row in cross_patient_pairs.iterrows():
        assert row["patient_disjoint_split_1"] == "train"
        assert row["patient_disjoint_split_2"] == "train"
        assert row["contamination_risk"] == "LOW"


def test_stage3_1_artifacts_exist():
    """Verify all Stage 3.1 artifacts exist and are non-empty."""
    required_artifacts = [
        "artifacts/ram_h1200/final_patient_count_check.md",
        "artifacts/ram_h1200/duplicate_resolution.csv",
        "artifacts/ram_h1200/duplicate_resolution_report.md",
        "artifacts/ram_h1200/stage3_1_report.md",
    ]
    for art in required_artifacts:
        p = Path(art)
        assert p.exists(), f"Artifact missing: {art}"
        assert p.stat().st_size > 0, f"Artifact empty: {art}"
