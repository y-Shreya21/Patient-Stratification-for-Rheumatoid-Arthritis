"""Unit and Invariant Tests for RAM-H1200 Stage 4:
Patient-Level Representation, Embedding Aggregation, Split Integrity & Robustness.
"""
from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd
import pytest
from scipy.stats import trim_mean

from patient_embeddings_ram_h1200 import (
    aggregate_patient_embeddings,
    build_patient_manifest,
    check_patient_embedding_integrity,
    compute_patient_distribution,
    compute_robustness_metrics,
)
from patient_evaluation_ram_h1200 import (
    evaluate_patient_damage_regression,
    evaluate_patient_ra_classification,
    run_all_patient_baselines,
    verify_patient_split_disjointness,
)


@pytest.fixture
def image_manifest():
    path = Path("artifacts/ram_h1200/embeddings/image_embedding_manifest.csv")
    assert path.exists(), f"Image manifest missing at {path}"
    return pd.read_csv(path)


@pytest.fixture
def image_embeddings():
    path = Path("artifacts/ram_h1200/embeddings/image_embeddings.npy")
    assert path.exists(), f"Image embeddings missing at {path}"
    return np.load(path)


@pytest.fixture
def patient_manifest():
    path = Path("artifacts/ram_h1200/embeddings/patient_embedding_manifest.csv")
    assert path.exists(), f"Patient manifest missing at {path}"
    return pd.read_csv(path)


@pytest.fixture
def patient_mean_primary():
    path = Path("artifacts/ram_h1200/embeddings/patient_embeddings_mean_primary.npy")
    assert path.exists(), f"Patient mean primary embeddings missing at {path}"
    return np.load(path)


# 1. Patient Grouping
def test_patient_grouping_and_cohort_counts(image_manifest):
    """Verify grouping into 218 unique patients and 1,200 images."""
    dist_info = compute_patient_distribution(image_manifest)
    assert dist_info["total_images"] == 1200
    assert dist_info["unique_patients"] == 218
    assert dist_info["min_images_per_patient"] == 1
    assert dist_info["max_images_per_patient"] == 42
    assert pytest.approx(dist_info["mean_images_per_patient"], 0.001) == 5.5046
    assert dist_info["median_images_per_patient"] == 2.0


# 2. Mean Aggregation Math
def test_mean_aggregation_math(image_manifest, image_embeddings):
    """Verify mathematical exactness of mean pooling aggregation."""
    patient_embs, p_manifest = aggregate_patient_embeddings(
        image_embeddings=image_embeddings,
        image_manifest_df=image_manifest,
        method="mean",
        exclude_duplicates=False,
    )
    assert patient_embs.shape == (218, 1024)

    # Test random 5 patients
    np.random.seed(42)
    sample_pids = np.random.choice(p_manifest["patient_id"].unique(), size=5, replace=False)
    for pid in sample_pids:
        idx = p_manifest[p_manifest["patient_id"] == pid]["embedding_index"].iloc[0]
        img_idxs = image_manifest[image_manifest["patient_id"] == pid]["embedding_index"].values
        expected_mean = np.mean(image_embeddings[img_idxs], axis=0)
        np.testing.assert_allclose(patient_embs[idx], expected_mean, rtol=1e-5, atol=1e-6)


# 3. Median Aggregation Math
def test_median_aggregation_math(image_manifest, image_embeddings):
    """Verify coordinate-wise median aggregation."""
    patient_embs, p_manifest = aggregate_patient_embeddings(
        image_embeddings=image_embeddings,
        image_manifest_df=image_manifest,
        method="median",
        exclude_duplicates=False,
    )
    for pid in [1, 29, 40]:  # Patients with multiple images
        idx = p_manifest[p_manifest["patient_id"] == pid]["embedding_index"].iloc[0]
        img_idxs = image_manifest[image_manifest["patient_id"] == pid]["embedding_index"].values
        expected_med = np.median(image_embeddings[img_idxs], axis=0)
        np.testing.assert_allclose(patient_embs[idx], expected_med, rtol=1e-5, atol=1e-6)


# 4. Trimmed Mean Aggregation Math
def test_trimmed_mean_aggregation_math(image_manifest, image_embeddings):
    """Verify 10% trimmed mean aggregation on patients with >= 4 images."""
    patient_embs, p_manifest = aggregate_patient_embeddings(
        image_embeddings=image_embeddings,
        image_manifest_df=image_manifest,
        method="trimmed_mean",
        exclude_duplicates=False,
        trim_fraction=0.10,
        min_images_for_trim=4,
    )
    # Check patient with 20 images
    p1_idx = p_manifest[p_manifest["patient_id"] == 1]["embedding_index"].iloc[0]
    p1_img_idxs = image_manifest[image_manifest["patient_id"] == 1]["embedding_index"].values
    expected_trim = trim_mean(image_embeddings[p1_img_idxs], proportiontocut=0.10, axis=0)
    np.testing.assert_allclose(patient_embs[p1_idx], expected_trim, rtol=1e-5, atol=1e-6)


# 5. Image Count Tracking
def test_image_count_tracking(patient_manifest):
    """Verify that image_count, images_used, and images_excluded are consistent."""
    assert len(patient_manifest) == 218
    assert patient_manifest["image_count"].sum() == 1200
    assert patient_manifest["images_used"].sum() == 1198
    assert patient_manifest["images_excluded"].sum() == 2
    assert (patient_manifest["images_used"] + patient_manifest["images_excluded"] == patient_manifest["image_count"]).all()


# 6. Patient Uniqueness
def test_patient_uniqueness(patient_manifest, patient_mean_primary):
    """Verify 1 row per patient, unique IDs, and correct shapes."""
    assert len(patient_manifest) == 218
    assert patient_manifest["patient_id"].nunique() == 218
    assert len(patient_mean_primary) == 218
    assert patient_mean_primary.shape == (218, 1024)
    assert patient_mean_primary.dtype == np.float32


# 7. Split Integrity & Zero Patient Leakage
def test_patient_split_integrity(patient_manifest):
    """Verify strict disjointness of patient splits."""
    verify_patient_split_disjointness(patient_manifest)

    train_pts = set(patient_manifest[patient_manifest["split"] == "train"]["patient_id"])
    val_pts = set(patient_manifest[patient_manifest["split"] == "val"]["patient_id"])
    test_pts = set(patient_manifest[patient_manifest["split"] == "test"]["patient_id"])

    assert len(train_pts) == 152
    assert len(val_pts) == 33
    assert len(test_pts) == 33
    assert train_pts & val_pts == set()
    assert train_pts & test_pts == set()
    assert val_pts & test_pts == set()


# 8. Duplicate Exclusion
def test_duplicate_exclusion(patient_manifest):
    """Verify that only cross-patient duplicate images from P0178 are excluded in Primary."""
    p178_row = patient_manifest[patient_manifest["patient_id"] == 178].iloc[0]
    p68_row = patient_manifest[patient_manifest["patient_id"] == 68].iloc[0]

    assert p178_row["image_count"] == 10
    assert p178_row["images_used"] == 8
    assert p178_row["images_excluded"] == 2

    assert p68_row["image_count"] == 2
    assert p68_row["images_used"] == 2
    assert p68_row["images_excluded"] == 0

    # All other 216 patients must have 0 excluded images
    other_pts = patient_manifest[~patient_manifest["patient_id"].isin([178])]
    assert (other_pts["images_excluded"] == 0).all()


# 9. Deterministic Aggregation
def test_deterministic_aggregation(image_manifest, image_embeddings):
    """Verify identical bitwise outputs on repeated execution."""
    emb1, _ = aggregate_patient_embeddings(image_embeddings, image_manifest, method="mean", exclude_duplicates=True)
    emb2, _ = aggregate_patient_embeddings(image_embeddings, image_manifest, method="mean", exclude_duplicates=True)
    np.testing.assert_array_equal(emb1, emb2)


# 10. Embedding Alignment & Non-Degeneracy
def test_embedding_alignment_and_non_degeneracy(patient_manifest, patient_mean_primary):
    """Verify integrity metrics: zero NaNs, zero Infs, zero zero vectors, index alignment."""
    integrity = check_patient_embedding_integrity(patient_mean_primary, patient_manifest, expected_dim=1024)
    assert integrity["all_passed"] is True
    assert integrity["has_nan"] is False
    assert integrity["has_inf"] is False
    assert integrity["zero_vectors"] == 0
    assert integrity["indices_aligned"] is True
    assert integrity["dim_valid"] is True
    assert integrity["leakage_free"] is True


# 11. No Cross-Patient Image Mixing
def test_no_cross_patient_image_mixing(image_manifest, image_embeddings):
    """Verify that each patient embedding is calculated exclusively from that patient's images."""
    for pid in [1, 52, 98, 178]:
        p_imgs = image_manifest[image_manifest["patient_id"] == pid]
        usable_idxs = p_imgs[~p_imgs["image_id"].isin([
            "JP_HMCRD_P0178_20200913_6558_L.bmp",
            "JP_HMCRD_P0178_20200913_6558_R.bmp",
        ])]["embedding_index"].values

        p_emb, p_man = aggregate_patient_embeddings(
            image_embeddings, image_manifest, method="mean", exclude_duplicates=True
        )
        p_idx = p_man[p_man["patient_id"] == pid]["embedding_index"].iloc[0]
        expected_vec = np.mean(image_embeddings[usable_idxs], axis=0)
        np.testing.assert_allclose(p_emb[p_idx], expected_vec, atol=1e-6)


# 12. Bilateral Representation & Unilateral Handling
def test_bilateral_representation_and_unilateral_patient(image_manifest, image_embeddings):
    """Verify bilateral 2048-D representation and explicit handling of unilateral patient 144."""
    bilat_embs, p_man = aggregate_patient_embeddings(
        image_embeddings=image_embeddings,
        image_manifest_df=image_manifest,
        method="bilateral",
        exclude_duplicates=True,
    )
    assert bilat_embs.shape == (218, 2048)
    assert not np.isnan(bilat_embs).any()
    assert not np.isinf(bilat_embs).any()
    assert (np.linalg.norm(bilat_embs, axis=1) > 0).all()

    # Patient 144 (unilateral, right only)
    p144_idx = p_man[p_man["patient_id"] == 144]["embedding_index"].iloc[0]
    assert p_man.loc[p144_idx, "laterality"] == "right_only"
    assert not np.isnan(bilat_embs[p144_idx]).any()
    assert np.linalg.norm(bilat_embs[p144_idx]) > 0


# 13. Baseline Probes Execution
def test_baseline_probes_run(patient_manifest, patient_mean_primary):
    """Verify end-to-end execution of all patient baseline tasks."""
    res = run_all_patient_baselines(patient_mean_primary, patient_manifest, method_name="mean_primary")
    assert res["embedding_dim"] == 1024
    assert res["n_patients"] == 218
    assert "total_svdh_regression" in res["tasks"]
    assert "total_be_regression" in res["tasks"]
    assert "total_jsn_regression" in res["tasks"]
    assert "ra_classification" in res["tasks"]

    svdh_res = res["tasks"]["total_svdh_regression"]
    assert "train" in svdh_res["splits"]
    assert "val" in svdh_res["splits"]
    assert "test" in svdh_res["splits"]
    assert svdh_res["splits"]["val"]["mae"] > 0
    assert not np.isnan(svdh_res["splits"]["val"]["r2"])
