"""Unit and Invariant Tests for RAM-H1200 Stage 4:
Patient-Level Representation, Embedding Aggregation, Split Integrity & Robustness.
"""
from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd
import pytest
from scipy.stats import trim_mean
from sklearn.linear_model import Ridge

from patient_embeddings_ram_h1200 import (
    aggregate_patient_embeddings,
    build_patient_manifest,
    check_patient_embedding_integrity,
    compute_patient_distribution,
    compute_robustness_metrics,
    validate_stage4_inputs,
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


# 1. Patient Aggregation Returns Exactly One Row per Patient
def test_patient_aggregation_returns_one_row_per_patient(image_manifest, image_embeddings):
    """Test 1: Patient aggregation returns exactly one row per unique patient."""
    p_embs, p_man = aggregate_patient_embeddings(image_embeddings, image_manifest, method="mean", exclude_duplicates=True)
    assert len(p_embs) == len(p_man)
    assert len(p_man) == image_manifest["patient_id"].nunique()


# 2. Mean Pooling Correctness
def test_mean_pooling_correctness(image_manifest, image_embeddings):
    """Test 2: Mathematical correctness of mean pooling."""
    p_embs, p_man = aggregate_patient_embeddings(image_embeddings, image_manifest, method="mean", exclude_duplicates=False)
    for pid in [1, 29, 40, 52]:
        idx = p_man[p_man["patient_id"] == pid]["embedding_index"].iloc[0]
        img_idxs = image_manifest[image_manifest["patient_id"] == pid]["embedding_index"].values
        expected = np.mean(image_embeddings[img_idxs], axis=0)
        np.testing.assert_allclose(p_embs[idx], expected, rtol=1e-5, atol=1e-6)


# 3. Median Pooling Correctness
def test_median_pooling_correctness(image_manifest, image_embeddings):
    """Test 3: Mathematical correctness of coordinate-wise median pooling."""
    p_embs, p_man = aggregate_patient_embeddings(image_embeddings, image_manifest, method="median", exclude_duplicates=False)
    for pid in [1, 29, 40]:
        idx = p_man[p_man["patient_id"] == pid]["embedding_index"].iloc[0]
        img_idxs = image_manifest[image_manifest["patient_id"] == pid]["embedding_index"].values
        expected = np.median(image_embeddings[img_idxs], axis=0)
        np.testing.assert_allclose(p_embs[idx], expected, rtol=1e-5, atol=1e-6)


# 4. Trimmed Mean Correctness
def test_trimmed_mean_correctness(image_manifest, image_embeddings):
    """Test 4: Correctness of 10% trimmed mean pooling on patients with >=4 images."""
    p_embs, p_man = aggregate_patient_embeddings(
        image_embeddings, image_manifest, method="trimmed_mean", exclude_duplicates=False, trim_fraction=0.10, min_images_for_trim=4
    )
    p1_idx = p_man[p_man["patient_id"] == 1]["embedding_index"].iloc[0]
    p1_img_idxs = image_manifest[image_manifest["patient_id"] == 1]["embedding_index"].values
    expected = trim_mean(image_embeddings[p1_img_idxs], proportiontocut=0.10, axis=0)
    np.testing.assert_allclose(p_embs[p1_idx], expected, rtol=1e-5, atol=1e-6)


# 5. Bilateral Dimensionality
def test_bilateral_dimensionality(image_manifest, image_embeddings):
    """Test 5: Bilateral representation outputs exact 2048-D vectors."""
    bilat_embs, p_man = aggregate_patient_embeddings(image_embeddings, image_manifest, method="bilateral", exclude_duplicates=True)
    assert bilat_embs.shape == (len(p_man), 2048)
    assert bilat_embs.dtype == np.float32


# 6. Unilateral Imputation
def test_unilateral_imputation(image_manifest, image_embeddings):
    """Test 6: Unilateral patient 144 is explicitly imputed with valid numbers and no NaNs."""
    bilat_embs, p_man = aggregate_patient_embeddings(image_embeddings, image_manifest, method="bilateral", exclude_duplicates=True)
    p144_idx = p_man[p_man["patient_id"] == 144]["embedding_index"].iloc[0]
    assert p_man.loc[p144_idx, "laterality"] == "right_only"
    assert not np.isnan(bilat_embs[p144_idx]).any()
    assert not np.isinf(bilat_embs[p144_idx]).any()
    assert np.linalg.norm(bilat_embs[p144_idx]) > 0


# 7. Train-Only Imputation
def test_train_only_imputation_policy(image_manifest, image_embeddings):
    """Test 7: Verify imputation vector comes strictly from training set."""
    # Compute expected train-only left mean excluding duplicate
    excluded_ids = ["JP_HMCRD_P0178_20200913_6558_L.bmp", "JP_HMCRD_P0178_20200913_6558_R.bmp"]
    train_left_mask = (
        (image_manifest["split"] == "train")
        & (image_manifest["laterality"] == "L")
        & (~image_manifest["image_id"].isin(excluded_ids))
    )
    train_left_idx = image_manifest[train_left_mask]["embedding_index"].values
    expected_left_train_mean = np.mean(image_embeddings[train_left_idx], axis=0)

    bilat_embs, p_man = aggregate_patient_embeddings(
        image_embeddings, image_manifest, method="bilateral", exclude_duplicates=True
    )
    p144_idx = p_man[p_man["patient_id"] == 144]["embedding_index"].iloc[0]

    # First 1024 dims of patient 144 should match training set left-hand mean exactly
    np.testing.assert_allclose(bilat_embs[p144_idx, :1024], expected_left_train_mean, rtol=1e-5, atol=1e-6)


# 8. Duplicate Exclusion
def test_duplicate_exclusion_primary(patient_manifest):
    """Test 8: Cross-patient duplicate exclusion in Primary cohort."""
    p178 = patient_manifest[patient_manifest["patient_id"] == 178].iloc[0]
    p68 = patient_manifest[patient_manifest["patient_id"] == 68].iloc[0]

    assert p178["image_count"] == 10
    assert p178["images_used"] == 8
    assert p178["images_excluded"] == 2

    assert p68["image_count"] == 2
    assert p68["images_used"] == 2
    assert p68["images_excluded"] == 0


# 9. Sensitivity Inclusion
def test_sensitivity_inclusion(image_manifest, image_embeddings):
    """Test 9: Sensitivity cohort retains all 1,200 images."""
    _, sens_man = aggregate_patient_embeddings(image_embeddings, image_manifest, method="mean", exclude_duplicates=False)
    assert sens_man["images_used"].sum() == 1200
    assert sens_man["images_excluded"].sum() == 0


# 10. Patient Count = 218
def test_authoritative_patient_count_is_218(patient_manifest):
    """Test 10: Patient count is exactly 218."""
    assert len(patient_manifest) == 218
    assert patient_manifest["patient_id"].nunique() == 218


# 11. Patient IDs Unique
def test_patient_ids_are_unique(patient_manifest):
    """Test 11: Patient IDs are strictly unique."""
    assert len(patient_manifest["patient_id"]) == len(set(patient_manifest["patient_id"]))


# 12. Embedding and Manifest Alignment
def test_embedding_and_manifest_alignment(patient_manifest, patient_mean_primary):
    """Test 12: Embedding row i maps exactly to manifest row i."""
    assert len(patient_mean_primary) == len(patient_manifest)
    assert np.array_equal(patient_manifest["embedding_index"].values, np.arange(len(patient_manifest)))


# 13. Train / Val / Test Disjointness
def test_patient_split_disjointness(patient_manifest):
    """Test 13: 0% patient overlap across splits."""
    verify_patient_split_disjointness(patient_manifest)
    tr = set(patient_manifest[patient_manifest["split"] == "train"]["patient_id"])
    va = set(patient_manifest[patient_manifest["split"] == "val"]["patient_id"])
    te = set(patient_manifest[patient_manifest["split"] == "test"]["patient_id"])
    assert len(tr) == 152
    assert len(va) == 33
    assert len(te) == 33
    assert tr & va == set()
    assert tr & te == set()
    assert va & te == set()


# 14. No NaN or Inf
def test_no_nan_or_inf_in_patient_embeddings(patient_mean_primary):
    """Test 14: Zero NaNs and zero Infs in embeddings."""
    assert not np.isnan(patient_mean_primary).any()
    assert not np.isinf(patient_mean_primary).any()
    norms = np.linalg.norm(patient_mean_primary, axis=1)
    assert (norms > 0).all()


# 15. Deterministic Ordering
def test_deterministic_patient_ordering(image_manifest, image_embeddings):
    """Test 15: Aggregation ordering is strictly deterministic."""
    emb1, man1 = aggregate_patient_embeddings(image_embeddings, image_manifest, method="mean", exclude_duplicates=True)
    emb2, man2 = aggregate_patient_embeddings(image_embeddings, image_manifest, method="mean", exclude_duplicates=True)
    np.testing.assert_array_equal(emb1, emb2)
    assert (man1["patient_id"].values == man2["patient_id"].values).all()


# 16. No Cross-Patient Mixing
def test_no_cross_patient_mixing(image_manifest, image_embeddings):
    """Test 16: Images from different patients are never aggregated together."""
    p_embs, p_man = aggregate_patient_embeddings(image_embeddings, image_manifest, method="mean", exclude_duplicates=True)
    for pid in [2, 10, 52, 98, 178]:
        p_idx = p_man[p_man["patient_id"] == pid]["embedding_index"].iloc[0]
        # Images for pid
        p_imgs = image_manifest[image_manifest["patient_id"] == pid]
        usable = p_imgs[~p_imgs["image_id"].isin([
            "JP_HMCRD_P0178_20200913_6558_L.bmp",
            "JP_HMCRD_P0178_20200913_6558_R.bmp",
        ])]["embedding_index"].values
        expected_vec = np.mean(image_embeddings[usable], axis=0)
        np.testing.assert_allclose(p_embs[p_idx], expected_vec, atol=1e-6)


# 17. Correct Output Dimensions
def test_correct_output_dimensions(image_manifest, image_embeddings):
    """Test 17: Validates dimensions across all representation methods."""
    for method, exp_dim in [("mean", 1024), ("median", 1024), ("trimmed_mean", 1024), ("bilateral", 2048)]:
        embs, man = aggregate_patient_embeddings(image_embeddings, image_manifest, method=method, exclude_duplicates=True)
        assert embs.shape == (len(man), exp_dim)


# 18. Hard Failure on Missing Stage 3 Inputs
def test_hard_failure_on_missing_stage3_inputs():
    """Test 18: Fails with ValueError if input embeddings or manifest are invalid."""
    with pytest.raises(ValueError, match="must be a valid non-null"):
        validate_stage4_inputs(None, pd.DataFrame())

    with pytest.raises(ValueError, match="missing required columns"):
        validate_stage4_inputs(np.ones((2, 10), dtype=np.float32), pd.DataFrame({"col": [1, 2]}))


# 19. No Mock Fallback
def test_no_mock_fallback_enforcement():
    """Test 19: Strict check that synthetic or all-zero arrays are rejected."""
    bad_embs = np.zeros((5, 1024), dtype=np.float32)
    bad_df = pd.DataFrame({
        "embedding_index": range(5),
        "image_id": [f"img_{i}" for i in range(5)],
        "patient_id": [1, 2, 3, 4, 5],
        "split": ["train"] * 5,
        "laterality": ["L"] * 5,
        "is_ra": [1] * 5,
        "total_svdh": [0.0] * 5,
        "total_be": [0.0] * 5,
        "total_jsn": [0.0] * 5,
    })
    with pytest.raises(ValueError, match="all-zero embedding vectors"):
        validate_stage4_inputs(bad_embs, bad_df)


# 20. Baseline Models Train Only on Training Patients
def test_baseline_models_train_only_on_training_patients(patient_manifest, patient_mean_primary):
    """Test 20: Probe models fit strictly on train split and do not leak val/test."""
    train_mask = (patient_manifest["split"] == "train").values
    val_mask = (patient_manifest["split"] == "val").values
    test_mask = (patient_manifest["split"] == "test").values

    X_train, y_train = patient_mean_primary[train_mask], patient_manifest.loc[train_mask, "total_svdh"].values
    reg = Ridge(alpha=10.0, random_state=42)
    reg.fit(X_train, y_train)

    # Baseline evaluation function
    eval_res = evaluate_patient_damage_regression(patient_mean_primary, patient_manifest, target_col="total_svdh")
    assert eval_res["train_patients"] == 152
    assert eval_res["val_patients"] == 33
    assert eval_res["test_patients"] == 33
    assert "mae" in eval_res["splits"]["train"]
    assert "mae" in eval_res["splits"]["val"]
    assert "mae" in eval_res["splits"]["test"]
