"""Unit and Invariant Tests for RAM-H1200 Stage 5:
Patient Stratification & Unsupervised Structure Discovery.
"""
from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score

from clustering_ram_h1200 import (
    HierarchicalClusterer,
    KMeansClusterer,
    fit_predict_clusters,
)
from cluster_evaluation_ram_h1200 import (
    compute_clustering_stability,
    compute_internal_cluster_metrics,
    evaluate_candidate_k_grid,
)
from patient_stratification_ram_h1200 import (
    assert_no_target_leakage,
    fdr_correction,
    fit_train_only_preprocessors,
    profile_clusters_clinically,
    transform_features,
)


@pytest.fixture
def stage4_patient_manifest():
    path = Path("artifacts/ram_h1200/embeddings/patient_embedding_manifest.csv")
    assert path.exists(), f"Patient manifest missing at {path}"
    return pd.read_csv(path)


@pytest.fixture
def stage4_mean_primary():
    path = Path("artifacts/ram_h1200/embeddings/patient_embeddings_mean_primary.npy")
    assert path.exists(), f"Patient mean primary embeddings missing at {path}"
    return np.load(path)


@pytest.fixture
def stage4_mean_sensitivity():
    path = Path("artifacts/ram_h1200/embeddings/patient_embeddings_mean_sensitivity.npy")
    assert path.exists(), f"Patient mean sensitivity embeddings missing at {path}"
    return np.load(path)


@pytest.fixture
def stage5_assignments():
    path = Path("artifacts/ram_h1200/stratification/patient_cluster_assignments.csv")
    assert path.exists(), f"Stage 5 assignments missing at {path}"
    return pd.read_csv(path)


# 1. Authoritative Patient Count & Alignment
def test_stage5_patient_count_and_alignment(stage4_patient_manifest, stage4_mean_primary, stage5_assignments):
    """Test 1: Manifest, embeddings, and cluster assignments have exactly 218 unique patients."""
    assert len(stage4_patient_manifest) == 218
    assert stage4_patient_manifest["patient_id"].nunique() == 218
    assert stage4_mean_primary.shape == (218, 1024)
    assert len(stage5_assignments) == 218
    assert stage5_assignments["patient_id"].nunique() == 218
    assert (stage4_patient_manifest["patient_id"] == stage5_assignments["patient_id"]).all()


# 2. Embedding Numeric Health
def test_stage5_embedding_health(stage4_mean_primary):
    """Test 2: Patient embeddings contain 0 NaNs, 0 Infs, and 0 zero-vectors."""
    assert not np.isnan(stage4_mean_primary).any()
    assert not np.isinf(stage4_mean_primary).any()
    norms = np.linalg.norm(stage4_mean_primary, axis=1)
    assert (norms > 1e-6).all()


# 3. Patient Split Preservation
def test_stage5_split_preservation(stage5_assignments):
    """Test 3: Train/Val/Test splits are strictly preserved (152/33/33) with 0% leakage."""
    split_counts = stage5_assignments["split"].value_counts().to_dict()
    assert split_counts.get("train", 0) == 152
    assert split_counts.get("val", 0) == 33
    assert split_counts.get("test", 0) == 33

    train_pts = set(stage5_assignments[stage5_assignments["split"] == "train"]["patient_id"])
    val_pts = set(stage5_assignments[stage5_assignments["split"] == "val"]["patient_id"])
    test_pts = set(stage5_assignments[stage5_assignments["split"] == "test"]["patient_id"])
    assert len(train_pts.intersection(val_pts)) == 0
    assert len(train_pts.intersection(test_pts)) == 0
    assert len(val_pts.intersection(test_pts)) == 0


# 4. Zero Target Leakage Guard
def test_stage5_target_leakage_guard(stage4_mean_primary, stage4_patient_manifest):
    """Test 4: Clinical targets are strictly excluded from clustering feature matrix."""
    # Valid feature matrix passes
    assert_no_target_leakage(stage4_mean_primary, stage4_patient_manifest)

    # Contaminated feature test: inject target column into feature matrix
    contaminated_matrix = stage4_mean_primary.copy()
    contaminated_matrix[:, 0] = stage4_patient_manifest["total_svdh"].to_numpy(dtype=np.float32)
    with pytest.raises(ValueError, match="CRITICAL TARGET LEAKAGE"):
        assert_no_target_leakage(contaminated_matrix, stage4_patient_manifest)


# 5. Train-Only Preprocessing Isolation
def test_stage5_train_only_preprocessing_isolation(stage4_mean_primary, stage4_patient_manifest):
    """Test 5: Preprocessing parameters (StandardScaler & PCA) are fitted strictly on train split."""
    train_mask = (stage4_patient_manifest["split"] == "train").values
    X_train = stage4_mean_primary[train_mask]
    assert len(X_train) == 152

    scaler, pca = fit_train_only_preprocessors(X_train, n_components=20, random_state=42)
    # Check that scaler mean equals mean of training slice
    np.testing.assert_allclose(scaler.mean_, np.mean(X_train, axis=0), rtol=1e-5)

    # Check transformed shape
    X_pca_all = transform_features(stage4_mean_primary, scaler, pca)
    assert X_pca_all.shape == (218, 20)
    assert not np.isnan(X_pca_all).any()


# 6. Clustering Compatibility Constraints
def test_stage5_clustering_compatibility():
    """Test 6: Agglomerative clustering rejects invalid linkage/metric combinations."""
    X_dummy = np.random.RandomState(42).randn(20, 5)
    # Ward linkage requires euclidean distance
    with pytest.raises(ValueError, match="Ward linkage requires Euclidean distance"):
        HierarchicalClusterer(n_clusters=2, linkage="ward", metric="cosine").fit_predict(X_dummy)

    # Valid Ward with Euclidean succeeds
    ward = HierarchicalClusterer(n_clusters=2, linkage="ward", metric="euclidean")
    labels = ward.fit_predict(X_dummy)
    assert len(labels) == 20
    assert len(np.unique(labels)) == 2


# 7. Candidate Grid Evaluation & Metrics
def test_stage5_candidate_grid_and_metrics(stage4_mean_primary, stage4_patient_manifest):
    """Test 7: Candidate grid evaluation runs across k=2..4 and produces valid internal metrics."""
    train_mask = (stage4_patient_manifest["split"] == "train").values
    X_train = stage4_mean_primary[train_mask]
    scaler, pca = fit_train_only_preprocessors(X_train, n_components=20, random_state=42)
    X_pca = transform_features(stage4_mean_primary, scaler, pca)

    df_results = evaluate_candidate_k_grid(
        X_pca,
        candidate_k_range=[2, 3, 4],
        methods=[
            {"name": "hierarchical_ward", "metric": "euclidean"},
            {"name": "kmeans", "metric": "euclidean"},
        ],
        n_bootstrap=5,
        random_state=42,
    )
    assert len(df_results) == 6
    assert set(df_results["k"]) == {2, 3, 4}
    for col in ["silhouette", "davies_bouldin", "calinski_harabasz", "mean_bootstrap_ari"]:
        assert not df_results[col].isna().any()
        assert not np.isinf(df_results[col]).any()


# 8. Bootstrap Stability Permutation Invariance
def test_stage5_bootstrap_permutation_invariance():
    """Test 8: ARI and NMI calculations are invariant to arbitrary cluster label permutations."""
    y_true = np.array([0, 0, 1, 1, 2, 2, 0, 1, 2])
    # Permute cluster labels: 0 -> 2, 1 -> 0, 2 -> 1
    y_perm = np.array([2, 2, 0, 0, 1, 1, 2, 0, 1])

    ari = adjusted_rand_score(y_true, y_perm)
    nmi = normalized_mutual_info_score(y_true, y_perm)
    assert pytest.approx(ari, 1e-6) == 1.0
    assert pytest.approx(nmi, 1e-6) == 1.0


# 9. Post-Hoc Clinical Profiling & Benjamini-Hochberg FDR
def test_stage5_clinical_profiling_and_fdr(stage4_patient_manifest, stage4_mean_primary, stage5_assignments):
    """Test 9: Clinical profiling executes valid statistical tests and Benjamini-Hochberg FDR correction."""
    profile_df, test_results = profile_clusters_clinically(
        stage4_patient_manifest,
        stage5_assignments["cluster_id"].values,
        embedding_matrix=stage4_mean_primary,
    )
    assert len(profile_df) == 3  # k=3 clusters
    assert "total_svdh" in test_results
    assert "total_be" in test_results
    assert "total_jsn" in test_results
    assert "is_ra" in test_results

    # Verify FDR p-values are valid probabilities
    for var, res in test_results.items():
        assert 0.0 <= res["fdr_p"] <= 1.0
        assert 0.0 <= res["raw_p"] <= 1.0

    # Total SvdH, BE, JSN must show statistically significant differentiation across clusters
    assert test_results["total_svdh"]["fdr_p"] < 0.05
    assert test_results["total_svdh"]["significant_fdr"] is True
    assert test_results["total_be"]["fdr_p"] < 0.05
    assert test_results["total_be"]["significant_fdr"] is True


# 10. Representation Sensitivity
def test_stage5_representation_sensitivity():
    """Test 10: Sensitivity across Mean, Median, Trimmed, and Bilateral patient representations."""
    rep_csv_path = Path("artifacts/ram_h1200/sensitivity/representation_sensitivity.csv")
    assert rep_csv_path.exists()
    df_rep = pd.read_csv(rep_csv_path)
    assert len(df_rep) == 4

    # Primary vs Primary must be exact 1.0
    prim_row = df_rep[df_rep["comparison_representation"] == "mean_primary"].iloc[0]
    assert pytest.approx(prim_row["ari_vs_primary"], 1e-6) == 1.0
    assert pytest.approx(prim_row["nmi_vs_primary"], 1e-6) == 1.0

    # All representations must maintain substantial agreement (ARI > 0.5)
    for _, row in df_rep.iterrows():
        assert row["ari_vs_primary"] > 0.5
        assert row["nmi_vs_primary"] > 0.5


# 11. Duplicate Sensitivity Analysis
def test_stage5_duplicate_sensitivity():
    """Test 11: Cluster stability is robust between primary (1198 images) and sensitivity (1200 images)."""
    dup_csv_path = Path("artifacts/ram_h1200/sensitivity/duplicate_sensitivity.csv")
    assert dup_csv_path.exists()
    df_dup = pd.read_csv(dup_csv_path)
    assert len(df_dup) == 1
    row = df_dup.iloc[0]
    assert row["adjusted_rand_index"] >= 0.95
    assert row["total_patients_reassigned"] == 0


# 12. Deliverable Artifact Existence and Format Integrity
def test_stage5_artifact_completeness():
    """Test 12: All Stage 5 CSVs, JSONs, figures, provenance, and report exist and are non-empty."""
    expected_files = [
        "artifacts/ram_h1200/stratification/patient_cluster_assignments.csv",
        "artifacts/ram_h1200/stratification/cluster_profiles.csv",
        "artifacts/ram_h1200/stratification/cluster_metrics.csv",
        "artifacts/ram_h1200/stratification/cluster_stability.csv",
        "artifacts/ram_h1200/stratification/cluster_selection.csv",
        "artifacts/ram_h1200/preprocessing/pca_summary.csv",
        "artifacts/ram_h1200/preprocessing/preprocessing_summary.json",
        "artifacts/ram_h1200/sensitivity/clustering_sensitivity.csv",
        "artifacts/ram_h1200/sensitivity/duplicate_sensitivity.csv",
        "artifacts/ram_h1200/sensitivity/representation_sensitivity.csv",
        "artifacts/ram_h1200/visualizations/pca_clusters.png",
        "artifacts/ram_h1200/visualizations/cluster_sizes.png",
        "artifacts/ram_h1200/visualizations/silhouette.png",
        "artifacts/ram_h1200/visualizations/cluster_profiles.png",
        "artifacts/ram_h1200/visualizations/dendrogram.png",
        "artifacts/ram_h1200/stage5_provenance.json",
        "artifacts/ram_h1200/stage5_report.md",
    ]
    for rel_path in expected_files:
        p = Path(rel_path)
        assert p.exists(), f"Required Stage 5 deliverable missing: {p}"
        assert p.stat().st_size > 0, f"Stage 5 file is empty: {p}"

    # Verify provenance JSON structure
    with open("artifacts/ram_h1200/stage5_provenance.json", "r") as f:
        prov = json.load(f)
    assert prov["stage"] == "Stage 5 — Patient Stratification & Unsupervised Structure Discovery"
    assert prov["patient_count"] == 218
    assert "Agglomerative Hierarchical" in prov["stratification_model"]["algorithm"] or prov["stratification_model"]["algorithm"] == "hierarchical_ward"
    assert prov["stratification_model"]["selected_k"] == 3


# 13. Strict Hard Failure on Missing Input Files (Mock Guard)
def test_stage5_hard_failure_on_missing_input():
    """Test 13: Pipeline raises FileNotFoundError on missing input file, preventing mock fallback."""
    fake_config = Path("configs/ram_h1200_nonexistent.yaml")
    with pytest.raises(FileNotFoundError):
        from scripts.run_ram_h1200_stage5 import run_stage5_pipeline
        run_stage5_pipeline(str(fake_config))
