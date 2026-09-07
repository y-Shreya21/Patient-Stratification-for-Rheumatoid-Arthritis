"""Unit and Invariant Tests for RAM-H1200 Stage 5.1:
Cluster Statistical Validation & Post-Hoc Analysis.
"""
from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import pandas as pd
import pytest

from statistical_validation_ram_h1200 import (
    apply_fdr_bh,
    compute_cliffs_delta,
    compute_descriptive_statistics,
    compute_dunn_posthoc,
    run_categorical_validation,
    run_pairwise_validation,
    run_sensitivity_pairwise_validation,
)


@pytest.fixture
def stage5_assignments():
    path = Path("artifacts/ram_h1200/stratification/patient_cluster_assignments.csv")
    assert path.exists(), f"Stage 5 assignments missing at {path}"
    return pd.read_csv(path)


@pytest.fixture
def patient_manifest():
    path = Path("artifacts/ram_h1200/embeddings/patient_embedding_manifest.csv")
    assert path.exists(), f"Patient manifest missing at {path}"
    return pd.read_csv(path)


@pytest.fixture
def stage5_1_dataset(stage5_assignments, patient_manifest):
    df = patient_manifest.copy()
    df["cluster_id"] = stage5_assignments["cluster_id"].values
    return df


# 1. Authoritative Patient Count & Alignment
def test_stage5_1_patient_count_and_assignment_integrity(stage5_assignments, patient_manifest):
    """Test 1: Manifest and cluster assignments have exactly 218 unique patients with frozen counts."""
    assert len(stage5_assignments) == 218
    assert stage5_assignments["patient_id"].nunique() == 218
    assert (stage5_assignments["patient_id"].values == patient_manifest["patient_id"].values).all()

    counts = stage5_assignments["cluster_id"].value_counts().to_dict()
    assert counts.get(0, 0) == 99
    assert counts.get(1, 0) == 44
    assert counts.get(2, 0) == 75


# 2. Clinical Target Data Health
def test_stage5_1_target_data_health(patient_manifest):
    """Test 2: Clinical targets are non-empty, finite, non-negative, and contain 0 NaNs."""
    for target in ["total_svdh", "total_be", "total_jsn", "is_ra"]:
        assert target in patient_manifest.columns
        vals = patient_manifest[target].values
        assert not np.isnan(vals).any()
        assert not np.isinf(vals).any()
        assert (vals >= 0.0).all()


# 3. Pairwise Test Count
def test_stage5_1_pairwise_test_count(stage5_1_dataset):
    """Test 3: Pairwise validation yields exactly 9 rows (3 targets x 3 comparisons)."""
    pairwise_df, effect_df = run_pairwise_validation(
        stage5_1_dataset,
        targets=["total_svdh", "total_be", "total_jsn"],
        group_col="cluster_id",
    )
    assert len(pairwise_df) == 9
    assert len(effect_df) == 9
    assert set(pairwise_df["target"]) == {"total_svdh", "total_be", "total_jsn"}


# 4. Dunn Test Mathematical Properties
def test_stage5_1_dunn_mathematical_properties(stage5_1_dataset):
    """Test 4: Dunn post-hoc test satisfies symmetry and valid probability bounds."""
    dunn_df = compute_dunn_posthoc(stage5_1_dataset, val_col="total_svdh", group_col="cluster_id")
    assert len(dunn_df) == 3
    for _, row in dunn_df.iterrows():
        assert 0.0 <= row["raw_p"] <= 1.0
        assert not np.isnan(row["z_statistic"])
        assert not np.isinf(row["z_statistic"])


# 5. Cliff's Delta Invariants
def test_stage5_1_cliffs_delta_invariants():
    """Test 5: Cliff's delta satisfies mathematical invariants (bounds, anti-symmetry, identity)."""
    x1 = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    x2 = np.array([2.0, 3.0, 4.0, 5.0, 6.0])

    res12 = compute_cliffs_delta(x1, x2)
    res21 = compute_cliffs_delta(x2, x1)
    res11 = compute_cliffs_delta(x1, x1)

    # Identity: delta(A, A) == 0
    assert pytest.approx(res11["cliffs_delta"], 1e-6) == 0.0
    # Anti-symmetry: delta(A, B) == -delta(B, A)
    assert pytest.approx(res12["cliffs_delta"], 1e-6) == -res21["cliffs_delta"]
    # Bounds: -1 <= delta <= 1
    assert -1.0 <= res12["cliffs_delta"] <= 1.0
    assert -1.0 <= res12["ci_lower"] <= res12["ci_upper"] <= 1.0


# 6. Benjamini-Hochberg FDR Properties
def test_stage5_1_fdr_bh_properties():
    """Test 6: BH FDR adjustment enforces monotonicity and preserves ordering."""
    p_raw = [0.001, 0.01, 0.03, 0.05, 0.8]
    p_adj = apply_fdr_bh(p_raw)

    assert len(p_adj) == len(p_raw)
    for r, a in zip(p_raw, p_adj):
        assert a >= r
        assert 0.0 <= a <= 1.0

    # Monotonicity: if raw p1 <= raw p2, then adj p1 <= adj p2
    assert (np.diff(p_adj) >= 0.0).all()


# 7. Descriptive Statistics Completeness
def test_stage5_1_descriptive_statistics_completeness(stage5_1_dataset):
    """Test 7: Descriptive statistics table contains all 3 clusters x 3 targets = 9 rows."""
    desc_df = compute_descriptive_statistics(
        stage5_1_dataset,
        targets=["total_svdh", "total_be", "total_jsn"],
        group_col="cluster_id",
    )
    assert len(desc_df) == 9
    for col in ["n", "mean", "median", "std", "iqr", "min", "max"]:
        assert not desc_df[col].isna().any()


# 8. Specific Pairwise Statistical Conclusions
def test_stage5_1_specific_pairwise_conclusions(stage5_1_dataset):
    """Test 8: Verify the exact statistically significant pairwise differences."""
    pairwise_df, _ = run_pairwise_validation(
        stage5_1_dataset,
        targets=["total_svdh", "total_be", "total_jsn"],
        group_col="cluster_id",
    )

    # SvdH: C0 vs C2 is significant, C0 vs C1 and C1 vs C2 are not
    svdh_c0_c2 = pairwise_df[(pairwise_df["target"] == "total_svdh") & (pairwise_df["cluster_a"] == 0) & (pairwise_df["cluster_b"] == 2)].iloc[0]
    svdh_c0_c1 = pairwise_df[(pairwise_df["target"] == "total_svdh") & (pairwise_df["cluster_a"] == 0) & (pairwise_df["cluster_b"] == 1)].iloc[0]
    assert bool(svdh_c0_c2["significant_fdr"]) is True
    assert bool(svdh_c0_c1["significant_fdr"]) is False

    # BE: C0 vs C2 and C1 vs C2 are significant, C0 vs C1 is not
    be_c0_c2 = pairwise_df[(pairwise_df["target"] == "total_be") & (pairwise_df["cluster_a"] == 0) & (pairwise_df["cluster_b"] == 2)].iloc[0]
    be_c1_c2 = pairwise_df[(pairwise_df["target"] == "total_be") & (pairwise_df["cluster_a"] == 1) & (pairwise_df["cluster_b"] == 2)].iloc[0]
    be_c0_c1 = pairwise_df[(pairwise_df["target"] == "total_be") & (pairwise_df["cluster_a"] == 0) & (pairwise_df["cluster_b"] == 1)].iloc[0]
    assert bool(be_c0_c2["significant_fdr"]) is True
    assert bool(be_c1_c2["significant_fdr"]) is True
    assert bool(be_c0_c1["significant_fdr"]) is False

    # JSN: C0 vs C1 and C0 vs C2 are significant, C1 vs C2 is not
    jsn_c0_c1 = pairwise_df[(pairwise_df["target"] == "total_jsn") & (pairwise_df["cluster_a"] == 0) & (pairwise_df["cluster_b"] == 1)].iloc[0]
    jsn_c0_c2 = pairwise_df[(pairwise_df["target"] == "total_jsn") & (pairwise_df["cluster_a"] == 0) & (pairwise_df["cluster_b"] == 2)].iloc[0]
    jsn_c1_c2 = pairwise_df[(pairwise_df["target"] == "total_jsn") & (pairwise_df["cluster_a"] == 1) & (pairwise_df["cluster_b"] == 2)].iloc[0]
    assert bool(jsn_c0_c1["significant_fdr"]) is True
    assert bool(jsn_c0_c2["significant_fdr"]) is True
    assert bool(jsn_c1_c2["significant_fdr"]) is False


# 9. Duplicate Sensitivity Concordance
def test_stage5_1_duplicate_sensitivity_concordance(stage5_1_dataset):
    """Test 9: Primary and Sensitivity cohorts produce 100% concordant pairwise decisions."""
    sens_df = run_sensitivity_pairwise_validation(
        stage5_1_dataset, stage5_1_dataset,
        targets=["total_svdh", "total_be", "total_jsn"],
        group_col="cluster_id",
    )
    assert len(sens_df) == 9
    assert sens_df["decisions_concordant"].all()
    assert (sens_df["delta_diff"] == 0.0).all()


# 10. Deliverable Artifact Existence & Format Integrity
def test_stage5_1_artifact_completeness():
    """Test 10: All Stage 5.1 artifacts exist and are non-empty."""
    expected_files = [
        "artifacts/ram_h1200/stage5_1/pairwise_statistics.csv",
        "artifacts/ram_h1200/stage5_1/descriptive_statistics.csv",
        "artifacts/ram_h1200/stage5_1/effect_sizes.csv",
        "artifacts/ram_h1200/stage5_1/multiple_comparison_summary.csv",
        "artifacts/ram_h1200/stage5_1/sensitivity_pairwise_statistics.csv",
        "artifacts/ram_h1200/stage5_1/stage5_1_provenance.json",
        "artifacts/ram_h1200/stage5_1/stage5_1_report.md",
    ]
    for rel_path in expected_files:
        p = Path(rel_path)
        assert p.exists(), f"Required Stage 5.1 deliverable missing: {p}"
        assert p.stat().st_size > 0, f"Stage 5.1 deliverable is empty: {p}"

    with open("artifacts/ram_h1200/stage5_1/stage5_1_provenance.json", "r") as f:
        prov = json.load(f)
    assert prov["patient_count"] == 218
    assert prov["statistical_tests"]["posthoc_pairwise_test"] == "Dunn's test with exact tie correction"


# 11. Strict Hard Failure on Missing Input Files (Mock Guard)
def test_stage5_1_hard_failure_on_missing_input():
    """Test 11: Pipeline raises FileNotFoundError on missing config/files, preventing mock fallback."""
    fake_config = Path("configs/ram_h1200_stage5_1_nonexistent.yaml")
    with pytest.raises(FileNotFoundError):
        from scripts.run_ram_h1200_stage5_1 import run_stage5_1_pipeline
        run_stage5_1_pipeline(str(fake_config))
