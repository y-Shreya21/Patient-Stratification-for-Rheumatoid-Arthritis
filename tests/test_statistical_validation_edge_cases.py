"""Unit tests for edge cases in Stage 5.1 statistical validation routines."""
import numpy as np
import pandas as pd
import pytest

from statistical_validation_ram_h1200 import (
    apply_fdr_bh,
    compute_cliffs_delta,
    compute_descriptive_statistics,
    compute_dunn_posthoc,
    run_categorical_validation,
)


def test_cliffs_delta_identical_distributions():
    x1 = [1.0, 2.0, 3.0, 4.0, 5.0]
    x2 = [1.0, 2.0, 3.0, 4.0, 5.0]
    res = compute_cliffs_delta(x1, x2)
    assert res["cliffs_delta"] == 0.0
    assert res["magnitude"] == "negligible"


def test_cliffs_delta_complete_separation():
    x1 = [10.0, 11.0, 12.0]
    x2 = [1.0, 2.0, 3.0]
    res = compute_cliffs_delta(x1, x2)
    assert res["cliffs_delta"] == 1.0
    assert res["magnitude"] == "large"

    res_inv = compute_cliffs_delta(x2, x1)
    assert res_inv["cliffs_delta"] == -1.0
    assert res_inv["magnitude"] == "large"


def test_cliffs_delta_empty_raises():
    with pytest.raises(ValueError, match="empty sample"):
        compute_cliffs_delta([], [1.0, 2.0])


def test_fdr_bh_monotonicity_and_bounds():
    # Empty array
    assert len(apply_fdr_bh([])) == 0

    # Single p-value
    single_p = apply_fdr_bh([0.03])
    assert len(single_p) == 1
    assert single_p[0] == pytest.approx(0.03)

    # Standard array
    raw_p = [0.001, 0.01, 0.04, 0.05, 0.80]
    adj_p = apply_fdr_bh(raw_p)
    assert len(adj_p) == len(raw_p)
    assert (adj_p >= np.array(raw_p)).all()
    assert (adj_p <= 1.0).all()
    assert (adj_p >= 0.0).all()

    # Monotonicity preservation
    sorted_raw = sorted(raw_p)
    sorted_adj = apply_fdr_bh(sorted_raw)
    assert all(sorted_adj[i] <= sorted_adj[i + 1] for i in range(len(sorted_adj) - 1))


def test_dunn_posthoc_all_tied_values():
    df = pd.DataFrame({
        "cluster_id": [0, 0, 0, 1, 1, 1, 2, 2, 2],
        "score": [5.0, 5.0, 5.0, 5.0, 5.0, 5.0, 5.0, 5.0, 5.0],
    })
    dunn_res = compute_dunn_posthoc(df, "score", group_col="cluster_id")
    assert len(dunn_res) == 3  # (0 vs 1, 0 vs 2, 1 vs 2)
    assert (dunn_res["z_statistic"] == 0.0).all()
    assert (dunn_res["raw_p"] == 1.0).all()


def test_descriptive_statistics_edge_cases():
    df = pd.DataFrame({
        "cluster_id": [0, 1],
        "total_svdh": [10.0, 20.0],
    })
    desc = compute_descriptive_statistics(df, ["total_svdh"], group_col="cluster_id")
    assert len(desc) == 2
    assert (desc["n"] == 1).all()
    assert (desc["std"] == 0.0).all()


def test_categorical_validation_chi2():
    df = pd.DataFrame({
        "cluster_id": [0, 0, 1, 1, 2, 2],
        "is_ra": [1, 1, 0, 0, 1, 0],
    })
    cat_res = run_categorical_validation(df, target_col="is_ra", group_col="cluster_id")
    assert "chi2_statistic" in cat_res
    assert "degrees_of_freedom" in cat_res
    assert "contingency_table" in cat_res
    assert cat_res["degrees_of_freedom"] == 2
