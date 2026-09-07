"""Unit tests for profiling cohort clusters and report generation."""
import json

import numpy as np
import pandas as pd

from data_loader import generate_synthetic_clinical_data
from profiling import (
    generate_human_readable_summary,
    profile_cohort_clusters,
    write_profiling_reports,
)


def test_profile_cohort_clusters():
    df = generate_synthetic_clinical_data(n_samples=50, seed=42)
    clusters = np.random.choice([1, 2, 3, 4], size=50)

    summaries = profile_cohort_clusters(df, clusters)
    assert isinstance(summaries, dict)
    assert len(summaries) <= 4

    for s in summaries.values():
        assert "cluster_id" in s
        assert "subgroup_label" in s
        assert "patient_count" in s
        assert "average_age" in s
        assert "average_das28" in s
        assert "rf_positive_percentage" in s
        assert "common_symptoms" in s
        assert "clinical_interpretation" in s
        assert s["patient_count"] > 0


def test_generate_human_readable_summary():
    df = generate_synthetic_clinical_data(n_samples=20, seed=42)
    clusters = np.array([1] * 10 + [2] * 10)
    summaries = profile_cohort_clusters(df, clusters)

    text_summary = generate_human_readable_summary(summaries)
    assert isinstance(text_summary, str)
    assert "Subtype 1:" in text_summary
    assert "Subtype 2:" in text_summary
    assert "Average Age:" in text_summary
    assert "Clinical Interpretation:" in text_summary


def test_write_profiling_reports(tmp_path):
    df = generate_synthetic_clinical_data(n_samples=20, seed=42)
    clusters = np.array([1] * 10 + [2] * 10)
    summaries = profile_cohort_clusters(df, clusters)

    json_path = tmp_path / "summary.json"
    csv_path = tmp_path / "profiles.csv"

    write_profiling_reports(summaries, str(json_path), str(csv_path))

    assert json_path.exists()
    assert csv_path.exists()

    with open(json_path, "r", encoding="utf-8") as f:
        loaded_json = json.load(f)
    assert len(loaded_json) == 2

    loaded_df = pd.read_csv(csv_path)
    assert len(loaded_df) == 2
    assert "subgroup_label" in loaded_df.columns
