"""Unit tests for the data loader and clinical synthetic cohort generator."""

import os
import pandas as pd
from data_loader import generate_synthetic_clinical_data, load_patient_data


def test_generate_synthetic_clinical_data():
    """Verify size, columns, and IDs of generated synthetic clinical data."""
    df = generate_synthetic_clinical_data(n_samples=50, seed=42)
    
    assert len(df) == 50
    assert "patient_id" in df.columns
    assert "age" in df.columns
    assert "das28" in df.columns
    assert "esr" in df.columns
    assert "rf_positive" in df.columns
    
    # Verify patient naming format
    assert df.iloc[0]["patient_id"] == "patient_00001"
    assert df.iloc[-1]["patient_id"] == "patient_00050"


def test_load_patient_data_fallback(tmp_path):
    """Verify that load_patient_data generates fallback dataset if file doesn't exist."""
    test_file = tmp_path / "patients.csv"
    assert not test_file.exists()
    
    df = load_patient_data(str(test_file), generate_fallback=True, fallback_size=10, seed=42)
    
    assert test_file.exists()
    assert len(df) == 10
