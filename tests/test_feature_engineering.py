"""Unit tests for FeatureEngineer text parsing, keyword recognition, and edge cases."""
import pandas as pd

from feature_engineering import FeatureEngineer


def test_feature_engineer_keywords():
    df = pd.DataFrame({
        "patient_id": ["P001", "P002", "P003"],
        "comorbidities": ["Hypertension, Diabetes", "None", "Osteoporosis, Obesity, Depression"],
        "medication_history": ["Adalimumab + MTX", "Prednisone", "Sulfasalazine, Leflunomide"],
        "previous_treatments": ["Methotrexate", "None", "Etanercept, Infliximab"],
    })
    fe = FeatureEngineer()
    df_out = fe.fit_transform(df)

    # Check comorbidity flags
    assert df_out.loc[0, "comorb_hypertension"] == 1
    assert df_out.loc[0, "comorb_diabetes"] == 1
    assert df_out.loc[0, "comorb_osteoporosis"] == 0
    assert df_out.loc[1, "comorb_hypertension"] == 0
    assert df_out.loc[2, "comorb_osteoporosis"] == 1
    assert df_out.loc[2, "comorb_obesity"] == 1
    assert df_out.loc[2, "comorb_depression"] == 1

    # Check medication flags
    assert df_out.loc[0, "med_mtx"] == 1
    assert df_out.loc[0, "med_adalimumab"] == 1
    assert df_out.loc[1, "med_prednisone"] == 1
    assert df_out.loc[2, "med_sulfasalazine"] == 1
    assert df_out.loc[2, "med_leflunomide"] == 1

    # Check previous treatment experience flags
    assert df_out.loc[0, "prev_dmard_experience"] == 1
    assert df_out.loc[0, "prev_biologic_experience"] == 0
    assert df_out.loc[1, "prev_dmard_experience"] == 0
    assert df_out.loc[2, "prev_biologic_experience"] == 1


def test_feature_engineer_missing_and_empty_columns():
    fe = FeatureEngineer()

    # Empty DataFrame
    empty_df = pd.DataFrame()
    out = fe.fit_transform(empty_df)
    assert out.empty

    # DataFrame with missing text columns
    partial_df = pd.DataFrame({"age": [45, 60], "bmi": [24.0, 30.0]})
    out_partial = fe.fit_transform(partial_df)
    assert "age" in out_partial.columns
    assert "bmi" in out_partial.columns
    assert len(out_partial) == 2

    # DataFrame with NaN values in text fields
    nan_df = pd.DataFrame({
        "patient_id": ["P1"],
        "comorbidities": [None],
        "medication_history": [None],
        "previous_treatments": [None],
    })
    out_nan = fe.fit_transform(nan_df)
    assert out_nan.loc[0, "comorb_hypertension"] == 0
    assert out_nan.loc[0, "med_mtx"] == 0
    assert out_nan.loc[0, "prev_dmard_experience"] == 0
