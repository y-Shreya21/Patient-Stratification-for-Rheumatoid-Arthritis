"""Unit tests for the patient cluster explainability module."""

import pandas as pd

from explainability import explain_patient_assignment


def test_explain_patient_assignment():
    """Verify that explainability logic successfully constructs patient-level rationales."""
    df_raw = pd.DataFrame(
        {
            "patient_id": ["patient_001"],
            "age": [54],
            "gender": ["Female"],
            "bmi": [26.2],
            "smoking_status": ["Never"],
            "disease_duration_years": [5.2],
            "morning_stiffness_minutes": [120],
            "pain_score": [7.5],
            "tender_joint_count": [16],
            "swollen_joint_count": [14],
            "esr": [65],
            "crp": [45.0],
            "das28": [6.8],
            "rf_positive": ["Positive"],
            "anti_ccp_positive": ["Positive"],
            "comorbidities": ["Hypertension"],
            "medication_history": ["Adalimumab"],
            "previous_treatments": ["Methotrexate"],
            "family_history": ["Yes"],
        }
    )
    clusters = [2]
    
    cluster_summaries = {
        "2": {
            "cluster_id": 2,
            "subgroup_label": "Severe Active Inflammatory subtype",
            "patient_count": 147,
            "average_age": 55.0,
            "average_disease_duration_years": 5.0,
            "average_esr": 62.0,
            "average_crp": 42.0,
            "average_das28": 6.5,
            "average_pain_score": 7.2,
            "rf_positive_percentage": 91.0,
            "anti_ccp_positive_percentage": 93.0,
            "common_symptoms": ["Severe joint pain"],
            "common_comorbidities": ["Hypertension"],
            "common_medication": "Adalimumab",
            "clinical_interpretation": "Severe active subtype description."
        }
    }

    explanation = explain_patient_assignment(
        patient_id="patient_001",
        df_raw=df_raw,
        clusters=clusters,
        cluster_summaries=cluster_summaries,
    )

    assert explanation["patient_id"] == "patient_001"
    assert explanation["assigned_cluster"] == 2
    assert explanation["similar_patients_count"] == 147
    assert len(explanation["explanation_bullets"]) > 0
    assert "Severe joint pain" in explanation["explanation_text"]
