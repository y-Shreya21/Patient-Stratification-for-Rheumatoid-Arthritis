"""Explainability module to interpret individual patient cluster assignments."""

from typing import Dict, Any, List
import pandas as pd


def explain_patient_assignment(
    patient_id: str,
    df_raw: pd.DataFrame,
    clusters: list,
    cluster_summaries: Dict[str, Any]
) -> Dict[str, Any]:
    """Generate a natural language clinical explanation of why a patient was assigned to a cluster.

    Compares individual features against cluster averages and identifies key matching markers.
    """
    df_temp = df_raw.copy()
    df_temp["cluster"] = clusters
    
    # Retrieve patient row
    patient_row = df_temp[df_temp["patient_id"] == patient_id]
    if patient_row.empty:
        raise ValueError(f"Patient ID '{patient_id}' not found in cohort.")
        
    p = patient_row.iloc[0]
    c_id = str(p["cluster"])
    s = cluster_summaries[c_id]
    
    bullets = []
    
    # 1. Age check
    p_age = int(p["age"])
    c_age = s["average_age"]
    if abs(p_age - c_age) <= 5:
        bullets.append(f"Age is {p_age} years, matching cluster average of {c_age} years.")
    elif p_age >= 65 and c_age >= 60:
        bullets.append(f"Older cohort profile (Patient Age: {p_age} years).")
        
    # 2. Inflammatory markers
    p_esr = int(p["esr"])
    p_crp = float(p["crp"])
    if p_esr >= 45 or p_crp >= 20.0:
        bullets.append(f"High inflammatory marker burden (ESR: {p_esr} mm/hr, CRP: {p_crp} mg/L).")
    elif p_esr <= 25 and p_crp <= 10.0:
        bullets.append(f"Mild/controlled inflammatory profile (ESR: {p_esr} mm/hr, CRP: {p_crp} mg/L).")
        
    # 3. Serology
    p_rf = str(p["rf_positive"])
    p_ccp = str(p["anti_ccp_positive"])
    if p_rf.lower() == "positive" and s["rf_positive_percentage"] >= 70:
        bullets.append("RF Positive serology, consistent with the seropositive subtype profile.")
    if p_ccp.lower() == "positive" and s["anti_ccp_positive_percentage"] >= 70:
        bullets.append("Anti-CCP Positive serology, indicating high autoimmune specificity.")
        
    # 4. Symptoms / Pain
    p_pain = float(p["pain_score"])
    p_stiffness = int(p["morning_stiffness_minutes"])
    if p_pain >= 6.5:
        bullets.append(f"Severe joint pain (Pain score: {p_pain}/10).")
    elif p_pain >= 4.0:
        bullets.append(f"Moderate joint pain (Pain score: {p_pain}/10).")
    if p_stiffness >= 90:
        bullets.append(f"Severe morning stiffness duration ({p_stiffness} minutes).")
        
    # 5. Disease Duration
    p_dur = float(p["disease_duration_years"])
    c_dur = s["average_disease_duration_years"]
    if p_dur >= 12.0:
        bullets.append(f"Long-standing disease duration ({p_dur} years).")
    elif p_dur <= 3.0:
        bullets.append(f"Early stage disease progression ({p_dur} years).")
        
    # 6. Comorbidities
    p_comorb = str(p["comorbidities"])
    if p_comorb.lower() != "none" and p_comorb != "":
        bullets.append(f"Comorbidities present: {p_comorb}.")
        
    # 7. Similar patient cohort count
    n_similar = s["patient_count"]
    bullets.append(f"Biologically similar to {n_similar} patients in this subgroup.")
    
    explanation_text = (
        f"Patient {patient_id} assigned to Subtype {c_id} ('{s['subgroup_label']}') because:\n\n"
        + "\n".join([f"  • {b}" for b in bullets])
    )
    
    return {
        "patient_id": patient_id,
        "assigned_cluster": int(c_id),
        "cluster_label": s["subgroup_label"],
        "explanation_bullets": bullets,
        "explanation_text": explanation_text,
        "similar_patients_count": n_similar
    }
