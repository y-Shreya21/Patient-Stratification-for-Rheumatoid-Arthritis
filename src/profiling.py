"""Profiling module to generate clinical summaries of patient subtypes."""

from collections import Counter
import json
from typing import Any, Dict, List
import numpy as np
import pandas as pd

CLINICAL_PROFILES_CSV = "outputs/patient_profiles.csv"
CLINICAL_PROFILES_JSON = "outputs/cluster_summary.json"


def profile_cohort_clusters(df_raw: pd.DataFrame, clusters: np.ndarray) -> Dict[str, Any]:
    """Analyze and generate clinical summaries for every cluster.

    Calculates demographic averages, inflammatory markers, serological status,
    common symptoms, comorbidities, medications, and rule-based clinical interpretations.
    """
    df_prof = df_raw.copy()
    df_prof["cluster"] = clusters
    
    unique_clusters = sorted(list(np.unique(clusters)))
    summaries = {}
    
    for c_id in unique_clusters:
        df_c = df_prof[df_prof["cluster"] == c_id]
        n_patients = len(df_c)
        
        # 1. Basic numeric averages
        mean_age = float(df_c["age"].mean())
        mean_duration = float(df_c["disease_duration_years"].mean())
        mean_esr = float(df_c["esr"].mean())
        mean_crp = float(df_c["crp"].mean())
        mean_pain = float(df_c["pain_score"].mean())
        mean_stiffness = float(df_c["morning_stiffness_minutes"].mean())
        mean_das28 = float(df_c["das28"].mean())
        
        # 2. Serology percentages
        # Support various capitalization
        rf_pos_count = df_c["rf_positive"].astype(str).str.lower().eq("positive").sum()
        rf_pos_pct = float((rf_pos_count / n_patients) * 100) if n_patients > 0 else 0.0
        
        ccp_pos_count = df_c["anti_ccp_positive"].astype(str).str.lower().eq("positive").sum()
        ccp_pos_pct = float((ccp_pos_count / n_patients) * 100) if n_patients > 0 else 0.0
        
        # 3. Top comorbidities
        comorbs_list = []
        for val in df_c["comorbidities"].dropna():
            if str(val).strip() != "" and str(val).lower() != "none":
                comorbs_list.extend([x.strip() for x in str(val).split(",")])
        comorb_counts = Counter(comorbs_list)
        top_comorbs = [item for item, _ in comorb_counts.most_common(2)]
        if not top_comorbs:
            top_comorbs = ["None"]
            
        # 4. Top medications
        meds_list = df_c["medication_history"].dropna().tolist()
        med_counts = Counter(meds_list)
        top_med = med_counts.most_common(1)[0][0] if med_counts else "None"
        
        # 5. Symptoms profiling
        symptoms = []
        if mean_pain >= 6.5:
            symptoms.append("Severe joint pain")
        elif mean_pain >= 4.0:
            symptoms.append("Moderate joint pain")
        else:
            symptoms.append("Mild joint pain")
            
        if mean_stiffness >= 90:
            symptoms.append("Severe morning stiffness (>90 min)")
        elif mean_stiffness >= 45:
            symptoms.append("Prolonged morning stiffness (45-90 min)")
        else:
            symptoms.append("Mild morning stiffness")
            
        # 6. Clinical Interpretation Generator
        if mean_esr >= 45.0 or mean_crp >= 25.0:
            interpretation = (
                "Patients exhibit high active inflammatory burden, high seropositivity (RF/Anti-CCP), "
                "and severe disease activity (DAS28). This group represents aggressive disease requiring "
                "biologic therapies or steroid escalation."
            )
            subgroup_label = "Severe Active Inflammatory subtype"
        elif mean_age >= 62.0 and "None" not in top_comorbs:
            interpretation = (
                "An older demographic with moderate joint disease activity but a significant "
                "burden of metabolic and cardiovascular comorbidities. Medication regimens must be "
                "carefully managed to avoid toxicities."
            )
            subgroup_label = "Older Comorbid subtype"
        elif mean_duration >= 12.0:
            interpretation = (
                "Long-standing disease with established joint damage but lower active systemic inflammation. "
                "Symptoms are mostly driven by structural joint degeneration and mechanical damage."
            )
            subgroup_label = "Long-standing Structural subtype"
        else:
            interpretation = (
                "Younger cohort showing mild-to-moderate disease activity, shorter disease duration, "
                "and a low inflammatory marker profile. Typically responds well to standard first-line DMARDs."
            )
            subgroup_label = "Mild Early Seronegative subtype"
            
        summaries[str(c_id)] = {
            "cluster_id": int(c_id),
            "subgroup_label": subgroup_label,
            "patient_count": n_patients,
            "average_age": round(mean_age, 1),
            "average_disease_duration_years": round(mean_duration, 1),
            "average_esr": round(mean_esr, 1),
            "average_crp": round(mean_crp, 1),
            "average_das28": round(mean_das28, 2),
            "average_pain_score": round(mean_pain, 1),
            "rf_positive_percentage": round(rf_pos_pct, 1),
            "anti_ccp_positive_percentage": round(ccp_pos_pct, 1),
            "common_symptoms": symptoms,
            "common_comorbidities": top_comorbs,
            "common_medication": top_med,
            "clinical_interpretation": interpretation
        }
        
    return summaries


def write_profiling_reports(summaries: Dict[str, Any], output_json: str, output_csv: str) -> None:
    """Save profiles as JSON and flattened CSV files."""
    # 1. Save JSON
    with open(output_json, "w", encoding="utf-8") as f:
        json.dump(summaries, f, indent=4)
        
    # 2. Flatten and save CSV
    rows = []
    for c_id, s in summaries.items():
        rows.append({
            "cluster_id": s["cluster_id"],
            "subgroup_label": s["subgroup_label"],
            "patient_count": s["patient_count"],
            "average_age": s["average_age"],
            "average_disease_duration": s["average_disease_duration_years"],
            "average_esr": s["average_esr"],
            "average_crp": s["average_crp"],
            "average_das28": s["average_das28"],
            "rf_positive_percent": s["rf_positive_percentage"],
            "anti_ccp_positive_percent": s["anti_ccp_positive_percentage"],
            "common_comorbidities": ", ".join(s["common_comorbidities"]),
            "common_medication": s["common_medication"]
        })
    df_prof = pd.DataFrame(rows)
    df_prof.to_csv(output_csv, index=False)


def generate_human_readable_summary(summaries: Dict[str, Any]) -> str:
    """Generate a clean text report for printing or console logging."""
    report = []
    for c_id, s in summaries.items():
        block = (
            f"Subtype {c_id}: {s['subgroup_label']} (N={s['patient_count']})\n"
            f"--------------------------------------------------\n"
            f"Average Age: {s['average_age']} years\n"
            f"Average Disease Duration: {s['average_disease_duration_years']} years\n"
            f"Average ESR: {s['average_esr']} mm/hr | Average CRP: {s['average_crp']} mg/L\n"
            f"RF Positive: {s['rf_positive_percentage']}% | Anti-CCP Positive: {s['anti_ccp_positive_percentage']}%\n\n"
            f"Common Symptoms:\n"
            + "\n".join([f"  - {sym}" for sym in s["common_symptoms"]]) + "\n"
            f"Common Comorbidities:\n"
            + "\n".join([f"  - {com}" for com in s["common_comorbidities"]]) + "\n"
            f"Common Medication: {s['common_medication']}\n\n"
            f"Clinical Interpretation:\n"
            f"{s['clinical_interpretation']}\n"
        )
        report.append(block)
    return "\n\n".join(report)
import numpy as np
