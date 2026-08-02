"""Data loader and synthetic dataset generator for Rheumatoid Arthritis patient stratification."""

import os
from pathlib import Path
from typing import Optional
import numpy as np
import pandas as pd


def load_patient_data(filepath: str, generate_fallback: bool = True, fallback_size: int = 500, seed: int = 42) -> pd.DataFrame:
    """Load patient dataset from a CSV file.

    If file does not exist and generate_fallback is True, a synthetic dataset is generated
    and saved to the specified path.
    """
    if os.path.exists(filepath):
        return pd.read_csv(filepath)
    
    if generate_fallback:
        print(f"Dataset not found at {filepath}. Generating high-quality synthetic cohort...")
        df = generate_synthetic_clinical_data(n_samples=fallback_size, seed=seed)
        
        # Ensure parent directories exist
        Path(filepath).parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(filepath, index=False)
        print(f"Synthetic cohort saved to {filepath}.")
        return df
    
    raise FileNotFoundError(f"Patient data file not found at {filepath}.")


def generate_synthetic_clinical_data(n_samples: int = 500, seed: int = 42) -> pd.DataFrame:
    """Generate a biologically plausible cohort of Rheumatoid Arthritis patients.

    Generates four distinct subgroups (phenotypes):
    1. Severe Inflammatory & Seropositive
    2. Mild/Moderate Seronegative
    3. Older, High Comorbidity Burden
    4. Long-standing Joint Damage with Low Active Inflammation
    """
    np.random.seed(seed)
    
    patient_ids = [f"patient_{i:05d}" for i in range(1, n_samples + 1)]
    
    # Probabilities for assigning patients to subtypes
    subtype_probs = [0.3, 0.3, 0.2, 0.2]
    subtypes = np.random.choice([1, 2, 3, 4], size=n_samples, p=subtype_probs)
    
    data = []
    
    for pid, st in zip(patient_ids, subtypes):
        if st == 1:
            # 1. Severe Inflammatory & Seropositive
            age = int(np.clip(np.random.normal(56, 8), 18, 90))
            gender = np.random.choice(["Female", "Male"], p=[0.75, 0.25])
            bmi = np.round(np.clip(np.random.normal(26.5, 4.5), 16, 45), 1)
            smoking = np.random.choice(["Never", "Former", "Current"], p=[0.5, 0.3, 0.2])
            
            disease_duration = np.round(np.clip(np.random.exponential(5.0), 0.5, 25), 1)
            stiffness = int(np.clip(np.random.normal(120, 30), 30, 480))
            pain = np.round(np.clip(np.random.normal(7.5, 1.2), 0, 10), 1)
            
            tender_joints = int(np.clip(np.random.normal(16, 4), 0, 28))
            swollen_joints = int(np.clip(np.random.normal(14, 3.5), 0, 28))
            
            esr = int(np.clip(np.random.normal(65, 15), 1, 120))
            crp = np.round(np.clip(np.random.normal(45.0, 12.0), 0.1, 150), 1)
            
            rf = "Positive" if np.random.rand() < 0.88 else "Negative"
            anti_ccp = "Positive" if np.random.rand() < 0.92 else "Negative"
            
            comorbs_list = ["Hypertension", "Osteoporosis", "Depression"]
            comorbs = ", ".join([c for c in comorbs_list if np.random.rand() < 0.2])
            if not comorbs:
                comorbs = "None"
                
            meds = np.random.choice(["Adalimumab + MTX", "Etanercept + MTX", "Prednisone + MTX", "MTX Solo"], p=[0.4, 0.3, 0.2, 0.1])
            prev_tx = np.random.choice(["None", "Methotrexate", "Sulfasalazine", "Methotrexate + Lefflunomide"], p=[0.1, 0.5, 0.2, 0.2])
            family_hx = np.random.choice(["Yes", "No"], p=[0.45, 0.55])
            
        elif st == 2:
            # 2. Mild/Moderate Seronegative
            age = int(np.clip(np.random.normal(42, 10), 18, 90))
            gender = np.random.choice(["Female", "Male"], p=[0.8, 0.2])
            bmi = np.round(np.clip(np.random.normal(24.2, 3.8), 16, 45), 1)
            smoking = np.random.choice(["Never", "Former", "Current"], p=[0.7, 0.2, 0.1])
            
            disease_duration = np.round(np.clip(np.random.exponential(3.0), 0.1, 15), 1)
            stiffness = int(np.clip(np.random.normal(35, 12), 5, 120))
            pain = np.round(np.clip(np.random.normal(3.8, 1.0), 0, 10), 1)
            
            tender_joints = int(np.clip(np.random.normal(5, 2.5), 0, 28))
            swollen_joints = int(np.clip(np.random.normal(3, 1.8), 0, 28))
            
            esr = int(np.clip(np.random.normal(18, 6), 1, 120))
            crp = np.round(np.clip(np.random.normal(6.5, 3.0), 0.1, 150), 1)
            
            rf = "Positive" if np.random.rand() < 0.15 else "Negative"
            anti_ccp = "Positive" if np.random.rand() < 0.12 else "Negative"
            
            comorbs = "None"
            meds = np.random.choice(["MTX Solo", "Sulfasalazine Solo", "NSAIDs Solo"], p=[0.6, 0.2, 0.2])
            prev_tx = "None"
            family_hx = np.random.choice(["Yes", "No"], p=[0.2, 0.8])
            
        elif st == 3:
            # 3. Older, High Comorbidity Burden
            age = int(np.clip(np.random.normal(68, 6), 50, 90))
            gender = np.random.choice(["Female", "Male"], p=[0.65, 0.35])
            bmi = np.round(np.clip(np.random.normal(31.2, 5.0), 16, 45), 1)
            smoking = np.random.choice(["Never", "Former", "Current"], p=[0.4, 0.4, 0.2])
            
            disease_duration = np.round(np.clip(np.random.exponential(7.0), 1.0, 30), 1)
            stiffness = int(np.clip(np.random.normal(55, 20), 10, 180))
            pain = np.round(np.clip(np.random.normal(5.4, 1.4), 0, 10), 1)
            
            tender_joints = int(np.clip(np.random.normal(8, 3.5), 0, 28))
            swollen_joints = int(np.clip(np.random.normal(6, 2.8), 0, 28))
            
            esr = int(np.clip(np.random.normal(32, 10), 1, 120))
            crp = np.round(np.clip(np.random.normal(18.0, 6.5), 0.1, 150), 1)
            
            rf = "Positive" if np.random.rand() < 0.60 else "Negative"
            anti_ccp = "Positive" if np.random.rand() < 0.55 else "Negative"
            
            # Select multiple comorbidities
            c_cand = ["Hypertension", "Diabetes", "Obesity", "Cardiovascular"]
            c_sel = [c for c in c_cand if np.random.rand() < 0.65]
            comorbs = ", ".join(c_sel) if c_sel else "None"
            
            meds = np.random.choice(["Leflunomide", "Sulfasalazine", "MTX Solo", "Etanercept"], p=[0.4, 0.3, 0.2, 0.1])
            prev_tx = np.random.choice(["Methotrexate", "None", "NSAIDs"], p=[0.6, 0.2, 0.2])
            family_hx = np.random.choice(["Yes", "No"], p=[0.25, 0.75])
            
        else:
            # 4. Long-standing Joint Damage, Low Active Inflammation
            age = int(np.clip(np.random.normal(62, 8), 18, 90))
            gender = np.random.choice(["Female", "Male"], p=[0.70, 0.30])
            bmi = np.round(np.clip(np.random.normal(25.8, 3.5), 16, 45), 1)
            smoking = np.random.choice(["Never", "Former", "Current"], p=[0.5, 0.4, 0.1])
            
            disease_duration = np.round(np.clip(np.random.normal(18.0, 4.0), 10, 40), 1)
            stiffness = int(np.clip(np.random.normal(70, 25), 15, 240))
            pain = np.round(np.clip(np.random.normal(6.8, 1.5), 0, 10), 1)
            
            tender_joints = int(np.clip(np.random.normal(10, 4.0), 0, 28))
            swollen_joints = int(np.clip(np.random.normal(3, 1.8), 0, 28))
            
            esr = int(np.clip(np.random.normal(24, 8), 1, 120))
            crp = np.round(np.clip(np.random.normal(11.0, 4.5), 0.1, 150), 1)
            
            rf = "Positive" if np.random.rand() < 0.75 else "Negative"
            anti_ccp = "Positive" if np.random.rand() < 0.70 else "Negative"
            
            comorbs_list = ["Osteoporosis", "Osteoarthritis"]
            comorbs = ", ".join([c for c in comorbs_list if np.random.rand() < 0.5])
            if not comorbs:
                comorbs = "None"
                
            meds = np.random.choice(["MTX + Biologic", "DMARD Combo", "NSAIDs + MTX"], p=[0.4, 0.4, 0.2])
            prev_tx = "Methotrexate, Sulfasalazine, Leflunomide"
            family_hx = np.random.choice(["Yes", "No"], p=[0.3, 0.7])
            
        # Compute DAS28-ESR using formula:
        # DAS28 = 0.56*sqrt(TJC) + 0.28*sqrt(SJC) + 0.70*ln(ESR) + 0.014*GH
        # GH (General Health) is proxyed by pain * 10
        gh = pain * 10
        tjc_term = 0.56 * np.sqrt(tender_joints)
        sjc_term = 0.28 * np.sqrt(swollen_joints)
        esr_term = 0.70 * np.log(max(esr, 1))
        gh_term = 0.014 * gh
        das28 = np.round(tjc_term + sjc_term + esr_term + gh_term, 2)
        das28 = np.clip(das28, 1.0, 9.5)
        
        data.append({
            "patient_id": pid,
            "age": age,
            "gender": gender,
            "bmi": bmi,
            "smoking_status": smoking,
            "disease_duration_years": disease_duration,
            "morning_stiffness_minutes": stiffness,
            "pain_score": pain,
            "tender_joint_count": tender_joints,
            "swollen_joint_count": swollen_joints,
            "esr": esr,
            "crp": crp,
            "das28": das28,
            "rf_positive": rf,
            "anti_ccp_positive": anti_ccp,
            "comorbidities": comorbs,
            "medication_history": meds,
            "previous_treatments": prev_tx,
            "family_history": family_hx
        })
        
    return pd.DataFrame(data)
