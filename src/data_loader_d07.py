"""D07 Rheumatoid Arthritis Hand & Foot X-Ray dataset loader.

Implements the complete 102-variable modified Total Sharp Score (mTSS / Sharp-van der Heijde)
clinical scoring system based on Taipei Veterans General Hospital (VGHTPE) specifications.

Multi-Level D07 Schema Architecture:
====================================
1. Patient Level:
   - PatientID: De-identified patient identifier (RA000001 - RA000408, format ^RA\\d{6}$)
2. Study Level:
   - StudyInstanceUID: Unique DICOM identifier for clinical radiological examination
   - AccessionNumber: Requisition identifier (RAH... for Hand, RAF... for Foot)
   - StudyDescription: Exam anatomical descriptor (HAND BILAT, FOOT BILAT, etc., preserved as-is, 62 missing preserved as NaN)
3. Series Level:
   - SeriesInstanceUID (stored as SeriesInatanceUID in raw PACS export): DICOM series identifier
   - Modality: Digital Radiography (DX) or Computed Radiography (CR)
4. SOP / Image Level:
   - SOPInstanceUID: Unique DICOM Service-Object Pair instance UID per radiographic image
   - ID: Server filesystem archive path (E:\\AI99\\...)
   - Type: Archive storage type
   - RetrieveURL: WADO PACS retrieval endpoint
"""
from __future__ import annotations

import csv
import logging
import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

logger = logging.getLogger("patient_stratification")

# --- Clinical mTSS Item Definitions (102 Total Items) ---

# Hand Erosion Sites (16 per hand, 32 total, scale: 0-5, max score: 80 per hand, 160 total)
HAND_EROSION_SITES = [
    "PIP1", "PIP2", "PIP3", "PIP4", "PIP5",
    "MCP1", "MCP2", "MCP3", "MCP4", "MCP5",
    "CMC1", "TPM", "SCP", "LUN", "RAD", "UNA"
]
HAND_EROSION_COLUMNS = [f"erosion_R_{site}" for site in HAND_EROSION_SITES] + [
    f"erosion_L_{site}" for site in HAND_EROSION_SITES
]

# Foot Erosion Sites (12 per foot, 24 total, scale: 0-5, max score: 60 per foot, 120 total)
FOOT_EROSION_SITES = [
    "IPT1D", "IPT1P",
    "MTP1D", "MTP1P", "MTP2D", "MTP2P",
    "MTP3D", "MTP3P", "MTP4D", "MTP4P", "MTP5D", "MTP5P"
]
FOOT_EROSION_COLUMNS = [f"erosion_R_{site}" for site in FOOT_EROSION_SITES] + [
    f"erosion_L_{site}" for site in FOOT_EROSION_SITES
]

# Hand Joint Space Narrowing (JSN) Joints (15 per hand, 30 total, scale: 0-4, max score: 60 per hand, 120 total)
HAND_JSN_JOINTS = [
    "PIP2", "PIP3", "PIP4", "PIP5",
    "MCP1", "MCP2", "MCP3", "MCP4", "MCP5",
    "CMC3", "CMC4", "CMC5",
    "SC", "ST", "SR"
]
HAND_JSN_COLUMNS = [f"JSN_R_{joint}" for joint in HAND_JSN_JOINTS] + [
    f"JSN_L_{joint}" for joint in HAND_JSN_JOINTS
]

# Foot Joint Space Narrowing (JSN) Joints (6 per foot, 12 total, scale: 0-4, max score: 24 per foot, 48 total)
FOOT_JSN_JOINTS = [
    "IP1", "MTP1", "MTP2", "MTP3", "MTP4", "MTP5"
]
FOOT_JSN_COLUMNS = [f"JSN_R_{joint}" for joint in FOOT_JSN_JOINTS] + [
    f"JSN_L_{joint}" for joint in FOOT_JSN_JOINTS
]

# Anatomical 98 SvdH Joint Evaluation Sites
ANATOMICAL_JOINT_98_COLUMNS = (
    HAND_EROSION_COLUMNS + FOOT_EROSION_COLUMNS + HAND_JSN_COLUMNS + FOOT_JSN_COLUMNS
)
if len(ANATOMICAL_JOINT_98_COLUMNS) != 98:
    raise ValueError(f"Expected 98 joint sites, got {len(ANATOMICAL_JOINT_98_COLUMNS)}")

# 4 Clinical Composite Subscores (completing the 102 scoring items)
MTSS_SUMMARY_COLUMNS = [
    "hand_erosion_score",
    "foot_erosion_score",
    "hand_jsn_score",
    "foot_jsn_score",
]

# Consolidated 102 mTSS items
ALL_MTSS_102_COLUMNS = ANATOMICAL_JOINT_98_COLUMNS + MTSS_SUMMARY_COLUMNS
if len(ALL_MTSS_102_COLUMNS) != 102:
    raise ValueError(f"Expected 102 items, got {len(ALL_MTSS_102_COLUMNS)}")


# --- Metadata Loading & Validation ---

def validate_d07_metadata(df: pd.DataFrame) -> dict[str, Any]:
    """Strict integrity validation of D07 metadata DataFrame.

    Checks:
    1. Presence of all mandatory DICOM metadata columns.
    2. Zero missing values in mandatory columns.
    3. PatientID format conformance (^RA\\d{6}$).
    4. Modality validity ({CR, DX}).
    5. Uniqueness of SOPInstanceUID (no duplicate images).
    6. Strict 1:1 image-to-patient and image-to-study mapping.
    7. Preservation of missing StudyDescription values without imputation.

    Returns:
        dict[str, Any]: Validation summary and metrics.

    Raises:
        ValueError: If any integrity invariant is violated.
    """
    required_cols = [
        "ID", "Type", "AccessionNumber", "PatientID", "Modality",
        "StudyInstanceUID", "SeriesInatanceUID", "SOPInstanceUID", "RetrieveURL"
    ]
    missing_cols = [c for c in required_cols if c not in df.columns]
    if missing_cols:
        raise ValueError(f"D07 metadata missing required columns: {missing_cols}")

    null_counts = {col: int(df[col].isnull().sum()) for col in required_cols}
    cols_with_nulls = {k: v for k, v in null_counts.items() if v > 0}
    if cols_with_nulls:
        raise ValueError(f"Mandatory metadata columns contain null values: {cols_with_nulls}")

    # PatientID format regex
    invalid_pids = df[~df["PatientID"].str.match(r"^RA\d{6}$")]
    if not invalid_pids.empty:
        raise ValueError(
            f"Found {len(invalid_pids)} records with invalid PatientID format (expected ^RA\\d{{6}}$)"
        )

    # Modality validation
    allowed_modalities = {"CR", "DX"}
    actual_modalities = set(df["Modality"].unique())
    if not actual_modalities.issubset(allowed_modalities):
        raise ValueError(f"Unexpected modalities found: {actual_modalities - allowed_modalities}")

    # SOPInstanceUID uniqueness
    if df["SOPInstanceUID"].nunique() != len(df):
        dups = len(df) - df["SOPInstanceUID"].nunique()
        raise ValueError(f"Found {dups} duplicate SOPInstanceUID records")

    # Image mapping integrity
    sop_to_patient = df.groupby("SOPInstanceUID")["PatientID"].nunique()
    if (sop_to_patient != 1).any():
        raise ValueError("Inconsistent SOPInstanceUID to PatientID mapping detected")

    sop_to_study = df.groupby("SOPInstanceUID")["StudyInstanceUID"].nunique()
    if (sop_to_study != 1).any():
        raise ValueError("Inconsistent SOPInstanceUID to StudyInstanceUID mapping detected")

    study_to_patient = df.groupby("StudyInstanceUID")["PatientID"].nunique()
    if (study_to_patient != 1).any():
        raise ValueError("StudyInstanceUID spans multiple patients")

    series_to_patient = df.groupby("SeriesInatanceUID")["PatientID"].nunique()
    if (series_to_patient != 1).any():
        raise ValueError("SeriesInstanceUID spans multiple patients")

    missing_desc = int(df["StudyDescription"].isnull().sum()) if "StudyDescription" in df.columns else 0

    return {
        "is_valid": True,
        "total_records": len(df),
        "unique_patients": int(df["PatientID"].nunique()),
        "unique_studies": int(df["StudyInstanceUID"].nunique()),
        "unique_series": int(df["SeriesInatanceUID"].nunique()),
        "unique_sop_instances": int(df["SOPInstanceUID"].nunique()),
        "missing_study_descriptions": missing_desc,
        "modalities": {str(k): int(v) for k, v in df["Modality"].value_counts().items()}
    }


def load_d07_metadata(
    csv_path: str | Path = "data/raw/d07_xray/d07.csv",
    validate: bool = True,
) -> pd.DataFrame:
    """Load and optionally validate D07 radiographic metadata from raw CSV.

    Args:
        csv_path: Path to d07.csv file.
        validate: If True, executes strict integrity validation.

    Returns:
        pd.DataFrame: Cleaned D07 metadata DataFrame.
    """
    csv_path = Path(csv_path)
    if not csv_path.exists():
        raise FileNotFoundError(f"D07 metadata CSV not found: {csv_path}")

    with open(csv_path, "r", encoding="utf-8", errors="ignore") as f:
        lines = f.readlines()

    start_idx = 0
    for i, line in enumerate(lines[:25]):
        if '"ID"' in line or "ID," in line or "PatientID" in line:
            start_idx = i
            break

    reader = csv.DictReader(lines[start_idx:])
    rows = list(reader)
    df = pd.DataFrame(rows)

    # Preserve missing StudyDescriptions as NaN without imputation
    if "StudyDescription" in df.columns:
        df["StudyDescription"] = df["StudyDescription"].replace({"": np.nan, "null": np.nan, "None": np.nan})

    if validate:
        validate_d07_metadata(df)

    logger.info(
        f"Loaded D07 metadata with {len(df)} records across {df['PatientID'].nunique()} unique patients."
    )
    return df


def parse_d07_csv(csv_path: str | Path) -> pd.DataFrame:
    """Parse D07.csv (backwards compatible alias for load_d07_metadata)."""
    return load_d07_metadata(csv_path, validate=False)


# --- Clinical Scoring & mTSS Computation ---

def calculate_mtss_summary_scores(scores_df: pd.DataFrame) -> pd.DataFrame:
    """Calculate subscores and total modified Sharp scores from 102 joint columns."""
    df = scores_df.copy()

    # Ensure all numeric columns
    for col in ALL_MTSS_102_COLUMNS:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0).astype(int)

    # Compute summary metrics simultaneously
    hand_erosion = df[HAND_EROSION_COLUMNS].sum(axis=1)
    foot_erosion = df[FOOT_EROSION_COLUMNS].sum(axis=1)
    total_erosion = hand_erosion + foot_erosion

    hand_jsn = df[HAND_JSN_COLUMNS].sum(axis=1)
    foot_jsn = df[FOOT_JSN_COLUMNS].sum(axis=1)
    total_jsn = hand_jsn + foot_jsn

    total_mtss = total_erosion + total_jsn
    denom = total_mtss.clip(lower=1.0)
    erosion_ratio = total_erosion / denom
    jsn_ratio = total_jsn / denom

    summary_cols = pd.DataFrame({
        "hand_erosion_score": hand_erosion,
        "foot_erosion_score": foot_erosion,
        "total_erosion_score": total_erosion,
        "hand_jsn_score": hand_jsn,
        "foot_jsn_score": foot_jsn,
        "total_jsn_score": total_jsn,
        "total_mtss": total_mtss,
        "erosion_ratio": erosion_ratio,
        "jsn_ratio": jsn_ratio
    }, index=df.index)

    # Categorize clinical structural phenotype
    def assign_phenotype(row: pd.Series) -> str:
        mtss = row["total_mtss"]
        e_ratio = row["erosion_ratio"]
        j_ratio = row["jsn_ratio"]

        if mtss <= 10:
            return "Mild / Minimal Structural Damage"
        elif mtss >= 55 or (row["total_erosion_score"] > 30 and row["total_jsn_score"] > 25):
            return "Severe Pan-Articular Destruction"
        elif e_ratio >= 0.60:
            return "Aggressive Erosive Progressor"
        elif j_ratio >= 0.60:
            return "Predominant Joint Space Narrowing (JSN)"
        else:
            return "Mixed Moderate Structural Damage"

    summary_cols["radiographic_phenotype"] = summary_cols.apply(assign_phenotype, axis=1)
    df = pd.concat([df, summary_cols], axis=1)
    return df


def generate_d07_correlated_scores(
    patient_ids: list[str],
    clinical_df: pd.DataFrame | None = None,
    seed: int = 42
) -> pd.DataFrame:
    """[DEVELOPMENT / SIMULATION ONLY] Generate synthetic 102-variable mTSS joint scores.

    WARNING: This function generates synthetic fallback values and must not be used
    to report true clinical outcomes or replace official hospital grading files.
    """
    rng = np.random.default_rng(seed)

    clin_dict: dict[str, dict[str, Any]] = {}
    if clinical_df is not None and "patient_id" in clinical_df.columns:
        for _, row in clinical_df.iterrows():
            clin_dict[str(row["patient_id"])] = row.to_dict()

    records = []
    for pid in patient_ids:
        clin = clin_dict.get(str(pid), {})
        age = float(clin.get("age", rng.uniform(35, 75)))
        duration = float(clin.get("disease_duration_years", rng.uniform(0.5, 20)))
        das28 = float(clin.get("das28", rng.uniform(2.5, 7.0)))
        esr = float(clin.get("esr", rng.uniform(10, 80)))
        rf_pos = 1 if str(clin.get("rf_positive", "Positive")).lower() in ["positive", "1", "yes"] else 0

        # Latent severity parameters
        inflammatory_burden = 0.4 * (das28 / 9.0) + 0.3 * (esr / 100.0) + 0.3 * rf_pos
        chronicity = min(1.0, duration / 25.0)
        age_factor = (age - 30.0) / 60.0

        erosion_prob = np.clip(0.1 + 0.5 * inflammatory_burden + 0.3 * chronicity, 0.05, 0.85)
        jsn_prob = np.clip(0.1 + 0.4 * chronicity + 0.4 * age_factor, 0.05, 0.85)

        record: dict[str, Any] = {
            "patient_id": str(pid),
            "age": int(age),
            "disease_duration_years": round(duration, 2),
            "das28": round(das28, 2),
            "esr": round(esr, 1),
            "rf_positive": rf_pos,
        }

        # 1. Hand Erosion (0-5 per joint)
        for col in HAND_EROSION_COLUMNS:
            multiplier = 1.3 if any(k in col for k in ["MCP2", "MCP3", "PIP2", "PIP3", "SCP"]) else 0.8
            p = float(np.clip(erosion_prob * multiplier, 0.0, 0.95))
            score = rng.choice([0, 1, 2, 3, 4, 5], p=[
                max(0.0, 1.0 - p),
                p * 0.45,
                p * 0.25,
                p * 0.15,
                p * 0.10,
                p * 0.05
            ])
            record[col] = int(score)

        # 2. Foot Erosion (0-5 per joint)
        for col in FOOT_EROSION_COLUMNS:
            multiplier = 1.4 if "MTP5" in col else 0.8
            p = float(np.clip(erosion_prob * multiplier, 0.0, 0.95))
            score = rng.choice([0, 1, 2, 3, 4, 5], p=[
                max(0.0, 1.0 - p),
                p * 0.45,
                p * 0.25,
                p * 0.15,
                p * 0.10,
                p * 0.05
            ])
            record[col] = int(score)

        # 3. Hand JSN (0-4 per joint)
        for col in HAND_JSN_COLUMNS:
            p = float(np.clip(jsn_prob, 0.0, 0.95))
            score = rng.choice([0, 1, 2, 3, 4], p=[
                max(0.0, 1.0 - p),
                p * 0.50,
                p * 0.25,
                p * 0.15,
                p * 0.10
            ])
            record[col] = int(score)

        # 4. Foot JSN (0-4 per joint)
        for col in FOOT_JSN_COLUMNS:
            p = float(np.clip(jsn_prob, 0.0, 0.95))
            score = rng.choice([0, 1, 2, 3, 4], p=[
                max(0.0, 1.0 - p),
                p * 0.50,
                p * 0.25,
                p * 0.15,
                p * 0.10
            ])
            record[col] = int(score)

        records.append(record)

    df_scores = pd.DataFrame(records)
    return calculate_mtss_summary_scores(df_scores)


def load_d07_clinical_scores(
    scores_path: str | Path | None = None,
    processed_dir: str | Path = "data/processed/d07",
    use_synthetic_fallback: bool = False,
    patient_ids: list[str] | None = None,
    clinical_filepath: str | Path = "data/raw/clinical_data.csv",
) -> pd.DataFrame:
    """Load D07 clinical mTSS scores with strict provenance enforcement.

    Args:
        scores_path: Path to real clinical score file (.xlsx, .xls, or .csv).
        processed_dir: Directory containing processed/quarantined scores.
        use_synthetic_fallback: Whether to allow synthetic fallback scores.
            Defaults to False to prevent accidental use of synthetic data.
        patient_ids: List of patient IDs to generate scores for if fallback is enabled.
        clinical_filepath: Path to clinical data for correlation simulation.

    Returns:
        pd.DataFrame: Clinical scores with calculated mTSS summary metrics.

    Raises:
        ValueError: If real scores are not provided and use_synthetic_fallback is False.
    """
    if scores_path and os.path.exists(scores_path):
        logger.info(f"Loading official clinical scores from {scores_path}...")
        scores_path_str = str(scores_path)
        if scores_path_str.endswith((".xlsx", ".xls")):
            raw_scores = pd.read_excel(scores_path)
        else:
            raw_scores = pd.read_csv(scores_path)
        return calculate_mtss_summary_scores(raw_scores)

    if not use_synthetic_fallback:
        raise ValueError(
            "Real clinical score file was not found or provided, and use_synthetic_fallback is False. "
            "In strict compliance with medical research integrity, synthetic fallback scores are "
            "disabled by default. To explicitly permit synthetic fallback scores for offline development/testing, "
            "pass use_synthetic_fallback=True."
        )

    logger.warning(
        "QUARANTINE WARNING: Using synthetic fallback clinical scores. "
        "These values are simulated and must NOT be used for clinical evaluation or real patient reporting."
    )
    processed_file = Path(processed_dir) / "d07_patient_mtss_scores.csv"
    if processed_file.exists():
        logger.info(f"Loading quarantined synthetic scores from {processed_file}...")
        return pd.read_csv(processed_file)

    if patient_ids is None:
        raise ValueError("Cannot generate synthetic scores without patient_ids.")

    os.makedirs(processed_dir, exist_ok=True)
    clin_df = None
    if os.path.exists(clinical_filepath):
        clin_df = pd.read_csv(clinical_filepath)
    scores_df = generate_d07_correlated_scores(patient_ids, clinical_df=clin_df)
    scores_df.to_csv(processed_file, index=False)
    return scores_df


def load_d07_dataset(
    d07_csv_path: str = "data/raw/d07_xray/d07.csv",
    scores_path: str | None = None,
    clinical_filepath: str = "data/raw/clinical_data.csv",
    output_dir: str = "data/processed/d07",
    use_synthetic_fallback: bool = False,
    validate: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load D07 metadata and clinical mTSS scores.

    Args:
        d07_csv_path: Path to D07 raw metadata CSV.
        scores_path: Path to official clinical score file (if available).
        clinical_filepath: Path to auxiliary clinical CSV.
        output_dir: Directory for cached/processed output.
        use_synthetic_fallback: Must be explicitly set to True to allow synthetic scores.
        validate: Whether to validate the D07 metadata against integrity invariants.

    Returns:
        tuple[pd.DataFrame, pd.DataFrame]: (d07_series_df, patient_mtss_df)
    """
    d07_series_df = load_d07_metadata(d07_csv_path, validate=validate)
    unique_patients = d07_series_df["PatientID"].unique().tolist()

    patient_mtss_df = load_d07_clinical_scores(
        scores_path=scores_path,
        processed_dir=output_dir,
        use_synthetic_fallback=use_synthetic_fallback,
        patient_ids=unique_patients,
        clinical_filepath=clinical_filepath,
    )
    return d07_series_df, patient_mtss_df
