"""Preprocessing module for Rheumatoid Arthritis patient clinical profiles."""

import logging
from typing import Dict, List, Tuple
import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder, MinMaxScaler

logger = logging.getLogger("patient_stratification")


def detect_and_clip_outliers(df: pd.DataFrame, cols: List[str]) -> pd.DataFrame:
    """Detect outliers using the Interquartile Range (IQR) method and clip values to bounds."""
    df_clean = df.copy()
    for col in cols:
        if col not in df_clean.columns:
            continue
        q1 = df_clean[col].quantile(0.25)
        q3 = df_clean[col].quantile(0.75)
        iqr = q3 - q1
        lower_bound = q1 - 1.5 * iqr
        upper_bound = q3 + 1.5 * iqr
        
        # Count outliers before clipping
        n_outliers = ((df_clean[col] < lower_bound) | (df_clean[col] > upper_bound)).sum()
        if n_outliers > 0:
            logger.info(f"Clipped {n_outliers} outliers in column '{col}' to range [{lower_bound:.2f}, {upper_bound:.2f}].")
            
        df_clean[col] = np.clip(df_clean[col], lower_bound, upper_bound)
    return df_clean


def impute_missing_values(df: pd.DataFrame, numerical_cols: List[str], categorical_cols: List[str]) -> pd.DataFrame:
    """Impute missing values: median for numerical variables, mode (most frequent) for categorical."""
    df_imputed = df.copy()
    for col in numerical_cols:
        if col in df_imputed.columns:
            if df_imputed[col].isnull().sum() > 0:
                median_val = df_imputed[col].median()
                df_imputed[col] = df_imputed[col].fillna(median_val)
                logger.info(f"Imputed missing values in '{col}' with median: {median_val}.")
                
    for col in categorical_cols:
        if col in df_imputed.columns:
            if df_imputed[col].isnull().sum() > 0:
                mode_val = df_imputed[col].mode()[0] if not df_imputed[col].mode().empty else "Unknown"
                df_imputed[col] = df_imputed[col].fillna(mode_val)
                logger.info(f"Imputed missing values in '{col}' with mode: {mode_val}.")
                
    return df_imputed


def validate_data_types(df: pd.DataFrame) -> pd.DataFrame:
    """Validate data types and physical/clinical ranges."""
    df_valid = df.copy()
    
    # 1. Age must be positive
    if "age" in df_valid.columns:
        df_valid["age"] = df_valid["age"].apply(lambda x: max(18, int(x)) if not pd.isna(x) else x)
        
    # 2. Joint counts must be between 0 and 28
    for col in ["tender_joint_count", "swollen_joint_count"]:
        if col in df_valid.columns:
            df_valid[col] = df_valid[col].apply(lambda x: int(np.clip(x, 0, 28)) if not pd.isna(x) else x)
            
    # 3. Pain score must be between 0.0 and 10.0
    if "pain_score" in df_valid.columns:
        df_valid["pain_score"] = df_valid["pain_score"].apply(lambda x: np.clip(x, 0.0, 10.0) if not pd.isna(x) else x)
        
    # 4. DAS28 must be positive
    if "das28" in df_valid.columns:
        df_valid["das28"] = df_valid["das28"].apply(lambda x: max(1.0, float(x)) if not pd.isna(x) else x)
        
    return df_valid


class ClinicalPreprocessingPipeline:
    """Reusable preprocessing pipeline for scaling and encoding clinical variables."""

    def __init__(self, normalize: bool = True):
        self.normalize = normalize
        self.scalers: Dict[str, MinMaxScaler] = {}
        self.encoders: Dict[str, LabelEncoder] = {}
        
        self.numerical_cols = [
            "age", "bmi", "disease_duration_years", "morning_stiffness_minutes", 
            "pain_score", "tender_joint_count", "swollen_joint_count", "esr", "crp", "das28"
        ]
        self.categorical_cols = [
            "gender", "smoking_status", "rf_positive", "anti_ccp_positive", 
            "comorbidities", "medication_history", "previous_treatments", "family_history"
        ]

    def fit(self, df: pd.DataFrame) -> "ClinicalPreprocessingPipeline":
        """Fit scalers and label encoders on the training cohort."""
        # Fit numerical scalers
        if self.normalize:
            for col in self.numerical_cols:
                if col in df.columns:
                    scaler = MinMaxScaler()
                    scaler.fit(df[[col]].values.astype(float))
                    self.scalers[col] = scaler
                    
        # Fit categorical encoders
        for col in self.categorical_cols:
            if col in df.columns:
                encoder = LabelEncoder()
                # Handle potential unseen classes at transform time by casting to str
                vals = df[col].astype(str).tolist()
                # Include a placeholder for unseen categories
                vals.append("Unseen_Value")
                encoder.fit(vals)
                self.encoders[col] = encoder
                
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Apply fitted scalers and encoders to the input DataFrame."""
        df_trans = df.copy()
        
        # Apply validation and cleaning first
        df_trans = validate_data_types(df_trans)
        df_trans = impute_missing_values(df_trans, self.numerical_cols, self.categorical_cols)
        df_trans = detect_and_clip_outliers(df_trans, self.numerical_cols)
        
        # Normalize numerical features
        if self.normalize:
            for col, scaler in self.scalers.items():
                if col in df_trans.columns:
                    df_trans[col] = scaler.transform(df_trans[[col]].values.astype(float))[:, 0]
                    
        # Encode categorical features
        for col, encoder in self.encoders.items():
            if col in df_trans.columns:
                # Handle unseen labels by mapping them to 'Unseen_Value'
                classes = set(encoder.classes_)
                vals = df_trans[col].astype(str).apply(lambda x: x if x in classes else "Unseen_Value")
                df_trans[col] = encoder.transform(vals)
                
        return df_trans

    def fit_transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Fit and transform the cohort in one step."""
        return self.fit(df).transform(df)
