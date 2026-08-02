"""Feature engineering for clinical Rheumatoid Arthritis profiles."""

import pandas as pd


class FeatureEngineer:
    """Parses text fields (comorbidities, medications, previous treatments) into clean features."""

    def __init__(self):
        self.comorbidities_keywords = [
            "Hypertension", "Diabetes", "Obesity", "Osteoporosis", "Depression", "Cardiovascular"
        ]
        self.medications_keywords = [
            "MTX", "Adalimumab", "Etanercept", "Prednisone", "Leflunomide", "Sulfasalazine"
        ]

    def fit(self, df: pd.DataFrame) -> "FeatureEngineer":
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Parse text listings and extract binary indicator flags."""
        df_feats = df.copy()
        
        # 1. Parse comorbidities list
        if "comorbidities" in df_feats.columns:
            # Fill NaN with None
            c_series = df_feats["comorbidities"].astype(str).str.lower().fillna("")
            for keyword in self.comorbidities_keywords:
                col_name = f"comorb_{keyword.lower()}"
                df_feats[col_name] = c_series.apply(lambda x: 1 if keyword.lower() in x else 0)
                
        # 2. Parse medications list
        if "medication_history" in df_feats.columns:
            m_series = df_feats["medication_history"].astype(str).str.lower().fillna("")
            for keyword in self.medications_keywords:
                col_name = f"med_{keyword.lower()}"
                df_feats[col_name] = m_series.apply(lambda x: 1 if keyword.lower() in x else 0)
                
        # 3. Parse previous treatments list
        if "previous_treatments" in df_feats.columns:
            pt_series = df_feats["previous_treatments"].astype(str).str.lower().fillna("")
            df_feats["prev_dmard_experience"] = pt_series.apply(
                lambda x: 1 if any(kw in x for kw in ["methotrexate", "sulfasalazine", "leflunomide"]) else 0
            )
            df_feats["prev_biologic_experience"] = pt_series.apply(
                lambda x: 1 if any(kw in x for kw in ["adalimumab", "etanercept", "infliximab"]) else 0
            )
            
        return df_feats

    def fit_transform(self, df: pd.DataFrame) -> pd.DataFrame:
        return self.fit(df).transform(df)
