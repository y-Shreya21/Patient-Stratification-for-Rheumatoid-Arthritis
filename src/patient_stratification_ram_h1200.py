"""Patient Stratification, Leakage-Controlled Preprocessing & Clinical Profiling.

Coordinates Stage 5 patient stratification:
- Train-only fitted StandardScaler and PCA preprocessors
- Strict target leakage safeguards
- Post-clustering radiographic & clinical characterization
- Rigorous statistical hypothesis testing with FDR multiple-comparison correction
- Association analysis between cluster assignment and image count / embedding magnitude
"""
from __future__ import annotations

import logging
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency, kruskal
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

logger = logging.getLogger("patient_stratification")


def assert_no_target_leakage(feature_matrix: np.ndarray, manifest_df: pd.DataFrame) -> None:
    """Explicit code-level assertion that clinical targets are not present in features."""
    if feature_matrix.shape[0] != len(manifest_df):
        raise ValueError(
            f"Row mismatch: feature_matrix has {feature_matrix.shape[0]} rows, manifest has {len(manifest_df)}"
        )

    # Check that feature matrix dimensions do not match raw target scalar dimensions
    target_names = ["is_ra", "total_svdh", "total_be", "total_jsn"]
    for target in target_names:
        if target in manifest_df.columns:
            target_vals = manifest_df[target].to_numpy(dtype=float)
            # Target vectors must not be close to any column in feature matrix
            for col_idx in range(feature_matrix.shape[1]):
                col_vals = feature_matrix[:, col_idx].astype(float)
                if np.allclose(col_vals, target_vals, atol=1e-5, equal_nan=True):
                    raise ValueError(f"CRITICAL TARGET LEAKAGE: Target '{target}' found in feature matrix column {col_idx}!")



def fit_train_only_preprocessors(
    X_train: np.ndarray,
    n_components: int = 20,
    random_state: int = 42,
) -> tuple[StandardScaler, PCA]:
    """Fits StandardScaler and PCA strictly on training patient representations."""
    if not isinstance(X_train, np.ndarray) or X_train.ndim != 2:
        raise ValueError("X_train must be a 2D numpy array")
    if np.isnan(X_train).any() or np.isinf(X_train).any():
        raise ValueError("X_train contains NaN or Inf values")

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)

    max_comps = min(X_train_scaled.shape[0], X_train_scaled.shape[1], n_components)
    pca = PCA(n_components=max_comps, random_state=random_state)
    pca.fit(X_train_scaled)

    return scaler, pca


def transform_features(
    X: np.ndarray,
    scaler: StandardScaler,
    pca: PCA | None = None,
) -> np.ndarray:
    """Applies train-fitted scaler and optional PCA transformation to any partition."""
    X_scaled = scaler.transform(X)
    if pca is not None:
        return pca.transform(X_scaled)
    return X_scaled


def fdr_correction(p_values: list[float]) -> list[float]:
    """Applies Benjamini-Hochberg False Discovery Rate (FDR) correction to p-values."""
    p_arr = np.array(p_values, dtype=float)
    n = len(p_arr)
    if n == 0:
        return []

    sorted_indices = np.argsort(p_arr)
    sorted_p = p_arr[sorted_indices]

    adjusted_p = np.zeros(n)
    for i in range(n):
        rank = i + 1
        adjusted_p[i] = min(1.0, sorted_p[i] * n / rank)

    # Enforce monotonicity in reverse order
    for i in range(n - 2, -1, -1):
        adjusted_p[i] = min(adjusted_p[i], adjusted_p[i + 1])

    # Restore original order
    final_p = np.zeros(n)
    final_p[sorted_indices] = adjusted_p
    return [float(p) for p in final_p]


def profile_clusters_clinically(
    manifest_df: pd.DataFrame,
    cluster_labels: np.ndarray,
    embedding_matrix: np.ndarray | None = None,
    alpha: float = 0.05,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Generates independent post-clustering radiographic and clinical profiles.

    Computes summary statistics and hypothesis tests with FDR adjustment.
    """
    df = manifest_df.copy()
    df["cluster_id"] = cluster_labels
    if embedding_matrix is not None:
        df["embedding_norm"] = np.linalg.norm(embedding_matrix, axis=1)
    else:
        df["embedding_norm"] = 0.0

    total_patients = len(df)
    unique_clusters = sorted(np.unique(cluster_labels))

    profile_records = []

    for c_id in unique_clusters:
        sub = df[df["cluster_id"] == c_id]
        c_count = len(sub)
        c_pct = c_count / total_patients * 100.0

        tr_cnt = int((sub["split"] == "train").sum())
        va_cnt = int((sub["split"] == "val").sum())
        te_cnt = int((sub["split"] == "test").sum())

        ra_cnt = int((sub["is_ra"] == 1).sum())
        non_ra_cnt = c_count - ra_cnt
        ra_pct = (ra_cnt / c_count * 100.0) if c_count > 0 else 0.0

        # SvdH statistics
        svdh = sub["total_svdh"]
        svdh_mean = float(svdh.mean())
        svdh_med = float(svdh.median())
        svdh_sd = float(svdh.std()) if c_count > 1 else 0.0
        svdh_q25 = float(svdh.quantile(0.25))
        svdh_q75 = float(svdh.quantile(0.75))
        svdh_iqr = svdh_q75 - svdh_q25

        # BE statistics
        be = sub["total_be"]
        be_mean = float(be.mean())
        be_med = float(be.median())
        be_sd = float(be.std()) if c_count > 1 else 0.0
        be_iqr = float(be.quantile(0.75) - be.quantile(0.25))

        # JSN statistics
        jsn = sub["total_jsn"]
        jsn_mean = float(jsn.mean())
        jsn_med = float(jsn.median())
        jsn_sd = float(jsn.std()) if c_count > 1 else 0.0
        jsn_iqr = float(jsn.quantile(0.75) - jsn.quantile(0.25))

        # Image count & norm
        img_cnt = sub["images_used"]
        img_mean = float(img_cnt.mean())
        img_med = float(img_cnt.median())
        norm_mean = float(sub["embedding_norm"].mean())

        profile_records.append({
            "cluster_id": int(c_id),
            "cluster_name": f"Cluster {c_id}",
            "patient_count": c_count,
            "patient_percentage": round(c_pct, 2),
            "train_count": tr_cnt,
            "val_count": va_cnt,
            "test_count": te_cnt,
            "ra_count": ra_cnt,
            "non_ra_count": non_ra_cnt,
            "ra_percentage": round(ra_pct, 2),
            "mean_svdh": round(svdh_mean, 2),
            "median_svdh": round(svdh_med, 2),
            "std_svdh": round(svdh_sd, 2),
            "iqr_svdh": round(svdh_iqr, 2),
            "q25_svdh": round(svdh_q25, 2),
            "q75_svdh": round(svdh_q75, 2),
            "mean_be": round(be_mean, 2),
            "median_be": round(be_med, 2),
            "std_be": round(be_sd, 2),
            "iqr_be": round(be_iqr, 2),
            "mean_jsn": round(jsn_mean, 2),
            "median_jsn": round(jsn_med, 2),
            "std_jsn": round(jsn_sd, 2),
            "iqr_jsn": round(jsn_iqr, 2),
            "mean_images_used": round(img_mean, 2),
            "median_images_used": round(img_med, 2),
            "mean_embedding_norm": round(norm_mean, 4),
        })

    profile_df = pd.DataFrame(profile_records)

    # Statistical hypothesis testing across clusters
    cluster_groups_svdh = [df[df["cluster_id"] == c]["total_svdh"].values for c in unique_clusters]
    cluster_groups_be = [df[df["cluster_id"] == c]["total_be"].values for c in unique_clusters]
    cluster_groups_jsn = [df[df["cluster_id"] == c]["total_jsn"].values for c in unique_clusters]
    cluster_groups_img = [df[df["cluster_id"] == c]["images_used"].values for c in unique_clusters]
    cluster_groups_norm = [df[df["cluster_id"] == c]["embedding_norm"].values for c in unique_clusters]

    test_results = {}
    raw_p_values = []
    test_keys = []

    # Continuous tests (Kruskal-Wallis)
    for name, grps in [
        ("total_svdh", cluster_groups_svdh),
        ("total_be", cluster_groups_be),
        ("total_jsn", cluster_groups_jsn),
        ("images_used", cluster_groups_img),
        ("embedding_norm", cluster_groups_norm),
    ]:
        try:
            stat, p = kruskal(*grps)
            test_results[name] = {"test": "Kruskal-Wallis", "statistic": float(stat), "raw_p": float(p)}
            raw_p_values.append(float(p))
            test_keys.append(name)
        except Exception as e:
            logger.warning(f"Kruskal test error for {name}: {e}")
            test_results[name] = {"test": "Kruskal-Wallis", "statistic": 0.0, "raw_p": 1.0}
            raw_p_values.append(1.0)
            test_keys.append(name)

    # Binary test (Chi-Square / Fisher for is_ra)
    try:
        contingency = pd.crosstab(df["cluster_id"], df["is_ra"])
        chi2_res = chi2_contingency(contingency.to_numpy())
        stat_val = float(np.asarray(chi2_res[0]).item())
        p_val = float(np.asarray(chi2_res[1]).item())
        test_results["is_ra"] = {"test": "Chi-Square", "statistic": stat_val, "raw_p": p_val}
        raw_p_values.append(p_val)
        test_keys.append("is_ra")
    except Exception as e:
        logger.warning(f"Chi-square test error for is_ra: {e}")
        test_results["is_ra"] = {"test": "Chi-Square", "statistic": 0.0, "raw_p": 1.0}
        raw_p_values.append(1.0)
        test_keys.append("is_ra")

    # Apply Benjamini-Hochberg FDR correction
    fdr_p_values = fdr_correction(raw_p_values)
    for idx, key in enumerate(test_keys):
        test_results[key]["fdr_p"] = round(fdr_p_values[idx], 5)
        test_results[key]["significant_fdr"] = bool(fdr_p_values[idx] < alpha)

    return profile_df, test_results
