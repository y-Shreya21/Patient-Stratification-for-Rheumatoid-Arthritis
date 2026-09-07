"""Statistical Validation & Post-Hoc Pairwise Analysis for RAM-H1200 Stage 5.1.

Implements non-parametric post-hoc pairwise testing and effect-size estimation:
- Dunn's pairwise test with exact tie corrections following Kruskal-Wallis
- Cliff's delta effect size estimation with 95% asymptotic confidence intervals
- Benjamini-Hochberg False Discovery Rate (FDR) multiple-comparison adjustment
- Comprehensive descriptive statistics (n, mean, median, SD, IQR, min, max)
- Primary vs. Sensitivity cohort stability comparison
"""
from __future__ import annotations

import logging
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency, norm, rankdata

logger = logging.getLogger("statistical_validation")


def compute_descriptive_statistics(
    df: pd.DataFrame,
    targets: list[str],
    group_col: str = "cluster_id",
) -> pd.DataFrame:
    """Computes non-inferential summary statistics per cluster and target.

    Args:
        df: DataFrame containing patient data.
        targets: List of continuous clinical/radiographic target column names.
        group_col: Column name identifying cluster assignments.

    Returns:
        DataFrame containing n, mean, median, std, iqr, q25, q75, min, max per group.
    """
    records = []
    groups = sorted(df[group_col].unique())

    for target in targets:
        if target not in df.columns:
            raise ValueError(f"Target column '{target}' not found in dataframe")

        for g in groups:
            sub = df[df[group_col] == g][target].dropna()
            n = len(sub)
            if n == 0:
                continue

            mean_val = float(sub.mean())
            med_val = float(sub.median())
            std_val = float(sub.std()) if n > 1 else 0.0
            q25 = float(sub.quantile(0.25))
            q75 = float(sub.quantile(0.75))
            iqr = q75 - q25
            min_val = float(sub.min())
            max_val = float(sub.max())

            records.append({
                "target": target,
                "cluster_id": int(g),
                "cluster_name": f"Cluster {g}",
                "n": n,
                "mean": round(mean_val, 4),
                "median": round(med_val, 4),
                "std": round(std_val, 4),
                "iqr": round(iqr, 4),
                "q25": round(q25, 4),
                "q75": round(q75, 4),
                "min": round(min_val, 4),
                "max": round(max_val, 4),
            })

    return pd.DataFrame(records)


def compute_cliffs_delta(
    x1: np.ndarray | list[float],
    x2: np.ndarray | list[float],
    alpha: float = 0.05,
) -> dict[str, Any]:
    """Calculates Cliff's delta non-parametric effect size and asymptotic 95% CI.

    Definition:
        delta = ( #{x1 > x2} - #{x1 < x2} ) / (n1 * n2)

    Interpretation thresholds (Romano et al. 2006):
        |delta| < 0.147: Negligible
        0.147 <= |delta| < 0.330: Small
        0.330 <= |delta| < 0.474: Medium
        |delta| >= 0.474: Large

    Args:
        x1: 1D array of values for Group A.
        x2: 1D array of values for Group B.
        alpha: Significance level for confidence interval (default 0.05 for 95% CI).

    Returns:
        Dictionary containing delta, standard error, CI bounds, and magnitude string.
    """
    arr1 = np.asarray(x1, dtype=float)
    arr2 = np.asarray(x2, dtype=float)
    n1 = len(arr1)
    n2 = len(arr2)

    if n1 == 0 or n2 == 0:
        raise ValueError("Cannot calculate Cliff's delta with empty sample")

    # Pairwise dominance matrix: d_ij = sign(x1_i - x2_j)
    diff = np.subtract.outer(arr1, arr2)
    dominance = np.sign(diff)
    delta = float(np.mean(dominance))

    if n1 > 1 and n2 > 1:
        # Asymptotic variance for Cliff's delta (Cliff 1993, Feng 2007)
        d_i_dot = np.mean(dominance, axis=1)  # shape (n1,)
        d_dot_j = np.mean(dominance, axis=0)  # shape (n2,)

        s_d2 = (
            (n1 - 1) * np.sum((d_i_dot - delta) ** 2)
            + (n2 - 1) * np.sum((d_dot_j - delta) ** 2)
            + np.sum((dominance - delta) ** 2)
        ) / (n1 * n2 * (n1 - 1) * (n2 - 1))

        se = float(np.sqrt(max(0.0, s_d2)))
        z_crit = float(norm.ppf(1 - alpha / 2))
        ci_lower = max(-1.0, delta - z_crit * se)
        ci_upper = min(1.0, delta + z_crit * se)
    else:
        se = 0.0
        ci_lower = delta
        ci_upper = delta

    abs_d = abs(delta)
    if abs_d < 0.147:
        magnitude = "negligible"
    elif abs_d < 0.330:
        magnitude = "small"
    elif abs_d < 0.474:
        magnitude = "medium"
    else:
        magnitude = "large"

    return {
        "cliffs_delta": round(delta, 4),
        "standard_error": round(se, 4),
        "ci_lower": round(ci_lower, 4),
        "ci_upper": round(ci_upper, 4),
        "magnitude": magnitude,
    }


def apply_fdr_bh(p_values: list[float] | np.ndarray) -> np.ndarray:
    """Applies Benjamini-Hochberg False Discovery Rate (FDR) adjustment.

    Args:
        p_values: Array-like of raw p-values.

    Returns:
        1D numpy array of FDR-adjusted p-values in original input order.
    """
    p_arr = np.asarray(p_values, dtype=float)
    n = len(p_arr)
    if n == 0:
        return np.array([])
    if n == 1:
        return np.clip(p_arr, 0.0, 1.0)

    sorted_indices = np.argsort(p_arr)
    sorted_p = p_arr[sorted_indices]

    adjusted_p = np.zeros(n)
    for i in range(n):
        rank = i + 1
        adjusted_p[i] = min(1.0, sorted_p[i] * n / rank)

    # Enforce monotonicity in reverse order: p_adj[i] = min(p_adj[i], p_adj[i+1])
    for i in range(n - 2, -1, -1):
        adjusted_p[i] = min(adjusted_p[i], adjusted_p[i + 1])

    # Restore original input ordering
    final_p = np.zeros(n)
    final_p[sorted_indices] = adjusted_p
    return np.clip(final_p, 0.0, 1.0)


def compute_dunn_posthoc(
    df: pd.DataFrame,
    val_col: str,
    group_col: str = "cluster_id",
) -> pd.DataFrame:
    """Performs Dunn's non-parametric all-pairs post-hoc test with exact tie correction.

    Args:
        df: DataFrame containing the data.
        val_col: Target variable column name.
        group_col: Cluster assignment column name.

    Returns:
        DataFrame of pairwise comparisons with z-statistics and raw p-values.
    """
    groups = sorted(df[group_col].unique())
    N = len(df)
    if len(groups) < 2:
        raise ValueError(f"Need at least 2 groups for Dunn post-hoc test, found {len(groups)}")

    # Rank all observations across all groups
    ranks = rankdata(df[val_col].values)
    df_temp = df.copy()
    df_temp["_rank"] = ranks

    # Calculate tie correction factor
    _, counts = np.unique(df[val_col].values, return_counts=True)
    tie_sum = float(np.sum(counts**3 - counts))
    tie_corr = tie_sum / (12.0 * (N - 1)) if N > 1 else 0.0

    mean_ranks = {g: float(df_temp[df_temp[group_col] == g]["_rank"].mean()) for g in groups}
    n_counts = {g: int((df_temp[group_col] == g).sum()) for g in groups}

    records = []
    for i in range(len(groups)):
        for j in range(i + 1, len(groups)):
            g1, g2 = groups[i], groups[j]
            n1, n2 = n_counts[g1], n_counts[g2]
            mr1, mr2 = mean_ranks[g1], mean_ranks[g2]

            # Dunn standard error with tie correction
            variance = (N * (N + 1) / 12.0 - tie_corr) * (1.0 / n1 + 1.0 / n2)
            se = np.sqrt(max(1e-12, variance))
            z = (mr1 - mr2) / se
            p_val = float(2.0 * (1.0 - norm.cdf(abs(z))))

            records.append({
                "target": val_col,
                "cluster_a": int(g1),
                "cluster_b": int(g2),
                "n_a": n1,
                "n_b": n2,
                "mean_rank_a": round(mr1, 4),
                "mean_rank_b": round(mr2, 4),
                "z_statistic": round(float(z), 4),
                "raw_p": round(float(p_val), 8),
            })

    return pd.DataFrame(records)


def run_pairwise_validation(
    df: pd.DataFrame,
    targets: list[str],
    group_col: str = "cluster_id",
    alpha: float = 0.05,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Runs complete Dunn post-hoc pairwise validation, effect sizes, and FDR correction.

    Args:
        df: DataFrame containing patient assignments and targets.
        targets: List of target variables to evaluate.
        group_col: Cluster column name.
        alpha: Significance threshold (default 0.05).

    Returns:
        Tuple of (pairwise_statistics_df, effect_sizes_df).
    """
    pairwise_records = []
    effect_records = []

    for target in targets:
        dunn_df = compute_dunn_posthoc(df, target, group_col=group_col)

        for _, row in dunn_df.iterrows():
            c_a = int(row["cluster_a"])
            c_b = int(row["cluster_b"])
            n_a = int(row["n_a"])
            n_b = int(row["n_b"])
            raw_p = float(row["raw_p"])
            z_stat = float(row["z_statistic"])

            sub_a = df[df[group_col] == c_a][target].values
            sub_b = df[df[group_col] == c_b][target].values

            med_a = float(np.median(sub_a))
            med_b = float(np.median(sub_b))
            mean_a = float(np.mean(sub_a))
            mean_b = float(np.mean(sub_b))

            # Cliff's delta calculation
            cd_res = compute_cliffs_delta(sub_a, sub_b, alpha=alpha)
            delta = cd_res["cliffs_delta"]
            ci_low = cd_res["ci_lower"]
            ci_high = cd_res["ci_upper"]
            magnitude = cd_res["magnitude"]

            # Effect direction from data
            if med_a > med_b:
                direction = f"Cluster {c_a} > Cluster {c_b}"
            elif med_b > med_a:
                direction = f"Cluster {c_b} > Cluster {c_a}"
            else:
                if mean_a > mean_b:
                    direction = f"Cluster {c_a} > Cluster {c_b} (by mean)"
                elif mean_b > mean_a:
                    direction = f"Cluster {c_b} > Cluster {c_a} (by mean)"
                else:
                    direction = "Cluster A == Cluster B"

            pairwise_records.append({
                "target": target,
                "cluster_a": c_a,
                "cluster_b": c_b,
                "n_a": n_a,
                "n_b": n_b,
                "median_a": round(med_a, 4),
                "median_b": round(med_b, 4),
                "mean_a": round(mean_a, 4),
                "mean_b": round(mean_b, 4),
                "z_statistic": z_stat,
                "cliffs_delta": delta,
                "ci_lower_95": ci_low,
                "ci_upper_95": ci_high,
                "magnitude": magnitude,
                "direction": direction,
                "raw_p": raw_p,
            })

            effect_records.append({
                "target": target,
                "cluster_pair": f"Cluster {c_a} vs Cluster {c_b}",
                "n_a": n_a,
                "n_b": n_b,
                "cliffs_delta": delta,
                "ci_lower_95": ci_low,
                "ci_upper_95": ci_high,
                "magnitude": magnitude,
                "direction": direction,
            })

    pairwise_df = pd.DataFrame(pairwise_records)
    effect_df = pd.DataFrame(effect_records)

    # Apply both Target-wise FDR and Global FDR adjustments
    # 1. Target-wise FDR (m=3 per target)
    pairwise_df["target_fdr_p"] = 0.0
    for target in targets:
        mask = pairwise_df["target"] == target
        pairwise_df.loc[mask, "target_fdr_p"] = apply_fdr_bh(pairwise_df.loc[mask, "raw_p"].values)

    # 2. Global FDR across all pairwise comparisons
    pairwise_df["global_fdr_p"] = apply_fdr_bh(pairwise_df["raw_p"].values)

    # Round p-values
    pairwise_df["target_fdr_p"] = pairwise_df["target_fdr_p"].round(6)
    pairwise_df["global_fdr_p"] = pairwise_df["global_fdr_p"].round(6)

    # Primary significance flag using target-wise FDR (standard post-hoc convention)
    pairwise_df["significant_fdr"] = pairwise_df["target_fdr_p"] < alpha
    pairwise_df["significant_global_fdr"] = pairwise_df["global_fdr_p"] < alpha

    return pairwise_df, effect_df


def run_categorical_validation(
    df: pd.DataFrame,
    target_col: str = "is_ra",
    group_col: str = "cluster_id",
) -> dict[str, Any]:
    """Evaluates categorical target distribution across clusters via Chi-Square / Fisher test.

    Args:
        df: DataFrame containing patient data.
        target_col: Categorical variable (e.g. 'is_ra').
        group_col: Cluster assignment column.

    Returns:
        Dictionary of contingency table, chi2 stat, p-value, and proportions.
    """
    contingency = pd.crosstab(df[group_col], df[target_col])
    chi2_res = chi2_contingency(contingency.to_numpy())
    chi2_stat = float(np.asarray(chi2_res[0]).item())
    p_val = float(np.asarray(chi2_res[1]).item())
    dof = int(np.asarray(chi2_res[2]).item())

    cluster_counts = df[group_col].value_counts().to_dict()
    ra_counts = df[df[target_col] == 1][group_col].value_counts().to_dict()
    control_counts = df[df[target_col] == 0][group_col].value_counts().to_dict()

    summary = {
        "target": target_col,
        "chi2_statistic": round(chi2_stat, 4),
        "degrees_of_freedom": dof,
        "raw_p": round(p_val, 6),
        "contingency_table": contingency.to_dict(),
        "cluster_ra_counts": {f"Cluster {k}": ra_counts.get(k, 0) for k in sorted(cluster_counts.keys())},
        "cluster_control_counts": {f"Cluster {k}": control_counts.get(k, 0) for k in sorted(cluster_counts.keys())},
        "significant": bool(p_val < 0.05),
    }
    return summary


def run_sensitivity_pairwise_validation(
    primary_df: pd.DataFrame,
    sensitivity_df: pd.DataFrame,
    targets: list[str],
    group_col: str = "cluster_id",
    alpha: float = 0.05,
) -> pd.DataFrame:
    """Compares pairwise post-hoc statistics between Primary and Sensitivity cohorts.

    Args:
        primary_df: Primary cohort patient dataframe.
        sensitivity_df: Sensitivity cohort patient dataframe.
        targets: List of target variables.
        group_col: Cluster column name.
        alpha: Significance threshold.

    Returns:
        Comparative DataFrame tracking delta changes and decision concordance.
    """
    prim_pairs, _ = run_pairwise_validation(primary_df, targets, group_col=group_col, alpha=alpha)
    sens_pairs, _ = run_pairwise_validation(sensitivity_df, targets, group_col=group_col, alpha=alpha)

    records = []
    for idx in range(len(prim_pairs)):
        p_row = prim_pairs.iloc[idx]
        s_row = sens_pairs.iloc[idx]

        target = p_row["target"]
        pair_str = f"Cluster {p_row['cluster_a']} vs Cluster {p_row['cluster_b']}"

        p_delta = p_row["cliffs_delta"]
        s_delta = s_row["cliffs_delta"]
        p_fdr = p_row["target_fdr_p"]
        s_fdr = s_row["target_fdr_p"]
        p_sig = p_row["significant_fdr"]
        s_sig = s_row["significant_fdr"]

        concordant = (p_sig == s_sig) and (p_row["direction"] == s_row["direction"])

        records.append({
            "target": target,
            "cluster_pair": pair_str,
            "primary_delta": p_delta,
            "sensitivity_delta": s_delta,
            "delta_diff": round(abs(p_delta - s_delta), 4),
            "primary_fdr_p": p_fdr,
            "sensitivity_fdr_p": s_fdr,
            "primary_significant": p_sig,
            "sensitivity_significant": s_sig,
            "direction_primary": p_row["direction"],
            "direction_sensitivity": s_row["direction"],
            "decisions_concordant": concordant,
        })

    return pd.DataFrame(records)
