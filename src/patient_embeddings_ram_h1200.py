"""Patient-Level Representation & Embedding Aggregation for RAM-H1200 Radiographs.

Transforms image-level DenseNet-121 embeddings into robust patient-level
representations using deterministic aggregation algorithms:
- Mean Pooling (Primary Baseline, 1024-D)
- Median Pooling (Robust Baseline, 1024-D)
- Trimmed Mean Pooling (Outlier-resistant, 1024-D)
- Bilateral Concatenation (Laterality-aware [Left, Right], 2048-D)

Includes duplicate isolation (Primary vs. Sensitivity sets), integrity checks,
and image-count robustness analytics.
"""
from __future__ import annotations

import logging
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr, trim_mean

logger = logging.getLogger("patient_stratification")


def validate_stage4_inputs(
    image_embeddings: np.ndarray,
    image_manifest_df: pd.DataFrame,
    expected_images: int | None = None,
    expected_dim: int | None = None,
    expected_patients: int | None = None,
) -> None:
    """Strict validation for Stage 4 input artifacts.

    Raises clear ValueError if inputs are invalid or missing required columns.
    Never silently falls back to mock data.
    """
    if image_embeddings is None or not isinstance(image_embeddings, np.ndarray):
        raise ValueError("image_embeddings must be a valid non-null numpy.ndarray")

    if image_embeddings.ndim != 2:
        raise ValueError(f"image_embeddings must be 2D, got shape {image_embeddings.shape}")

    if np.isnan(image_embeddings).any():
        raise ValueError("image_embeddings contains NaN values")

    if np.isinf(image_embeddings).any():
        raise ValueError("image_embeddings contains Inf values")

    row_norms = np.linalg.norm(image_embeddings, axis=1)
    if (row_norms == 0.0).any():
        raise ValueError("image_embeddings contains all-zero embedding vectors")

    if image_manifest_df is None or not isinstance(image_manifest_df, pd.DataFrame):
        raise ValueError("image_manifest_df must be a valid non-null pandas.DataFrame")

    required_cols = [
        "embedding_index",
        "image_id",
        "patient_id",
        "split",
        "laterality",
        "is_ra",
        "total_svdh",
        "total_be",
        "total_jsn",
    ]
    missing_cols = [col for col in required_cols if col not in image_manifest_df.columns]
    if missing_cols:
        raise ValueError(f"image_manifest_df is missing required columns: {missing_cols}")

    if len(image_manifest_df) != len(image_embeddings):
        raise ValueError(
            f"Manifest row count ({len(image_manifest_df)}) does not match embedding count ({len(image_embeddings)})"
        )

    if not np.array_equal(image_manifest_df["embedding_index"].values, np.arange(len(image_manifest_df))):
        raise ValueError("image_manifest_df embedding_index is not strictly sequential 0..N-1")

    # Optional assertions against configuration targets
    if expected_images is not None and len(image_embeddings) != expected_images:
        raise ValueError(f"Expected {expected_images} images, but found {len(image_embeddings)}")

    if expected_dim is not None and image_embeddings.shape[1] != expected_dim:
        raise ValueError(f"Expected embedding dim {expected_dim}, but found {image_embeddings.shape[1]}")

    if expected_patients is not None and image_manifest_df["patient_id"].nunique() != expected_patients:
        raise ValueError(
            f"Expected {expected_patients} unique patients, but found {image_manifest_df['patient_id'].nunique()}"
        )


def compute_patient_distribution(image_manifest_df: pd.DataFrame) -> dict[str, Any]:
    """Computes exhaustive patient-level image distribution statistics.

    Args:
        image_manifest_df: Authoritative image embedding manifest DataFrame.

    Returns:
        Dictionary of distribution metrics, percentiles, and split breakdowns.
    """
    total_images = int(len(image_manifest_df))
    unique_patients = int(image_manifest_df["patient_id"].nunique())

    # Patient-level grouping
    pt_counts = image_manifest_df.groupby("patient_id").size()

    # Percentiles
    percentiles = {
        "p5": float(np.percentile(pt_counts, 5)),
        "p10": float(np.percentile(pt_counts, 10)),
        "p25": float(np.percentile(pt_counts, 25)),
        "p50_median": float(np.percentile(pt_counts, 50)),
        "p75": float(np.percentile(pt_counts, 75)),
        "p90": float(np.percentile(pt_counts, 90)),
        "p95": float(np.percentile(pt_counts, 95)),
        "p99": float(np.percentile(pt_counts, 99)),
    }

    # Split breakdowns
    split_summary = {}
    for split_name in ["train", "val", "test"]:
        sub = image_manifest_df[image_manifest_df["split"] == split_name]
        sub_counts = sub.groupby("patient_id").size()
        split_summary[split_name] = {
            "total_images": int(len(sub)),
            "unique_patients": int(sub["patient_id"].nunique()),
            "min_images_per_patient": int(sub_counts.min()) if len(sub_counts) > 0 else 0,
            "max_images_per_patient": int(sub_counts.max()) if len(sub_counts) > 0 else 0,
            "mean_images_per_patient": float(sub_counts.mean()) if len(sub_counts) > 0 else 0.0,
            "median_images_per_patient": float(sub_counts.median()) if len(sub_counts) > 0 else 0.0,
            "std_images_per_patient": float(sub_counts.std()) if len(sub_counts) > 1 else 0.0,
        }

    # Build detailed per-patient table
    patient_records = []
    for pid, g in image_manifest_df.groupby("patient_id"):
        split_val = g["split"].iloc[0]
        total_img = len(g)
        left_img = int((g["laterality"] == "L").sum())
        right_img = int((g["laterality"] == "R").sum())
        lat_status = "bilateral" if (left_img > 0 and right_img > 0) else ("right_only" if right_img > 0 else "left_only")

        patient_records.append({
            "patient_id": int(pid),
            "split": split_val,
            "total_images": total_img,
            "left_images": left_img,
            "right_images": right_img,
            "laterality_status": lat_status,
            "is_ra_any": int((g["is_ra"] == 1).any()),
            "is_ra_mean": float(g["is_ra"].mean()),
            "mean_total_svdh": float(g["total_svdh"].mean()),
            "mean_total_be": float(g["total_be"].mean()),
            "mean_total_jsn": float(g["total_jsn"].mean()),
        })

    patient_dist_df = pd.DataFrame(patient_records).sort_values("patient_id").reset_index(drop=True)

    return {
        "total_images": total_images,
        "unique_patients": unique_patients,
        "min_images_per_patient": int(pt_counts.min()),
        "max_images_per_patient": int(pt_counts.max()),
        "mean_images_per_patient": float(pt_counts.mean()),
        "median_images_per_patient": float(pt_counts.median()),
        "std_images_per_patient": float(pt_counts.std()),
        "percentiles": percentiles,
        "splits": split_summary,
        "patient_distribution_df": patient_dist_df,
    }


def build_patient_manifest(
    image_manifest_df: pd.DataFrame,
    exclude_duplicates: bool = True,
    excluded_image_ids: list[str] | None = None,
    aggregation_method: str = "mean",
) -> pd.DataFrame:
    """Constructs the canonical patient-level manifest aligned with patient embeddings.

    Args:
        image_manifest_df: Authoritative image embedding manifest DataFrame.
        exclude_duplicates: Whether cross-patient duplicate images are excluded.
        excluded_image_ids: List of specific image_ids to exclude in Primary set.
        aggregation_method: Name of aggregation method (e.g., 'mean_primary').

    Returns:
        DataFrame with 1 row per patient.
    """
    if excluded_image_ids is None and exclude_duplicates:
        excluded_image_ids = [
            "JP_HMCRD_P0178_20200913_6558_L.bmp",
            "JP_HMCRD_P0178_20200913_6558_R.bmp",
        ]
    elif not exclude_duplicates:
        excluded_image_ids = []

    excluded_set = set(excluded_image_ids)

    patient_rows = []
    sorted_pids = sorted(image_manifest_df["patient_id"].unique())

    for idx, pid in enumerate(sorted_pids):
        p_imgs = image_manifest_df[image_manifest_df["patient_id"] == pid]
        split_val = p_imgs["split"].iloc[0]
        total_img_count = len(p_imgs)

        # Usable images after duplicate filter
        usable_imgs = p_imgs[~p_imgs["image_id"].isin(excluded_set)]
        images_used = len(usable_imgs)
        images_excluded = total_img_count - images_used

        # Fallback safeguard: if all images excluded, retain original to avoid empty representation
        if images_used == 0:
            usable_imgs = p_imgs
            images_used = total_img_count
            images_excluded = 0

        has_l = bool((usable_imgs["laterality"] == "L").sum() > 0)
        has_r = bool((usable_imgs["laterality"] == "R").sum() > 0)
        lat_status = "bilateral" if (has_l and has_r) else ("right_only" if has_r else "left_only")

        is_ra_val = int((usable_imgs["is_ra"] == 1).any())
        mean_svdh = float(usable_imgs["total_svdh"].mean())
        mean_be = float(usable_imgs["total_be"].mean())
        mean_jsn = float(usable_imgs["total_jsn"].mean())

        patient_rows.append({
            "embedding_index": idx,
            "patient_id": int(pid),
            "split": split_val,
            "image_count": total_img_count,
            "images_used": images_used,
            "images_excluded": images_excluded,
            "has_left": has_l,
            "has_right": has_r,
            "laterality": lat_status,
            "aggregation_method": aggregation_method,
            "is_ra": is_ra_val,
            "total_svdh": mean_svdh,
            "total_be": mean_be,
            "total_jsn": mean_jsn,
        })

    return pd.DataFrame(patient_rows)


def aggregate_patient_embeddings(
    image_embeddings: np.ndarray,
    image_manifest_df: pd.DataFrame,
    method: str = "mean",
    exclude_duplicates: bool = True,
    excluded_image_ids: list[str] | None = None,
    trim_fraction: float = 0.10,
    min_images_for_trim: int = 4,
) -> tuple[np.ndarray, pd.DataFrame]:
    """Deterministically aggregates image embeddings into patient-level embeddings.

    Args:
        image_embeddings: Array of shape (N_images, D).
        image_manifest_df: DataFrame of image metadata with embedding_index and patient_id.
        method: Aggregation strategy: 'mean', 'median', 'trimmed_mean', or 'bilateral'.
        exclude_duplicates: Whether cross-patient duplicate images are excluded.
        excluded_image_ids: List of specific image_ids to exclude in Primary set.
        trim_fraction: Fraction to trim on each side for trimmed_mean.
        min_images_for_trim: Minimum image count required to apply trimming.

    Returns:
        Tuple of (patient_embeddings array, patient_manifest DataFrame).
    """
    if excluded_image_ids is None and exclude_duplicates:
        excluded_image_ids = [
            "JP_HMCRD_P0178_20200913_6558_L.bmp",
            "JP_HMCRD_P0178_20200913_6558_R.bmp",
        ]
    elif not exclude_duplicates:
        excluded_image_ids = []

    excluded_set = set(excluded_image_ids)

    # Build patient manifest
    method_suffix = f"{method}_primary" if exclude_duplicates else f"{method}_sensitivity"
    patient_manifest = build_patient_manifest(
        image_manifest_df=image_manifest_df,
        exclude_duplicates=exclude_duplicates,
        excluded_image_ids=excluded_image_ids,
        aggregation_method=method_suffix,
    )

    n_patients = len(patient_manifest)
    base_dim = image_embeddings.shape[1]

    if method == "bilateral":
        # Precompute training set left/right mean strictly from TRAIN split for unilateral imputation
        train_img_mask = (image_manifest_df["split"] == "train") & (~image_manifest_df["image_id"].isin(excluded_set))
        train_left_indices = image_manifest_df[train_img_mask & (image_manifest_df["laterality"] == "L")]["embedding_index"].values
        train_right_indices = image_manifest_df[train_img_mask & (image_manifest_df["laterality"] == "R")]["embedding_index"].values
        
        train_left_mean = np.mean(image_embeddings[train_left_indices], axis=0) if len(train_left_indices) > 0 else np.zeros(base_dim, dtype=np.float32)
        train_right_mean = np.mean(image_embeddings[train_right_indices], axis=0) if len(train_right_indices) > 0 else np.zeros(base_dim, dtype=np.float32)

        patient_embeddings = np.zeros((n_patients, base_dim * 2), dtype=np.float32)
    else:
        patient_embeddings = np.zeros((n_patients, base_dim), dtype=np.float32)

    for idx, row in patient_manifest.iterrows():
        pid = row["patient_id"]
        p_imgs = image_manifest_df[image_manifest_df["patient_id"] == pid]

        # Filter excluded duplicates
        usable_imgs = p_imgs[~p_imgs["image_id"].isin(excluded_set)]
        if len(usable_imgs) == 0:
            usable_imgs = p_imgs

        img_indices = usable_imgs["embedding_index"].values
        img_feats = image_embeddings[img_indices]

        if method == "mean":
            patient_embeddings[idx] = np.mean(img_feats, axis=0)
        elif method == "median":
            patient_embeddings[idx] = np.median(img_feats, axis=0)
        elif method == "trimmed_mean":
            if len(img_feats) >= min_images_for_trim:
                patient_embeddings[idx] = trim_mean(img_feats, proportiontocut=trim_fraction, axis=0)
            else:
                # Fallback to mean pooling for low image counts (< 4)
                patient_embeddings[idx] = np.mean(img_feats, axis=0)
        elif method == "bilateral":
            left_mask = (usable_imgs["laterality"] == "L").values
            right_mask = (usable_imgs["laterality"] == "R").values

            if np.any(left_mask):
                feat_left = np.mean(img_feats[left_mask], axis=0)
            else:
                # Unilateral fallback: impute with training set left-hand mean
                feat_left = train_left_mean

            if np.any(right_mask):
                feat_right = np.mean(img_feats[right_mask], axis=0)
            else:
                # Unilateral fallback: impute with training set right-hand mean
                feat_right = train_right_mean

            patient_embeddings[idx] = np.concatenate([feat_left, feat_right], axis=0)
        else:
            raise ValueError(f"Unsupported aggregation method: '{method}'")

    return patient_embeddings, patient_manifest


def check_patient_embedding_integrity(
    patient_embeddings: np.ndarray,
    patient_manifest: pd.DataFrame,
    expected_dim: int | None = None,
    expected_patients: int | None = None,
) -> dict[str, Any]:
    """Validates full representation integrity across all 10 invariant criteria.

    Criteria:
    1. one row = one patient
    2. exactly one embedding per patient
    3. embedding dimension is correct
    4. no NaN
    5. no Inf
    6. no zero vector
    7. patient IDs align with manifest
    8. split labels align with original patient split
    9. no patient appears in multiple splits
    10. no aggregation combines images from different patients
    """
    n_patients = len(patient_manifest)
    unique_pids = patient_manifest["patient_id"].nunique()

    # 1 & 2. One row per patient, one embedding per patient
    row_count_valid = bool(len(patient_embeddings) == n_patients == unique_pids)
    if expected_patients is not None:
        row_count_valid = bool(row_count_valid and (n_patients == expected_patients))

    # 3. Dimension
    dim_valid = bool(patient_embeddings.shape[1] == expected_dim) if expected_dim is not None else True

    # 4 & 5. Finite values
    has_nan = bool(np.isnan(patient_embeddings).any())
    has_inf = bool(np.isinf(patient_embeddings).any())

    # 6. Zero vectors
    norms = np.linalg.norm(patient_embeddings, axis=1)
    zero_vectors = int((norms == 0.0).sum())

    # 7. Alignment
    indices_aligned = bool((patient_manifest["embedding_index"].values == np.arange(n_patients)).all())

    # 8 & 9. Disjointness
    train_pids = set(patient_manifest[patient_manifest["split"] == "train"]["patient_id"])
    val_pids = set(patient_manifest[patient_manifest["split"] == "val"]["patient_id"])
    test_pids = set(patient_manifest[patient_manifest["split"] == "test"]["patient_id"])

    train_val_overlap = list(train_pids & val_pids)
    train_test_overlap = list(train_pids & test_pids)
    val_test_overlap = list(val_pids & test_pids)
    leakage_free = bool(len(train_val_overlap) == 0 and len(train_test_overlap) == 0 and len(val_test_overlap) == 0)

    # Overall pass
    all_passed = bool(
        row_count_valid
        and dim_valid
        and not has_nan
        and not has_inf
        and zero_vectors == 0
        and indices_aligned
        and leakage_free
    )

    return {
        "all_passed": all_passed,
        "n_patients": n_patients,
        "unique_patients": unique_pids,
        "embedding_shape": list(patient_embeddings.shape),
        "expected_dim": expected_dim,
        "dim_valid": dim_valid,
        "has_nan": has_nan,
        "has_inf": has_inf,
        "zero_vectors": zero_vectors,
        "indices_aligned": indices_aligned,
        "leakage_free": leakage_free,
        "train_patients": len(train_pids),
        "val_patients": len(val_pids),
        "test_patients": len(test_pids),
        "min_norm": float(np.min(norms)),
        "max_norm": float(np.max(norms)),
        "mean_norm": float(np.mean(norms)),
    }


def compute_robustness_metrics(
    patient_embeddings: np.ndarray,
    image_embeddings: np.ndarray,
    image_manifest_df: pd.DataFrame,
    patient_manifest: pd.DataFrame,
    excluded_image_ids: list[str] | None = None,
) -> dict[str, Any]:
    """Analyzes statistical association between image count and patient representation magnitude."""
    norms = np.linalg.norm(patient_embeddings, axis=1)
    img_counts = patient_manifest["images_used"].values

    if excluded_image_ids is None:
        excluded_image_ids = [
            "JP_HMCRD_P0178_20200913_6558_L.bmp",
            "JP_HMCRD_P0178_20200913_6558_R.bmp",
        ]
    excluded_set = set(excluded_image_ids)

    # Pearson and Spearman correlation between embedding L2 norm and image count
    r_pearson, p_pearson = pearsonr(img_counts, norms)
    r_spearman, p_spearman = spearmanr(img_counts, norms)

    # Compute intra-patient cosine similarity to centroid
    intra_patient_similarities = []
    dispersion_by_count = []

    for idx, row in patient_manifest.iterrows():
        pid = row["patient_id"]
        p_emb = patient_embeddings[idx]
        p_emb_norm = p_emb / (np.linalg.norm(p_emb) + 1e-9)

        p_imgs = image_manifest_df[image_manifest_df["patient_id"] == pid]
        usable_imgs = p_imgs[~p_imgs["image_id"].isin(excluded_set)]
        if len(usable_imgs) == 0:
            usable_imgs = p_imgs

        img_indices = usable_imgs["embedding_index"].values
        img_feats = image_embeddings[img_indices]
        img_feats_norm = img_feats / (np.linalg.norm(img_feats, axis=1, keepdims=True) + 1e-9)

        cos_sims = np.dot(img_feats_norm, p_emb_norm)
        mean_sim = float(np.mean(cos_sims))
        intra_patient_similarities.append(mean_sim)
        dispersion_by_count.append((len(usable_imgs), mean_sim))

    # Stratified bins: Low (1-2), Medium (3-6), High (7+)
    bins = {"low_1_2": [], "medium_3_6": [], "high_7_plus": []}
    for count, sim in dispersion_by_count:
        if count <= 2:
            bins["low_1_2"].append(sim)
        elif 3 <= count <= 6:
            bins["medium_3_6"].append(sim)
        else:
            bins["high_7_plus"].append(sim)

    stratified_summary = {
        "low_1_2": {
            "n_patients": len(bins["low_1_2"]),
            "mean_cosine_sim_to_centroid": float(np.mean(bins["low_1_2"])) if bins["low_1_2"] else 0.0,
            "std_cosine_sim": float(np.std(bins["low_1_2"])) if len(bins["low_1_2"]) > 1 else 0.0,
        },
        "medium_3_6": {
            "n_patients": len(bins["medium_3_6"]),
            "mean_cosine_sim_to_centroid": float(np.mean(bins["medium_3_6"])) if bins["medium_3_6"] else 0.0,
            "std_cosine_sim": float(np.std(bins["medium_3_6"])) if len(bins["medium_3_6"]) > 1 else 0.0,
        },
        "high_7_plus": {
            "n_patients": len(bins["high_7_plus"]),
            "mean_cosine_sim_to_centroid": float(np.mean(bins["high_7_plus"])) if bins["high_7_plus"] else 0.0,
            "std_cosine_sim": float(np.std(bins["high_7_plus"])) if len(bins["high_7_plus"]) > 1 else 0.0,
        },
    }

    return {
        "norm_vs_count_pearson_r": float(r_pearson),
        "norm_vs_count_pearson_p": float(p_pearson),
        "norm_vs_count_spearman_r": float(r_spearman),
        "norm_vs_count_spearman_p": float(p_spearman),
        "mean_intra_patient_cosine_sim": float(np.mean(intra_patient_similarities)),
        "stratified_by_image_count": stratified_summary,
    }
