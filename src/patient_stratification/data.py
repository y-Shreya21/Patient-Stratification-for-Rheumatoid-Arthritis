"""Data loading and dataset generation for patient stratification."""

import os
from pathlib import Path
from typing import List, Union
import numpy as np
import pandas as pd
from PIL import Image
import torch
from torch.utils.data import Dataset


def resolve_path(rel: str, root: str) -> str:
    """Robust path resolver for image paths.

    - strips leading folder fragments
    - checks various candidate subdirectories under root
    - falls back to search in root if not found
    """
    rel_str = str(rel).lstrip("./")
    if "MURA-v1.1/" in rel_str:
        rel_str = rel_str.split("MURA-v1.1/")[-1]
    if rel_str.startswith("/"):
        rel_str = rel_str.lstrip("/")

    candidates = [
        os.path.join(root, rel_str),
        os.path.join(root, "train", rel_str),
        os.path.join(root, "valid", rel_str),
    ]
    for c in candidates:
        if os.path.exists(c):
            return c

    # Last attempt: search inside root for the filename
    filename = os.path.basename(rel_str)
    for p in Path(root).rglob(filename):
        return str(p)

    return candidates[0]


class ImageDataset(Dataset):
    """PyTorch Dataset for loading images from CSV paths."""

    def __init__(self, df: pd.DataFrame, root_dir: str, transform=None):
        self.df = df
        self.root_dir = root_dir
        self.transform = transform
        self.paths = df.iloc[:, 0].astype(str).tolist()

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, idx: int):
        p = self.paths[idx]
        rp = resolve_path(p, self.root_dir)
        try:
            img = Image.open(rp).convert("RGB")
        except Exception as e:
            raise FileNotFoundError(f"Failed to load image: {rp}. Error: {e}")

        if self.transform:
            img = self.transform(img)

        # Derive patient ID from path
        parts = Path(rp).parts
        pid = None
        for part in parts:
            if part.lower().startswith("patient"):
                pid = part
                break
        if pid is None:
            pid = Path(rp).parent.name

        return img, rp, pid


def generate_clinical_data(patient_ids: List[str], seed: int = 42) -> pd.DataFrame:
    """Generate synthetic clinical and comorbidity features for patients.

    Replicates the exact logic from features.ipynb.
    """
    state = np.random.get_state()
    try:
        np.random.seed(seed)
        n = len(patient_ids)
        df_clin = pd.DataFrame({"patient_id": patient_ids})

        # Continuous scores (0-10): pain, stiffness, fatigue
        pain = np.clip(np.random.normal(loc=4.0, scale=2.5, size=n), 0, 10)
        stiffness = np.clip(np.random.normal(loc=3.5, scale=2.2, size=n), 0, 10)
        fatigue = np.clip(np.random.normal(loc=3.0, scale=2.5, size=n), 0, 10)

        # High pain -> higher stiffness/fatigue correlation
        high_pain_idx = np.random.choice(n, size=int(0.2 * n), replace=False)
        stiffness[high_pain_idx] += np.random.uniform(1.5, 3.5, size=len(high_pain_idx))
        fatigue[high_pain_idx] += np.random.uniform(1.0, 3.0, size=len(high_pain_idx))

        df_clin["pain_level"] = np.round(pain, 1)
        df_clin["stiffness"] = np.round(stiffness, 1)
        df_clin["fatigue"] = np.round(fatigue, 1)

        # Binary comorbidities
        df_clin["htn"] = (np.random.rand(n) < 0.25).astype(int)
        df_clin["diabetes"] = (np.random.rand(n) < 0.10).astype(int)
        df_clin["obesity"] = (np.random.rand(n) < 0.20).astype(int)
        df_clin["depression"] = (np.random.rand(n) < 0.15).astype(int)
        df_clin["smoker"] = (np.random.rand(n) < 0.18).astype(int)

        # Ordinal disease duration
        dur = np.random.exponential(scale=5.0, size=n)
        dur = np.clip(dur, 0, 20)
        df_clin["disease_duration_years"] = np.round(dur, 1)

        return df_clin
    finally:
        np.random.set_state(state)


def generate_mock_dataset(
    dest_dir: Union[str, Path], num_patients: int = 5, images_per_patient: int = 2
) -> None:
    """Generate a small mock MURA dataset for pipeline testing and verification."""
    dest_path = Path(dest_dir)
    dest_path.mkdir(parents=True, exist_ok=True)

    train_dir = dest_path / "train"
    valid_dir = dest_path / "valid"
    train_dir.mkdir(parents=True, exist_ok=True)
    valid_dir.mkdir(parents=True, exist_ok=True)

    train_paths = []
    valid_paths = []

    def create_dummy_image(img_file: Path):
        img_file.parent.mkdir(parents=True, exist_ok=True)
        img = Image.new("RGB", (224, 224), color=(128, 128, 128))
        img.save(img_file)

    for i in range(1, num_patients + 1):
        patient_id = f"patient{i:05d}"

        # Generate train images
        for j in range(1, images_per_patient + 1):
            img_path = (
                train_dir
                / "XR_SHOULDER"
                / patient_id
                / "study1_positive"
                / f"image{j}.png"
            )
            create_dummy_image(img_path)
            # Use format relative to root for CSV (like in MURA)
            train_paths.append(
                f"MURA-v1.1/train/XR_SHOULDER/{patient_id}/study1_positive/image{j}.png"
            )

        # Generate valid images
        for j in range(1, images_per_patient + 1):
            img_path = (
                valid_dir
                / "XR_SHOULDER"
                / patient_id
                / "study1_positive"
                / f"image{j}.png"
            )
            create_dummy_image(img_path)
            valid_paths.append(
                f"MURA-v1.1/valid/XR_SHOULDER/{patient_id}/study1_positive/image{j}.png"
            )

    pd.DataFrame(train_paths).to_csv(
        dest_path / "train_image_paths.csv", index=False, header=False
    )
    pd.DataFrame(valid_paths).to_csv(
        dest_path / "valid_image_paths.csv", index=False, header=False
    )


def load_image_paths_csv(csv_path: str) -> pd.DataFrame:
    """Robustly load image path CSVs, handling optional headers."""
    df = pd.read_csv(csv_path, header=None)
    if df.shape[0] > 0 and str(df.iloc[0, 0]).strip() in ["image_path", "path"]:
        df = df.iloc[1:].reset_index(drop=True)
    return df
