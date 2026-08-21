"""Dataset class and utilities for loading MURA images, validating paths, and generating mock data."""

import os
from pathlib import Path
from typing import Tuple, Union
import numpy as np
import pandas as pd
from PIL import Image
import torch
from torch.utils.data import Dataset
from torchvision import transforms


def safe_resolve_path(root: Union[str, Path], relative_path: Union[str, Path]) -> Path:
    """Resolve relative_path against root, preventing directory traversal attacks."""
    root_path = Path(root).resolve()
    
    # Strip root directory name or MURA-v1.1 prefix if present in relative_path
    rel_path_obj = Path(relative_path)
    if rel_path_obj.parts and rel_path_obj.parts[0] in ["MURA-v1.1", root_path.name]:
        relative_path = os.path.join(*rel_path_obj.parts[1:])
        
    # Resolve the candidate path
    candidate_path = Path(root_path / relative_path).resolve()
    
    # Check if the candidate path is indeed within root_path
    try:
        candidate_path.relative_to(root_path)
    except ValueError as e:
        raise ValueError(
            f"Security Violation: Path traversal detected! Candidate path '{candidate_path}' "
            f"is outside root directory '{root_path}'."
        ) from e
        
    return candidate_path


def load_image_paths_csv(csv_path: str) -> pd.DataFrame:
    """Load image paths from a MURA CSV file."""
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"Image path CSV not found at: {csv_path}")
    
    # MURA CSVs do not have headers by default
    df = pd.read_csv(csv_path, header=None, names=["path"])
    return df


class ImageDataset(Dataset):
    """PyTorch Dataset for loading MURA X-Ray images."""

    def __init__(self, df: pd.DataFrame, root_dir: str, transform=None):
        """
        Args:
            df: DataFrame containing image paths in a column named 'path'
            root_dir: Root directory where images are located
            transform: Optional PyTorch transforms to be applied on images
        """
        self.df = df.copy()
        self.root_dir = root_dir
        self.transform = transform

        # Parse relative paths, patient IDs, study IDs, and labels
        self.image_paths = self.df["path"].tolist()
        self.patient_ids = []
        self.study_ids = []
        self.labels = []

        for p in self.image_paths:
            parts = Path(p).parts
            
            # Extract patient ID (e.g., patient00001)
            # Paths look like: MURA-v1.1/train/XR_SHOULDER/patient00001/study1_positive/image1.png
            patient_id = "unknown"
            for part in parts:
                if "patient" in part:
                    patient_id = part
                    break
            self.patient_ids.append(patient_id)
            
            # Extract study ID (e.g., study1_positive)
            study_id = parts[-2] if len(parts) >= 2 else "unknown"
            self.study_ids.append(study_id)
            
            # Label is 1 for positive (abnormal) and 0 for negative (normal)
            label = 1 if "positive" in study_id.lower() else 0
            self.labels.append(label)

        # Update DataFrame with parsed columns for easy external access
        self.df["patient_id"] = self.patient_ids
        self.df["study_id"] = self.study_ids
        self.df["label"] = self.labels

    def __len__(self) -> int:
        return len(self.image_paths)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        rel_path = self.image_paths[idx]
        patient_id = self.patient_ids[idx]
        study_id = self.study_ids[idx]

        # Use path traversal safety resolution
        try:
            img_path = safe_resolve_path(self.root_dir, rel_path)
        except ValueError as e:
            raise ValueError(
                f"Path resolution error. Path: {rel_path}, Patient ID: {patient_id}, Study ID: {study_id}."
            ) from e

        # Explicit FileNotFoundError for missing images (NO random fallback)
        if not img_path.exists():
            raise FileNotFoundError(
                f"X-ray image file not found. Path: {img_path} (relative: {rel_path}), "
                f"Dataset Root: {self.root_dir}, Patient ID: {patient_id}, Study ID: {study_id}"
            )

        # Explicit RuntimeError/ValueError for corrupted images (NO random fallback)
        try:
            image = Image.open(img_path).convert("RGB")
        except Exception as e:
            raise RuntimeError(
                f"Failed to open/decode X-ray image. Path: {img_path}, "
                f"Dataset Root: {self.root_dir}, Patient ID: {patient_id}, Study ID: {study_id}. Error: {str(e)}"
            ) from e

        label = self.labels[idx]

        if self.transform:
            image = self.transform(image)

        return image, torch.tensor(label, dtype=torch.float32)


def get_image_transform(image_size: int = 224, is_training: bool = False) -> transforms.Compose:
    """Get transforms compatible with pre-trained ImageNet weights."""
    if is_training:
        return transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.RandomRotation(15),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
    else:
        return transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])


def generate_mock_dataset(root_dir: str, num_patients: int = 10, images_per_patient: int = 2, seed: int = 42):
    """Generate a realistic dummy MURA structure with random PNG images and path CSVs.
    
    Ensures disjoint patient ID ranges for training and validation to prevent data leakage.
    """
    np.random.seed(seed)
    root_path = Path(root_dir)
    
    # Generate distinct, disjoint patient lists to prevent leakage
    train_ids = [f"patient{i:05d}" for i in range(1, num_patients + 1)]
    valid_ids = [f"patient{i:05d}" for i in range(num_patients + 1, 2 * num_patients + 1)]
    
    train_patient_ids = set(train_ids)
    valid_patient_ids = set(valid_ids)
    
    # Strict validation of split disjointness
    if not train_patient_ids.isdisjoint(valid_patient_ids):
        raise ValueError("Train and validation patient IDs must be disjoint")
    
    splits = {"train": train_ids, "valid": valid_ids}
    
    for split, patient_list in splits.items():
        split_dir = root_path / split / "XR_SHOULDER"
        paths = []
        
        for patient_id in patient_list:
            # Alternating label assignment for class balancing
            pat_num = int(patient_id.replace("patient", ""))
            status = "positive" if pat_num % 2 == 0 else "negative"
            study_dir = split_dir / patient_id / f"study1_{status}"
            study_dir.mkdir(parents=True, exist_ok=True)
            
            for j in range(1, images_per_patient + 1):
                img_name = f"image{j}.png"
                img_path = study_dir / img_name
                
                # Generate mock X-ray image array
                arr = np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8)
                img = Image.fromarray(arr)
                img.save(img_path)
                
                # Path relative starting with 'MURA-v1.1'
                rel_path = f"MURA-v1.1/{split}/XR_SHOULDER/{patient_id}/study1_{status}/{img_name}"
                paths.append(rel_path)
        
        # Write split metadata CSV file
        csv_name = f"{split}_image_paths.csv"
        csv_path = root_path / csv_name
        pd.DataFrame(paths).to_csv(csv_path, index=False, header=False)
        print(f"Generated mock MURA {split} set with {len(paths)} images across {len(patient_list)} patients.")


def split_by_patient(df: pd.DataFrame, train_ratio: float = 0.8, seed: int = 42) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Split a DataFrame containing image paths by patient IDs to guarantee no patient overlap."""
    df_copy = df.copy()
    if "patient_id" not in df_copy.columns:
        patient_ids = []
        for p in df_copy["path"]:
            parts = Path(p).parts
            patient_id = "unknown"
            for part in parts:
                if "patient" in part:
                    patient_id = part
                    break
            patient_ids.append(patient_id)
        df_copy["patient_id"] = patient_ids

    unique_patients = sorted(df_copy["patient_id"].unique())
    n_patients = len(unique_patients)
    
    np.random.seed(seed)
    shuffled_patients = np.random.permutation(unique_patients)
    
    split_idx = int(n_patients * train_ratio)
    train_patients = set(shuffled_patients[:split_idx])
    valid_patients = set(shuffled_patients[split_idx:])
    
    # Confirm splits are disjoint
    if not train_patients.isdisjoint(valid_patients):
        raise ValueError("Train and validation patient IDs must be disjoint")
    
    train_df = df_copy[df_copy["patient_id"].isin(train_patients)].copy()
    valid_df = df_copy[df_copy["patient_id"].isin(valid_patients)].copy()
    
    # Log information
    print(f"Patient split summary:")
    print(f"  Train: {len(train_patients)} patients, {len(train_df)} images.")
    print(f"  Valid: {len(valid_patients)} patients, {len(valid_df)} images.")
    
    return train_df, valid_df
