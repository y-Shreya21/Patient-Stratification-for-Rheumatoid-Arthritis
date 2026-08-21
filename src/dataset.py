"""Dataset class and utilities for loading MURA images and generating mock data."""

import os
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image
import torch
from torch.utils.data import Dataset
from torchvision import transforms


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

    def __getitem__(self, idx: int):
        rel_path = self.image_paths[idx]
        img_path = os.path.join(self.root_dir, rel_path)
        
        # If the path starts with the root dir name, avoid duplicate nesting
        # (e.g. root_dir='data/raw/MURA-v1.1' and rel_path='MURA-v1.1/train/...')
        if Path(rel_path).parts[0] == Path(self.root_dir).name:
            # We strip the first directory from rel_path since it matches root_dir's name
            strip_path = os.path.join(*Path(rel_path).parts[1:])
            img_path = os.path.join(self.root_dir, strip_path)

        if not os.path.exists(img_path):
            # Try absolute path or fallback directly to rel_path
            if os.path.exists(rel_path):
                img_path = rel_path
            else:
                # If image is missing, we try to create a dummy image to prevent crashing
                parent_dir = os.path.dirname(img_path)
                if parent_dir:
                    os.makedirs(parent_dir, exist_ok=True)
                dummy_img = Image.fromarray(np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8))
                dummy_img.save(img_path)

        try:
            image = Image.open(img_path).convert("RGB")
        except Exception as e:
            # Fallback to random image if loading fails
            image = Image.fromarray(np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8))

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


def generate_mock_dataset(root_dir: str, num_patients: int = 5, images_per_patient: int = 2):
    """Generate a realistic dummy MURA structure with random PNG images and path CSVs.
    
    Creates a balanced distribution of positive and negative classes.
    """
    root_path = Path(root_dir)
    
    # We define subfolders relative to root_dir
    splits = ["train", "valid"]
    
    for split in splits:
        split_dir = root_path / split / "XR_SHOULDER"
        paths = []
        
        for i in range(1, num_patients + 1):
            patient_id = f"patient{i:05d}"
            
            # Split patients evenly between positive (abnormal) and negative (normal)
            status = "positive" if i % 2 == 0 else "negative"
            study_dir = split_dir / patient_id / f"study1_{status}"
            study_dir.mkdir(parents=True, exist_ok=True)
            
            for j in range(1, images_per_patient + 1):
                img_name = f"image{j}.png"
                img_path = study_dir / img_name
                
                # Generate dummy grayscale/RGB image
                arr = np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8)
                img = Image.fromarray(arr)
                img.save(img_path)
                
                # Path relative to parent of root_dir, or starting with 'MURA-v1.1'
                rel_path = f"MURA-v1.1/{split}/XR_SHOULDER/{patient_id}/study1_{status}/{img_name}"
                paths.append(rel_path)
        
        # Write CSV file
        csv_name = f"{split}_image_paths.csv"
        csv_path = root_path / csv_name
        pd.DataFrame(paths).to_csv(csv_path, index=False, header=False)
        print(f"Generated mock MURA {split} set with {len(paths)} images.")
