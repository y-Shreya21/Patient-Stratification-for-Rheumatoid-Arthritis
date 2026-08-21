"""Dataset validation module to verify data integrity and security constraints."""

import argparse
import json
import logging
import os
from pathlib import Path

import pandas as pd
from PIL import Image

from dataset import load_image_paths_csv, safe_resolve_path

logger = logging.getLogger("patient_stratification")


def validate_dataset(config: dict) -> dict:
    """Validate all MURA image paths and output details to artifacts/data_validation.json."""
    data_cfg = config.get("data", {})
    mura_root = data_cfg.get("mura_root", "data/raw/MURA-v1.1")
    train_csv = os.path.join(mura_root, data_cfg.get("train_csv", "train_image_paths.csv"))
    valid_csv = os.path.join(mura_root, data_cfg.get("valid_csv", "valid_image_paths.csv"))
    
    all_paths = []
    
    # Read both CSVs
    for csv_path in [train_csv, valid_csv]:
        if os.path.exists(csv_path):
            df = load_image_paths_csv(csv_path)
            all_paths.extend(df["path"].tolist())
            
    total_images = len(all_paths)
    valid_images = 0
    invalid_images = 0
    patients = set()
    studies = set()
    positive_count = 0
    negative_count = 0
    
    duplicated_paths_count = len(all_paths) - len(set(all_paths))
    
    # Track duplicated patient/image combinations
    patient_image_combos = []
    errors = []
    
    allowed_extensions = {".png", ".jpg", ".jpeg", ".tiff", ".bmp"}
    
    for rel_path in all_paths:
        try:
            # 1. Path traversal protection
            resolved_path = safe_resolve_path(mura_root, rel_path)
            
            # 2. Check existence
            if not resolved_path.exists():
                raise FileNotFoundError(f"File does not exist: {resolved_path}")
                
            # 3. Check extension
            ext = resolved_path.suffix.lower()
            if ext not in allowed_extensions:
                raise ValueError(f"Unsupported image extension '{ext}'")
                
            # 4. Check decoding
            with Image.open(resolved_path) as img:
                img.verify()
                
            # Parse patient ID and study ID
            parts = Path(rel_path).parts
            patient_id = "unknown"
            for part in parts:
                if "patient" in part:
                    patient_id = part
                    break
            
            study_id = parts[-2] if len(parts) >= 2 else "unknown"
            
            if patient_id == "unknown":
                raise ValueError("Could not parse patient ID from path")
            if study_id == "unknown":
                raise ValueError("Could not parse study ID from path")
                
            # Check label (valid is 0 or 1)
            label = 1 if "positive" in study_id.lower() else 0
            
            # Update counts
            valid_images += 1
            patients.add(patient_id)
            studies.add(study_id)
            if label == 1:
                positive_count += 1
            else:
                negative_count += 1
                
            patient_image_combos.append((patient_id, resolved_path.name))
            
        except Exception as e:
            invalid_images += 1
            errors.append({
                "path": str(rel_path),
                "error": str(e)
            })
            
    # Calculate duplicated patient/image combinations
    combo_series = pd.Series(patient_image_combos)
    dup_combos_count = combo_series.duplicated().sum()
    
    report = {
        "total_images": total_images,
        "valid_images": valid_images,
        "invalid_images": invalid_images,
        "patients": len(patients),
        "studies": len(studies),
        "positive_count": positive_count,
        "negative_count": negative_count,
        "duplicated_paths": int(duplicated_paths_count),
        "duplicated_patient_image_combinations": int(dup_combos_count),
        "validation_errors": errors
    }
    
    output_dir = config.get("output", {}).get("dir", "artifacts")
    os.makedirs(output_dir, exist_ok=True)
    report_path = os.path.join(output_dir, "data_validation.json")
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=4)
        
    logger.info(f"Dataset validation complete. Report saved to {report_path}")
    return report


if __name__ == "__main__":
    from config import load_config
    parser = argparse.ArgumentParser(description="Validate dataset files and paths.")
    parser.add_argument("--config", type=str, default="configs/deep_learning.yaml")
    args = parser.parse_args()
    config = load_config(args.config)
    print(validate_dataset(config))
