"""RAM-H1200 Dataset Loader & Preprocessing Pipeline for Rheumatoid Arthritis Hand Radiographs.

Dataset Reference:
RAM-H1200: A Unified Evaluation and Dataset on Hand Radiographs for Rheumatoid Arthritis
(Tokyo Tech / RIKEN, arXiv:2605.05616, CC BY-NC-SA 4.0).
"""
from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd
from PIL import Image
import torch
from torch.utils.data import Dataset
import torchvision.transforms as T
import torchvision.transforms.functional as F

logger = logging.getLogger("patient_stratification")

# Joint site column definitions
BE_16_JOINTS = [
    "BE_CMC-T", "BE_IP", "BE_L", "BE_MCP-I", "BE_MCP-M", "BE_MCP-R",
    "BE_MCP-S", "BE_MCP-T", "BE_PIP-I", "BE_PIP-M", "BE_PIP-R", "BE_PIP-S",
    "BE_R", "BE_S", "BE_Tm", "BE_U"
]

JSN_15_JOINTS = [
    "JSN_CMC-M", "JSN_CMC-R", "JSN_CMC-S", "JSN_MCP-I", "JSN_MCP-M",
    "JSN_MCP-R", "JSN_MCP-S", "JSN_MCP-T", "JSN_PIP-I", "JSN_PIP-M",
    "JSN_PIP-R", "JSN_PIP-S", "JSN_SC", "JSN_SR", "JSN_STT"
]


class PreprocessingConfig:
    """Stores deterministic preprocessing hyperparameters."""
    def __init__(
        self,
        image_size: int = 224,
        normalize_mean: list[float] | None = None,
        normalize_std: list[float] | None = None,
        replicate_channels: bool = True,
        enable_training_augmentation: bool = False,
        rotation_degrees: float = 5.0,
    ):
        self.image_size = image_size
        self.replicate_channels = replicate_channels
        self.enable_training_augmentation = enable_training_augmentation
        self.rotation_degrees = rotation_degrees
        
        # Default to standard ImageNet normalization if 3 channels, or radiographic if single channel
        if replicate_channels:
            self.mean = normalize_mean or [0.485, 0.456, 0.406]
            self.std = normalize_std or [0.229, 0.224, 0.225]
        else:
            self.mean = normalize_mean or [0.5]
            self.std = normalize_std or [0.5]

    def to_dict(self) -> dict[str, Any]:
        return {
            "image_size": self.image_size,
            "replicate_channels": self.replicate_channels,
            "enable_training_augmentation": self.enable_training_augmentation,
            "rotation_degrees": self.rotation_degrees,
            "mean": self.mean,
            "std": self.std
        }


def get_ram_h1200_transform(
    config: PreprocessingConfig | None = None,
    is_training: bool = False
) -> Callable[[Image.Image], torch.Tensor]:
    """Builds a deterministic preprocessing transform pipeline for RAM-H1200 radiographs.

    Pipeline:
    1. Grayscale enforcement (convert to 'L').
    2. Optional training augmentation (only if is_training=True and enabled).
    3. Resize to target dimensions.
    4. ToTensor (scales uint8 [0, 255] to float32 [0.0, 1.0]).
    5. Channel replication (1-channel -> 3-channel) if required for CNN backbones.
    6. Normalize with configured mean and standard deviation.
    """
    if config is None:
        config = PreprocessingConfig()

    transform_ops = []

    # 1. Grayscale handling
    def ensure_grayscale(img: Image.Image) -> Image.Image:
        if img.mode != "L":
            return img.convert("L")
        return img

    transform_ops.append(T.Lambda(ensure_grayscale))

    # 2. Resize
    transform_ops.append(T.Resize((config.image_size, config.image_size), interpolation=T.InterpolationMode.BILINEAR))

    # 3. Training-only augmentation (Strictly disabled for validation and test)
    if is_training and config.enable_training_augmentation:
        transform_ops.append(T.RandomRotation(degrees=config.rotation_degrees))
        # Note: Horizontal flip for hand X-rays changes left/right anatomy; use with caution or keep disabled

    # 4. Convert to Tensor
    transform_ops.append(T.ToTensor())

    # 5. Channel handling & Normalization
    def format_and_normalize(tensor: torch.Tensor) -> torch.Tensor:
        if config.replicate_channels and tensor.shape[0] == 1:
            tensor = tensor.repeat(3, 1, 1)
        mean_t = torch.tensor(config.mean, dtype=tensor.dtype, device=tensor.device).view(-1, 1, 1)
        std_t = torch.tensor(config.std, dtype=tensor.dtype, device=tensor.device).view(-1, 1, 1)
        return (tensor - mean_t) / std_t

    transform_ops.append(T.Lambda(format_and_normalize))

    return T.Compose(transform_ops)


class RAMH1200Dataset(Dataset):
    """Clean, standalone PyTorch Dataset for RAM-H1200 hand radiographs.

    Strict Safety Invariants:
    - use_mock_data defaults to False.
    - If an image file is missing, raises FileNotFoundError immediately (NO silent synthetic fallback).
    - Supports both official split and verified patient-disjoint split.
    """
    def __init__(
        self,
        inventory_csv: str | Path = "artifacts/ram_h1200/dataset_inventory.csv",
        split: str = "train",
        split_type: str = "patient_disjoint",
        data_dir: str | Path = "data/raw/ram_h1200/images",
        scores_dir: str | Path = "data/raw/ram_h1200/SvdH_Scoring",
        transform: Callable[[Image.Image], torch.Tensor] | None = None,
        config: PreprocessingConfig | None = None,
        load_rois: bool = False,
        use_mock_data: bool = False,
    ):
        self.split = split.lower()
        self.split_type = split_type.lower()
        self.data_dir = Path(data_dir)
        self.scores_dir = Path(scores_dir)
        self.load_rois = load_rois
        self.use_mock_data = use_mock_data
        self.config = config or PreprocessingConfig()

        if self.split not in ["train", "val", "test", "all"]:
            raise ValueError(f"Invalid split '{split}'. Must be one of ['train', 'val', 'test', 'all'].")
        if self.split_type not in ["patient_disjoint", "official"]:
            raise ValueError(f"Invalid split_type '{split_type}'. Must be 'patient_disjoint' or 'official'.")

        # Load inventory
        inv_path = Path(inventory_csv)
        if not inv_path.exists():
            raise FileNotFoundError(f"Dataset inventory not found at {inv_path}")
        full_df = pd.read_csv(inv_path)

        # Filter by split
        split_col = "patient_disjoint_split" if self.split_type == "patient_disjoint" else "split"
        if self.split == "all":
            self.df = full_df.copy().reset_index(drop=True)
        else:
            self.df = full_df[full_df[split_col] == self.split].copy().reset_index(drop=True)

        logger.info(
            f"Initialized RAMH1200Dataset: split='{self.split}', split_type='{self.split_type}', "
            f"images={len(self.df)}, patients={self.df['patient_id'].nunique()}, use_mock_data={self.use_mock_data}"
        )

        # Load all score JSONs into lookup dicts
        self.be_scores_lookup: dict[str, dict[str, int]] = {}
        self.jsn_scores_lookup: dict[str, dict[str, int]] = {}
        self._load_score_annotations()

        # Load ROI detections if requested
        self.rois_lookup: dict[str, list[dict[str, Any]]] = {}
        if self.load_rois:
            self._load_roi_annotations()

        # Setup transform
        is_training_mode = (self.split == "train")
        self.transform = transform or get_ram_h1200_transform(self.config, is_training=is_training_mode)

    def _load_score_annotations(self) -> None:
        """Loads BE and JSN scores across official subfolders."""
        for s in ["train", "val", "test"]:
            be_path = self.scores_dir / "SvdH_BE_Scoring" / s / "_annotation_be_scores.json"
            jsn_path = self.scores_dir / "SvdH_JSN_Scoring" / s / "_annotation_jsn_scores.json"
            if be_path.exists():
                with open(be_path, "r", encoding="utf-8") as f:
                    self.be_scores_lookup.update(json.load(f))
            if jsn_path.exists():
                with open(jsn_path, "r", encoding="utf-8") as f:
                    self.jsn_scores_lookup.update(json.load(f))

    def _load_roi_annotations(self) -> None:
        """Loads joint ROI bounding box annotations from detection COCO files."""
        for s in ["train", "val", "test"]:
            det_path = self.scores_dir / "SvdH_BE_Scoring" / s / "_annotations_be_joint_detection.coco.json"
            if det_path.exists():
                with open(det_path, "r", encoding="utf-8") as f:
                    coco = json.load(f)
                im_map = {im["id"]: im["file_name"] for im in coco["images"]}
                cat_map = {cat["id"]: cat["name"] for cat in coco["categories"]}
                for ann in coco["annotations"]:
                    fn = im_map.get(ann["image_id"])
                    if fn:
                        self.rois_lookup.setdefault(fn, []).append({
                            "joint": cat_map.get(ann["category_id"], "unknown"),
                            "bbox": ann["bbox"],
                            "area": ann.get("area", 0)
                        })

    def __len__(self) -> int:
        return len(self.df)

    def _resolve_image_path(self, row: pd.Series) -> Path:
        """Resolves local image path across possible storage layouts."""
        file_name = row["image_filename"]
        official_split = row["split"]
        
        # 1. Direct split subdirectory
        p1 = self.data_dir / official_split / file_name
        if p1.exists():
            return p1
            
        # 2. Flat directory
        p2 = self.data_dir / file_name
        if p2.exists():
            return p2

        # If data_dir was explicitly custom, do not fallback to default cache
        if str(self.data_dir) != "data/raw/ram_h1200/images":
            return p1

        # 3. Path recorded in inventory
        p3 = Path(row["image_path"])
        if p3.exists():
            return p3

        # 4. HuggingFace cache snapshot directory fallback
        hf_cache_p = Path.home() / ".cache/huggingface/hub/datasets--TokyoTechMagicYang--RAM-H1200-v1/snapshots"
        if hf_cache_p.exists():
            for snap_dir in hf_cache_p.iterdir():
                p4 = snap_dir / "Segmentation" / official_split / file_name
                if p4.exists():
                    return p4

        return p1

    def __getitem__(self, index: int) -> dict[str, Any]:
        row = self.df.iloc[index]
        file_name = str(row["image_filename"])
        img_path = self._resolve_image_path(row)

        if not img_path.exists():
            if not self.use_mock_data:
                raise FileNotFoundError(
                    f"RAM-H1200 real image not found at '{img_path}'. "
                    f"Silent synthetic generation is disabled by default to prevent research contamination. "
                    f"Run `python scripts/download_ram_h1200.py` to acquire real images, "
                    f"or explicitly pass `use_mock_data=True` for test-only simulation."
                )
            # Explicit test simulation only
            c = 3 if self.config.replicate_channels else 1
            tensor = torch.randn(c, self.config.image_size, self.config.image_size)
            raw_img = Image.new("L", (self.config.image_size, self.config.image_size), color=128)
        else:
            raw_img = Image.open(img_path)
            tensor = self.transform(raw_img)

        # Retrieve scores
        be_scores = self.be_scores_lookup.get(file_name, {})
        jsn_scores = self.jsn_scores_lookup.get(file_name, {})
        total_be = float(sum(be_scores.values())) if be_scores else 0.0
        total_jsn = float(sum(jsn_scores.values())) if jsn_scores else 0.0
        total_svdh = total_be + total_jsn

        # Joint vectors as continuous torch tensors
        be_vector = torch.tensor([be_scores.get(j, 0) for j in BE_16_JOINTS], dtype=torch.float32)
        jsn_vector = torch.tensor([jsn_scores.get(j, 0) for j in JSN_15_JOINTS], dtype=torch.float32)

        output: dict[str, Any] = {
            "image": tensor,
            "patient_id": int(row["patient_id"]),
            "image_id": file_name,
            "laterality": str(row["laterality"]),
            "source_center": str(row["source_center"]),
            "is_ra": int(row["is_ra"]),
            "split": str(row.get("patient_disjoint_split", row["split"])),
            "total_be": total_be,
            "total_jsn": total_jsn,
            "total_svdh": total_svdh,
            "be_scores": be_scores,
            "jsn_scores": jsn_scores,
            "be_vector": be_vector,
            "jsn_vector": jsn_vector,
        }

        if self.load_rois:
            output["rois"] = self.rois_lookup.get(file_name, [])

        return output
