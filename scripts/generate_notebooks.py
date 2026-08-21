"""Helper script to programmatically generate clean demonstration notebooks for class presentations."""

import json
import os
from pathlib import Path


def create_notebook_file(filename: str, cells: list):
    """Write cells list into a standard Jupyter Notebook format JSON."""
    notebook = {
        "cells": cells,
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3"
            },
            "language_info": {
                "name": "python"
            }
        },
        "nbformat": 4,
        "nbformat_minor": 2
    }
    
    os.makedirs("notebooks", exist_ok=True)
    filepath = os.path.join("notebooks", filename)
    with open(filepath, "w", encoding="utf-8") as f:
        json.dump(notebook, f, indent=4)
    print(f"Generated notebook: {filepath}")


def make_markdown_cell(source: list) -> dict:
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": [s + "\n" for s in source]
    }


def make_code_cell(source: list) -> dict:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [s + "\n" for s in source]
    }


def main():
    # ----------------------------------------------------
    # Notebook 01: Data Exploration
    # ----------------------------------------------------
    n1_cells = [
        make_markdown_cell([
            "# 📊 Notebook 01: Exploratory Data Analysis & Cohort Analysis",
            "",
            "This notebook visualizes and explores:",
            "1. The clinical patient cohort from the synthetic database.",
            "2. The MURA hand/shoulder image dataset size and split distribution."
        ]),
        make_code_cell([
            "import os",
            "import sys",
            "sys.path.append(os.path.abspath('../src'))",
            "import pandas as pd",
            "import numpy as np",
            "import matplotlib.pyplot as plt",
            "import seaborn as sns"
        ]),
        make_markdown_cell([
            "### 1. Load Clinical Patient Cohort",
            "We inspect the demographic profile and clinical scores (like DAS28) of patients."
        ]),
        make_code_cell([
            "clinical_df = pd.read_csv('../data/raw/clinical_data.csv')",
            "print('Clinical Cohort Shape:', clinical_df.shape)",
            "clinical_df.head()"
        ]),
        make_markdown_cell([
            "### 2. Plot Feature Distributions",
            "We look at the distribution of age, pain scores, and DAS28."
        ]),
        make_code_cell([
            "fig, axes = plt.subplots(1, 3, figsize=(15, 4))",
            "sns.histplot(clinical_df['age'], kde=True, ax=axes[0], color='skyblue')",
            "axes[0].set_title('Age Distribution')",
            "sns.histplot(clinical_df['pain_score'], kde=True, ax=axes[1], color='salmon')",
            "axes[1].set_title('Pain Score Distribution')",
            "sns.histplot(clinical_df['das28'], kde=True, ax=axes[2], color='lightgreen')",
            "axes[2].set_title('DAS28 Score Distribution')",
            "plt.tight_layout()",
            "plt.show()"
        ]),
        make_markdown_cell([
            "### 3. Load MURA Image Paths",
            "We check the paths and verify the normal vs abnormal class distribution."
        ]),
        make_code_cell([
            "mura_root = '../data/raw/MURA-v1.1'",
            "train_df = pd.read_csv(os.path.join(mura_root, 'train_image_paths.csv'), header=None, names=['path'])",
            "valid_df = pd.read_csv(os.path.join(mura_root, 'valid_image_paths.csv'), header=None, names=['path'])",
            "",
            "print(f'Train Images: {len(train_df)} | Validation Images: {len(valid_df)}')",
            "train_df.head()"
        ])
    ]
    create_notebook_file("01_data_exploration.ipynb", n1_cells)

    # ----------------------------------------------------
    # Notebook 02: DenseNet Transfer Learning
    # ----------------------------------------------------
    n2_cells = [
        make_markdown_cell([
            "# 🩺 Notebook 02: DenseNet-121 Transfer Learning (Stage 1)",
            "",
            "This notebook sets up the pre-trained DenseNet-121 model, freezes the conv layers, replaces the classifier head, and trains it to differentiate normal from abnormal X-ray images."
        ]),
        make_code_cell([
            "import os",
            "import sys",
            "sys.path.append(os.path.abspath('../src'))",
            "import torch",
            "import torch.nn as nn",
            "from dataset import ImageDataset, get_image_transform, load_image_paths_csv",
            "from model import DenseNetBinaryClassifier",
            "from config import load_config"
        ]),
        make_markdown_cell([
            "### 1. Load Configurations & Device",
            "We load hyperparameters and check for CUDA/MPS GPU support."
        ]),
        make_code_cell([
            "config = load_config('../configs/deep_learning.yaml')",
            "device = torch.device('cuda' if torch.cuda.is_available() else ('mps' if torch.backends.mps.is_available() else 'cpu'))",
            "print(f'Training on device: {device}')"
        ]),
        make_markdown_cell([
            "### 2. Set Up Image Dataset & Dataloader",
            "We initialize the MURA dataset and apply ImageNet normalization."
        ]),
        make_code_cell([
            "mura_root = '../' + config['data']['mura_root']",
            "train_csv = os.path.join(mura_root, config['data']['train_csv'])",
            "df = load_image_paths_csv(train_csv)",
            "dataset = ImageDataset(df, root_dir=mura_root, transform=get_image_transform(224, is_training=True))",
            "print(f'Dataset size: {len(dataset)}')",
            "loader = torch.utils.data.DataLoader(dataset, batch_size=2, shuffle=True)",
            "images, labels = next(iter(loader))",
            "print('Batch images shape:', images.shape)",
            "print('Batch labels:', labels)"
        ]),
        make_markdown_cell([
            "### 3. Initialize Classifier model",
            "We initialize DenseNet-121 with frozen feature layers and custom classifier head."
        ]),
        make_code_cell([
            "model = DenseNetBinaryClassifier()",
            "model.freeze_features()",
            "print('Feature extractor parameters frozen successfully!')",
            "model = model.to(device)",
            "print(model)"
        ])
    ]
    create_notebook_file("02_densenet_transfer_learning.ipynb", n2_cells)

    # ----------------------------------------------------
    # Notebook 03: Fine-Tuning & Evaluation
    # ----------------------------------------------------
    n3_cells = [
        make_markdown_cell([
            "# 📈 Notebook 03: Backbone Fine-Tuning & Medical-ML Evaluation",
            "",
            "This notebook runs the Stage 2 end-to-end backbone fine-tuning, plots losses, and evaluates standard medical diagnostics classification metrics."
        ]),
        make_code_cell([
            "import os",
            "import sys",
            "sys.path.append(os.path.abspath('../src'))",
            "import torch",
            "import json",
            "from evaluate import evaluate_model",
            "from embeddings import build_model",
            "from dataset import ImageDataset, get_image_transform, load_image_paths_csv",
            "from config import load_config"
        ]),
        make_markdown_cell([
            "### 1. Load Fine-Tuned Model Weights",
            "We load the trained weights of our classifier."
        ]),
        make_code_cell([
            "config = load_config('../configs/deep_learning.yaml')",
            "device = torch.device('cuda' if torch.cuda.is_available() else ('mps' if torch.backends.mps.is_available() else 'cpu'))",
            "model = build_model(device, checkpoint_path='../models/densenet_ra_best.pth')"
        ]),
        make_markdown_cell([
            "### 2. Run Classification Evaluation",
            "We evaluate model predictions on validation images."
        ]),
        make_code_cell([
            "mura_root = '../' + config['data']['mura_root']",
            "valid_csv = os.path.join(mura_root, config['data']['valid_csv'])",
            "df = load_image_paths_csv(valid_csv)",
            "val_dataset = ImageDataset(df, root_dir=mura_root, transform=get_image_transform(224, is_training=False))",
            "val_loader = torch.utils.data.DataLoader(val_dataset, batch_size=2, shuffle=False)",
            "",
            "metrics = evaluate_model(model, val_loader, device, output_dir='../artifacts')",
            "print('Accuracy:', metrics['accuracy'])",
            "print('Precision:', metrics['precision'])",
            "print('Recall (Sensitivity):', metrics['recall_sensitivity'])",
            "print('F1-Score:', metrics['f1_score'])"
        ]),
        make_markdown_cell([
            "### 3. Display Performance Curves & Confusion Matrix",
            "We render the static validation figures generated during training."
        ]),
        make_code_cell([
            "from IPython.display import Image, display",
            "if os.path.exists('../artifacts/confusion_matrix.png'):",
            "    display(Image(filename='../artifacts/confusion_matrix.png'))",
            "if os.path.exists('../artifacts/roc_curve.png'):",
            "    display(Image(filename='../artifacts/roc_curve.png'))"
        ])
    ]
    create_notebook_file("03_finetuning_and_evaluation.ipynb", n3_cells)

    # ----------------------------------------------------
    # Notebook 04: RA Embedding Extraction
    # ----------------------------------------------------
    n4_cells = [
        make_markdown_cell([
            "# 🧠 Notebook 04: Deep Feature Embedding Extraction & Patient Aggregation",
            "",
            "This notebook extracts 1024-dimensional representations from global average pooling layers and aggregates them to patient-level embeddings via mean/max pooling."
        ]),
        make_code_cell([
            "import os",
            "import sys",
            "sys.path.append(os.path.abspath('../src'))",
            "import numpy as np",
            "import pandas as pd",
            "import torch",
            "from dataset import ImageDataset, get_image_transform, load_image_paths_csv",
            "from embeddings import build_model, run_embedding_extraction, aggregate_patient_embeddings",
            "from config import load_config"
        ]),
        make_markdown_cell([
            "### 1. Extract Image representations",
            "We feed validation images through the network and save 1024-dim outputs."
        ]),
        make_code_cell([
            "config = load_config('../configs/deep_learning.yaml')",
            "device = torch.device('cuda' if torch.cuda.is_available() else ('mps' if torch.backends.mps.is_available() else 'cpu'))",
            "model = build_model(device, checkpoint_path='../models/densenet_ra_best.pth')",
            "",
            "mura_root = '../' + config['data']['mura_root']",
            "valid_csv = os.path.join(mura_root, config['data']['valid_csv'])",
            "df = load_image_paths_csv(valid_csv)",
            "dataset = ImageDataset(df, root_dir=mura_root, transform=get_image_transform(224, is_training=False))",
            "",
            "img_embs, img_meta = run_embedding_extraction(model, dataset, batch_size=2, device=device)",
            "print('Extracted features shape:', img_embs.shape)",
            "img_meta.head()"
        ]),
        make_markdown_cell([
            "### 2. Patient-Level Mean Pooling",
            "We collapse multiple image features per patient into a single patient embedding."
        ]),
        make_code_cell([
            "pat_embs, pat_meta = aggregate_patient_embeddings(img_embs, img_meta, pooling='mean')",
            "print('Patient level embeddings matrix shape:', pat_embs.shape)",
            "pat_meta.head()"
        ])
    ]
    create_notebook_file("04_ra_embedding_extraction.ipynb", n4_cells)

    # ----------------------------------------------------
    # Notebook 05: Patient Stratification
    # ----------------------------------------------------
    n5_cells = [
        make_markdown_cell([
            "# 🧬 Notebook 05: Multimodal Fusion & Cluster Segmentation Comparison",
            "",
            "This notebook compares clinical-only, image-only, and multimodal fused representations using KMeans and Hierarchical clustering. It visualizes patient coordinates in 2D."
        ]),
        make_code_cell([
            "import os",
            "import sys",
            "sys.path.append(os.path.abspath('../src'))",
            "import numpy as np",
            "import pandas as pd",
            "import matplotlib.pyplot as plt",
            "import yaml",
            "from IPython.display import Image, display"
        ]),
        make_markdown_cell([
            "### 1. View Clustering Silhouette Score and Metrics",
            "We inspect Silhouette and DB indices across different representation modalities."
        ]),
        make_code_cell([
            "metrics_path = '../artifacts/clustering_comparison_metrics.json'",
            "if os.path.exists(metrics_path):",
            "    with open(metrics_path, 'r') as f:",
            "        comparison = yaml.safe_load(f)",
            "    print(pd.DataFrame(comparison))"
        ]),
        make_markdown_cell([
            "### 2. Cluster Assignments",
            "We load cluster labels generated by the multimodal model."
        ]),
        make_code_cell([
            "clusters_df = pd.read_csv('../artifacts/patient_clusters_deep_learning.csv')",
            "clusters_df.head(10)"
        ]),
        make_markdown_cell([
            "### 3. Display 2D Scatter Projections",
            "We show UMAP/PCA plots of the fused multimodal patient cohort."
        ]),
        make_code_cell([
            "if os.path.exists('../artifacts/patient_clusters_pca_dl.png'):",
            "    display(Image(filename='../artifacts/patient_clusters_pca_dl.png'))",
            "if os.path.exists('../artifacts/patient_clusters_umap_dl.png'):",
            "    display(Image(filename='../artifacts/patient_clusters_umap_dl.png'))"
        ])
    ]
    create_notebook_file("05_patient_stratification.ipynb", n5_cells)

    # ----------------------------------------------------
    # Notebook 06: Grad-CAM Explainability
    # ----------------------------------------------------
    n6_cells = [
        make_markdown_cell([
            "# 🔍 Notebook 06: Grad-CAM X-Ray Heatmap Explainability",
            "",
            "This notebook visualizes localized regions in MURA joints that influence model predictions. This provides clinical explainability."
        ]),
        make_code_cell([
            "import os",
            "import sys",
            "sys.path.append(os.path.abspath('../src'))",
            "from IPython.display import Image, display",
            "from pathlib import Path"
        ]),
        make_markdown_cell([
            "### 1. Display Grad-CAM Overlay Heatmaps",
            "We show activation maps overlayed on joint structures for clinical interpretations."
        ]),
        make_code_cell([
            "gradcam_dir = '../artifacts/gradcam'",
            "if os.path.exists(gradcam_dir):",
            "    files = [os.path.join(gradcam_dir, f) for f in os.listdir(gradcam_dir) if f.endswith('.png')]",
            "    for f in files[:3]:",
            "        print('Displaying explainability report:', os.path.basename(f))",
            "        display(Image(filename=f))",
            "else:",
            "    print('Gradcam directory not found. Make sure scripts/train_dl.py has executed successfully.')"
        ])
    ]
    create_notebook_file("06_gradcam_explainability.ipynb", n6_cells)


if __name__ == "__main__":
    main()
