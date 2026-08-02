# Patient Stratification for Rheumatoid Arthritis using Multimodal Embeddings

A production-quality machine learning repository for generating deep joint image embeddings, merging clinical comorbidity features, and performing hierarchical patient subgroup clustering using the Gower distance metric.

---

## 📖 Project Overview

Rheumatoid Arthritis (RA) is a chronic inflammatory disorder characterized by heterogeneous joint pathology and variable systemic progression. Identifying distinct patient phenotypes (subgroups) is critical to support precision medical decisions.

This project implements a fully reproducible, modular pipeline to stratify patients using:
1. **Imaging Modality**: Deep features extracted from joint images (ultrasound/x-ray) using a pre-trained **DenseNet121** model.
2. **Clinical Modality**: Numerical symptom scores (pain, stiffness, fatigue, disease duration) and binary comorbidity indicators (hypertension, diabetes, obesity, depression, smoking).

Patients are stratified by computing a multimodal distance matrix via the **Gower distance metric** (which handles mixed data types) followed by **Agglomerative Hierarchical Clustering**.

---

## 📐 Architecture & Workflow

The architecture is divided into clear modular stages. The diagram below illustrates the patient stratification workflow:

```mermaid
flowchart TD
    A[Raw Image Paths & Metadata] --> B[DenseNet121 Feature Extractor]
    B --> C[Image-Level Embeddings - 1024-dim]
    C --> D[Patient-Level Mean Pooling]
    D --> E[PCA Dimensionality Reduction - 50-dim]
    
    F[Clinical Symptoms & Comorbidities] --> G[Merge Cohort Features]
    E --> G
    
    G --> H[Gower Distance Matrix Computation]
    H --> I[Hierarchical Agglomerative Clustering]
    I --> J[Patient Subgroups & Profiles]
    I --> K[UMAP & t-SNE Projections]
    I --> L[Diagnostic & Symptom Profile Plots]
```

---

## 🗂 Project Folder Structure

```text
Patient-Stratification-for-Rheumatoid-Arthritis/
├── src/
│   └── patient_stratification/      # Main package source
│       ├── __init__.py
│       ├── data.py                 # PyTorch datasets & clinical data generation
│       ├── preprocessing.py         # Image transforms & scale helpers
│       ├── embeddings.py            # CNN feature extractor & aggregation
│       ├── dimensionality.py        # PCA, UMAP, and t-SNE
│       ├── clustering.py            # Gower distance & Agglomerative clustering
│       ├── visualization.py         # Matplotlib/Seaborn diagnostic plotters
│       ├── evaluation.py            # Silhouette scores & cluster profiling
│       ├── pipeline.py              # Main orchestrator pipeline
│       ├── utils.py                 # Seeds, loggers, and device resolvers
│       └── config.py                # Configuration loader & validator
│
├── configs/                         # YAML config files
│   ├── default.yaml
│   ├── training.yaml
│   └── inference.yaml
│
├── notebooks/                       # Refactored Jupyter notebooks (demonstration only)
│   ├── embedding.ipynb
│   ├── features.ipynb
│   └── exploratory_analysis.ipynb
│
├── scripts/                         # Command Line Runner scripts
│   ├── train.py
│   ├── infer.py
│   └── visualize.py
│
├── data/                            # Raw and processed datasets (ignored by git)
│   ├── raw/
│   └── processed/
│
├── outputs/                         # Output artifacts and figures (ignored by git)
│   ├── models/                      # Saved PCA model weights
│   ├── clusters/                    # Cluster assignment files
│   ├── figures/                     # Diagnostic visual charts
│   ├── logs/                        # Executions log file
│   └── predictions/                 # Inference outputs
│
├── tests/                           # Unit test suite
│   ├── __init__.py
│   ├── test_config.py
│   ├── test_preprocessing.py
│   ├── test_embeddings.py
│   ├── test_clustering.py
│   └── test_utils.py
│
├── requirements.txt                 # Flat package dependencies
├── pyproject.toml                   # Modern PEP 517 build config
├── LICENSE                          # MIT License
└── .gitignore                       # Git ignore filters
```

---

## ⚙️ Configuration System

All scripts load arguments from YAML files. The default configuration file is located at [configs/default.yaml](configs/default.yaml).

Key configuration parameters:
- `seed`: Integer to enforce reproducible outputs (applied to NumPy, PyTorch, Python random).
- `device`: Device to run extraction (`cpu`, `cuda`, or `mps` for Apple Silicon).
- `data.generate_mock_data`: Automatically creates a small mock dataset in `data/raw/` if the full joint image database is missing.
- `embedding.extract_from_scratch`: If set to `false`, the pipeline bypasses expensive image feature extraction if pre-calculated patient PCA embeddings already exist.

---

## 🚀 Getting Started

### 1. Prerequisites & Installation

Create a virtual environment, activate it, and install the repository in editable mode:

```bash
# Clone the repository
git clone https://github.com/y-Shreya21/Patient-Stratification-for-Rheumatoid-Arthritis.git
cd Patient-Stratification-for-Rheumatoid-Arthritis

# Create and activate environment
python3 -m venv .venv
source .venv/bin/activate

# Install package in editable mode with development testing tools
pip install -e .
```

### 2. Running Unit Tests

Run the complete test suite using `pytest`:

```bash
pytest tests/
```

---

## 💻 CLI Usage & Examples

### 1. Execute Training Pipeline

Run the end-to-end stratification pipeline (preprocesses, extracts, merges, clusters, evaluates, and plots):

```bash
python scripts/train.py --config configs/default.yaml
```

**Optional CLI Flags:**
- `--device cpu` : Run extraction on CPU.
- `--seed 42` : Force reproducible seed.
- `--save-plots` : Save Matplotlib figures.
- `--no-save-plots` : Suppress plotting.

### 2. Standalone Visualization Regeneration

Regenerate plots and embeddings directly from previously saved outputs without running the training model:

```bash
python scripts/visualize.py --config configs/default.yaml
```

### 3. Patient Stratification Inference

To assign a new patient profile (image paths + clinical observations) to one of the trained clusters, configure the patient parameters in [configs/inference.yaml](configs/inference.yaml) and run:

```bash
python scripts/infer.py --config configs/inference.yaml
```

---

## 📊 Outputs & Example Results

Running the pipeline successfully creates the following artifacts in `outputs/`:

* **`outputs/clusters/patient_clusters_gower.csv`**: CSV mapping each `patient_id` to its assigned `cluster` integer.
* **`outputs/evaluation.json`**: Evaluates clustering consistency:
  ```json
  {
      "silhouette_score": 0.4072,
      "cluster_sizes": {
          "1": 4,
          "2": 2,
          "3": 3,
          "4": 1
      }
  }
  ```
* **`outputs/models/pca_model.pkl`**: Saved scikit-learn PCA projection matrix.
* **`outputs/logs/pipeline.log`**: Complete execution traces.
* **`outputs/figures/`**: Diagnostic plots illustrating cluster features:
  - `dendrogram.png`: Hierarchical tree structure.
  - `symptom_boxplots.png`: Pain, stiffness, and fatigue levels per cluster.
  - `comorbidity_heatmap.png`: Heatmap showing comorbidity prevalences.
  - `umap_projection.png` / `tsne_projection.png`: 2D projections of multimodal embeddings.
  - `radar_symptom_profiles.png`: Radar plot showing clinical characteristics of each phenotype group.

---

## 🔮 Future Work

- **Deep Multi-View Fusion**: Transition from late feature concatenation to early multimodal transformer fusion (e.g., using CLIP-like cross-modal attention).
- **Semi-Supervised Labeling**: Incorporate physician severity labels to guide clustering into clinical disease activity indices (e.g., DAS28).
- **Active Inference CLI**: Set up a web interface (e.g., using Streamlit) for clinicians to upload joint scans and view subgroup projections interactively.

---

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.
