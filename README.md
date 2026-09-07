# Patient Stratification for Rheumatoid Arthritis

[![CI Pipeline](https://github.com/y-Shreya21/Patient-Stratification-for-Rheumatoid-Arthritis/actions/workflows/ci.yml/badge.svg)](https://github.com/y-Shreya21/Patient-Stratification-for-Rheumatoid-Arthritis/actions)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%20%7C%203.12%20%7C%203.13-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Code Style: Ruff](https://img.shields.io/badge/code%20style-ruff-000000.svg)](https://github.com/astral-sh/ruff)
[![Security: Bandit](https://img.shields.io/badge/security-bandit-yellow.svg)](https://github.com/PyCQA/bandit)

A research-grade, clinically interpretable machine learning platform for Rheumatoid Arthritis (RA) patient stratification and phenotypic subtyping using real radiographic imaging (RAM-H1200 dataset) and multimodal clinical features.

---

## 🧭 Project Architecture & Scientific Stages

```
RAM-H1200 Real Hand Radiographs (1,200 Images, 218 Patients)
                             │
                             ▼
Stage 3: Pretrained DenseNet-121 Feature Extraction (1024-D)
                             │
                             ▼
Stage 3.1: Manifest Deduplication & Cross-Patient Leakage Audit
                             │
                             ▼
Stage 4: Patient-Level Aggregation (Mean, Median, Trimmed, Bilateral)
                             │
                             ▼
Stage 5: Unsupervised Clustering (PCA-20, Ward Linkage, k=3)
                             │
                             ▼
Stage 5.1: Non-Parametric Post-Hoc Pairwise Validation (Dunn + Cliff's δ + FDR)
```

### Stage Summary & Key Milestones

| Stage | Focus Area | Cohort / Data Source | Key Outputs & Scientific Conclusions |
| :--- | :--- | :--- | :--- |
| **Stage 1 & 1.5** | Provenance & Image Access | Taipei VGH D07 | Cohort audit (588 patients); D07 raw image access quarantined due to server decommission. |
| **Stage 2** | Real Radiograph Ingestion | RAM-H1200 (Tokyo Tech / RIKEN) | 1,200 curated hand radiographs; verified patient-disjoint split (0% leakage); SvdH BE/JSN scores. |
| **Stage 3** | Deep Feature Engineering | RAM-H1200 + DenseNet-121 | Deterministic 1024-D feature extraction; 0 NaNs / 0 Infs / 0 zero vectors across all 1,200 images. |
| **Stage 3.1** | Consistency & Deduplication | Authoritative Manifest | Identified 6 duplicate image pairs; 1 cross-patient duplicate isolated in TRAIN (0% cross-split leakage). |
| **Stage 4** | Patient-Level Representation | 218 Authoritative Patients | Aggregated 1024-D patient embeddings (Primary Mean, Median, Trimmed Mean, Bilateral 2048-D). |
| **Stage 5** | Unsupervised Stratification | $N=218$ Patients | Selected $k=3$ (Ward Linkage on PCA-20); Cluster 0 ($n=99$), Cluster 1 ($n=44$), Cluster 2 ($n=75$). |
| **Stage 5.1** | Post-Hoc Statistical Validation | Pairwise Phenotypic Contrast | Dunn post-hoc + Cliff's $\delta$ with FDR: C2 has significantly higher SvdH damage and BE vs C0/C1. |

---

## 🧬 Validated Patient Subgroups (Stage 5 & 5.1)

```mermaid
graph TD
    Cohort["RAM-H1200 Cohort (N=218 Patients)"] --> C0["Cluster 0: Mild / Moderate Structural Damage<br>n = 99 (45.4%)<br>Median SvdH: 7.00 | Median BE: 4.00 | Median JSN: 2.57"]
    Cohort --> C1["Cluster 1: Predominant Joint Space Narrowing<br>n = 44 (20.2%)<br>Median SvdH: 9.48 | Median BE: 3.52 | Median JSN: 5.42"]
    Cohort --> C2["Cluster 2: Severe Erosive & High SvdH Damage<br>n = 75 (34.4%)<br>Median SvdH: 10.50 | Median BE: 5.88 | Median JSN: 4.00"]
```

### Specific Validated Pairwise Phenotypic Differences

1. **Total Sharp-van der Heijde (SvdH) Score**:
   - **Cluster 2 > Cluster 0**: $p_{\text{FDR}} = 1.50 \times 10^{-4}$, Cliff's $\delta = -0.3441$ (Medium effect).
2. **Bone Erosion (BE)**:
   - **Cluster 2 > Cluster 0**: $p_{\text{FDR}} = 3.50 \times 10^{-5}$, Cliff's $\delta = -0.3842$ (Medium effect).
   - **Cluster 2 > Cluster 1**: $p_{\text{FDR}} = 1.24 \times 10^{-4}$, Cliff's $\delta = -0.4409$ (Medium effect).
3. **Joint Space Narrowing (JSN)**:
   - **Cluster 1 > Cluster 0**: $p_{\text{FDR}} = 5.62 \times 10^{-3}$, Cliff's $\delta = -0.3184$ (Small effect).
   - **Cluster 2 > Cluster 0**: $p_{\text{FDR}} = 4.55 \times 10^{-3}$, Cliff's $\delta = -0.2722$ (Small effect).

---

## 🚀 Quick Start & Execution

### 1. Installation
```bash
# Clone the repository
git clone https://github.com/y-Shreya21/Patient-Stratification-for-Rheumatoid-Arthritis.git
cd Patient-Stratification-for-Rheumatoid-Arthritis

# Create virtual environment and install dependencies
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
pip install --no-build-isolation --no-deps -e .
```

### 2. Running Pipeline Stages

#### RAM-H1200 Real Radiograph Pipeline (Stages 3 – 5.1)
```bash
# Stage 3.1: Manifest consistency check and duplicate audit
python scripts/run_stage3_1_check.py

# Stage 4: Patient-level representation and embedding aggregation
python scripts/run_ram_h1200_stage4.py

# Stage 5: Patient stratification and cluster selection (k=3)
python scripts/run_ram_h1200_stage5.py

# Stage 5.1: Cluster statistical validation and post-hoc pairwise analysis
python scripts/run_ram_h1200_stage5_1.py
```

#### Clinical & Deep Learning Pipeline (Mock / Smoke Test Mode)
```bash
# Run clinical K-Prototypes pipeline
python scripts/train.py --config configs/default.yaml

# Run clinical inference on a new patient profile
python scripts/infer.py --config configs/inference.yaml

# Run deep learning smoke test (DenseNet transfer learning + Grad-CAM)
python scripts/train_dl.py --config configs/deep_learning.yaml
```

---

## 🧪 Testing & Continuous Integration

The repository includes a comprehensive 124-test unit test suite covering data integrity, model extraction, pooling mathematics, cluster stability, and statistical validation:

```bash
# Run the complete mock GitHub Actions CI suite locally in one command:
python scripts/mock_ci.py

# Or run individual verification steps:
# 1. Unit tests
pytest tests/ -v

# 2. Code style and lint check (Ruff)
ruff check src scripts tests

# 3. Static security analysis (Bandit)
bandit -r src scripts

# 4. Dependency vulnerability audit (pip-audit)
pip-audit -r requirements.txt
```

---

## 📁 Repository Structure

```
Patient-Stratification-for-Rheumatoid-Arthritis/
├── .github/workflows/          # CI Pipeline configurations (GitHub Actions)
├── artifacts/                  # Generated model artifacts, embeddings, reports, figures
│   ├── ram_h1200/              # RAM-H1200 dataset inventories, embeddings, and Stage reports
│   │   ├── embeddings/         # Image- and patient-level .npy representations
│   │   ├── stratification/     # Patient cluster assignments and evaluation metrics
│   │   └── stage5_1/           # Post-hoc pairwise statistics and effect sizes
│   └── ci/                     # CI fix and audit documentation
├── configs/                    # YAML configuration files for each stage
├── dashboard/                  # Interactive HTML/JS patient visualization dashboard
├── data/                       # Local raw and processed dataset directory
├── notebooks/                  # Demonstration and educational Jupyter notebooks
├── scripts/                    # Standalone executable pipeline scripts
├── src/                        # Core Python library modules (28 modules)
│   ├── clustering_ram_h1200.py
│   ├── dataset_ram_h1200.py
│   ├── embeddings_ram_h1200.py
│   ├── patient_embeddings_ram_h1200.py
│   ├── patient_stratification_ram_h1200.py
│   └── statistical_validation_ram_h1200.py
├── tests/                      # PyTest test suite (124 tests across 17 files)
├── pyproject.toml              # Build packaging and tooling configuration
├── requirements.txt            # Pinned dependency ranges
└── README.md                   # Project documentation
```

---

## ⚠️ Educational ML Disclaimer & Limitations

> [!WARNING]
> **Research and Educational Prototype**: This system is a research/educational patient-stratification system and **NOT** a clinical diagnostic tool. It must not be used for clinical decision-making or diagnosis of Rheumatoid Arthritis.

> [!IMPORTANT]
> **Clinical Feature Provenance**: All clinical targets in RAM-H1200 experiments are strictly derived from validated hand radiograph SvdH joint scores (Bone Erosion and Joint Space Narrowing). Target leakage safeguards are strictly enforced in feature matrices.
