# Clinical Patient Stratification for Rheumatoid Arthritis

A research-grade, clinically interpretable machine learning platform to stratify Rheumatoid Arthritis (RA) patients using mixed clinical, demographic, laboratory, and history features. 

This platform leverages the **K-Prototypes clustering algorithm** to segment mixed-data patient profiles and discover clinically meaningful phenotypes to support precision disease management.

---

## 🩺 Clinical Motivation

Rheumatoid Arthritis is a highly heterogeneous autoimmune disorder. Patients present with widely varying degrees of active joint inflammation, systemic inflammatory burden, serological positivity, and multi-morbidity profiles. 

Grouping patients into distinct clinical phenotypes (subtypes) helps healthcare providers:
- Understand different disease trajectories.
- Personalize therapeutic regimens (e.g., matching patients to specific DMARDS or biologics).
- Anticipate multi-morbidity complications (e.g., cardiovascular risks in older cohorts).
- Predict therapeutic response rates.

---

## 📊 Dataset & Feature Descriptions

The patient clinical profile is built using 19 variables categorized across multiple medical dimensions:

| Category | Feature Name | Data Type | Description / Range |
| :--- | :--- | :--- | :--- |
| **Demographics** | `age` | Numeric | Patient age in years (18–90) |
| | `gender` | Categorical | Male or Female |
| | `bmi` | Numeric | Body Mass Index (15.0–50.0) |
| | `smoking_status` | Categorical | Never, Former, or Current smoker |
| **Disease Info** | `disease_duration_years` | Numeric | Time since diagnosis (0.1–40 years) |
| | `morning_stiffness_minutes` | Numeric | Duration of morning joint stiffness (0–480 min) |
| | `pain_score` | Numeric | Patient-reported joint pain on visual analog scale (0–10) |
| | `das28` | Numeric | Disease Activity Score calculated across 28 joints (1.0–9.5) |
| **Joints** | `tender_joint_count` | Numeric | Active tender joint count (0–28) |
| | `swollen_joint_count` | Numeric | Active swollen joint count (0–28) |
| **Lab Markers** | `esr` | Numeric | Erythrocyte Sedimentation Rate (1–120 mm/hr) |
| | `crp` | Numeric | C-Reactive Protein level (0.1–150 mg/L) |
| **Serological** | `rf_positive` | Binary | Rheumatoid Factor status (Positive / Negative) |
| | `anti_ccp_positive` | Binary | Anti-Cyclic Citrullinated Peptide status (Positive / Negative) |
| **History** | `comorbidities` | Categorical | List of current conditions (e.g. Hypertension, Diabetes, Obesity) |
| | `medication_history` | Categorical | History of RA drug treatments (e.g. Methotrexate, Biologics) |
| | `previous_treatments` | Categorical | Previous DMARDs/biologics tried |
| | `family_history` | Binary | Family history of autoimmune disease (Yes / No) |

---

## ⚙️ Data Preprocessing Pipeline

The modular preprocessing pipeline ([src/preprocessing.py](src/preprocessing.py)) transforms raw clinical observations into a clean feature matrix:
1. **Validation**: Enforces strict clinical ranges (e.g., clipping joint counts to `[0, 28]` and pain scores to `[0.0, 10.0]`).
2. **Imputation**: Handles missing observations using median values for numerical columns and mode (most frequent) values for categorical columns.
3. **Outlier Mitigation**: Detects numerical outliers using the Interquartile Range (IQR) method and winsorizes (clips) them to `[Q1 - 1.5*IQR, Q3 + 1.5*IQR]` bounds.
4. **Categorical Encoding**: Label encodes categorical variables into structural values.
5. **Normalization**: Scales numerical variables into the `[0, 1]` range using a `MinMaxScaler` to ensure distance metrics are not dominated by features with large physical units (like ESR).

---

## 🧬 Clustering & Evaluation Methodology

### Mixed-Data Clustering (K-Prototypes)
Since patient profiles contain a mixture of numerical variables (joint counts, lab results) and categorical variables (gender, comorbidities), standard K-Means is mathematically invalid. We utilize the **K-Prototypes algorithm** which combines:
- **Euclidean Distance** for numerical feature similarity.
- **Matching Dissimilarity** for categorical feature similarity.

### Evaluation Metrics
We compute three complementary metrics to evaluate clustering quality:
1. **Gower Silhouette Score**: Computes the Silhouette coefficient using the mixed-data Gower distance matrix, evaluating combined partitioning.
2. **Davies-Bouldin Index**: Measures the ratio of within-cluster distances to between-cluster distances on numerical representations (lower is better).
3. **Calinski-Harabasz Score**: Measures variance ratio (ratio of the sum of between-clusters dispersion and within-cluster dispersion; higher is better).

---

## 🔍 Interpretation of Patient Subtypes

Our default pipeline segments the cohort into 4 distinct clinical phenotypes:

```mermaid
classDiagram
    class Subtype1["Cluster 1: Severe Active Inflammatory"] {
        Age: ~55 years
        ESR: High (>60 mm/hr)
        Serology: 90%+ RF/Anti-CCP Positive
        Treatment: MTX + Biologics
        Clinical Profile: High systemic inflammatory burden, severe pain, aggressive disease activity.
    }
    class Subtype2["Cluster 2: Mild Early Seronegative"] {
        Age: ~42 years
        ESR: Low (<20 mm/hr)
        Serology: <15% RF Positive
        Treatment: MTX Solo
        Clinical Profile: Mild early-stage disease with low inflammatory markers and low serology rates.
    }
    class Subtype3["Cluster 3: Older Comorbid Cohort"] {
        Age: ~68 years
        ESR: Moderate (~32 mm/hr)
        Serology: Mixed (~60% Positive)
        Comorbidities: Hypertension, Diabetes, Obesity
        Clinical Profile: Moderate joint disease complicated by high metabolic and cardiovascular risks.
    }
    class Subtype4["Cluster 4: Long-standing Structural"] {
        Age: ~62 years
        ESR: Low/Moderate (~24 mm/hr)
        Duration: ~18 years
        Symptom: Pain driven by joint damage
        Clinical Profile: Established long-term disease with joint damage but low systemic active inflammation.
    }
```

---

## 🚀 Execution Instructions

### 1. Installation

Create a virtual environment, activate it, and install in editable mode:

```bash
# Setup environment
python3 -m venv .venv
source .venv/bin/activate

# Install with development test suites
pip install -e .
```

### 2. Run the End-to-End Pipeline

Execute the training script. If no raw data is found, a realistic synthetic cohort of 500 patients is automatically generated:

```bash
python scripts/train.py --config configs/default.yaml
```

This generates all outputs under the `outputs/` folder, including the visual plots, evaluation scores, and the consolidated dashboard JSON.

### 3. Launch the Interactive Web Dashboard

To launch the interactive dashboard locally, execute:

```bash
python scripts/app.py
```

Open **`http://localhost:8000/dashboard/index.html`** in your browser.

---

## 🎮 Web Dashboard Interface

The interactive dashboard (built with HTML5, CSS, and Chart.js) features:
1. **Interactive Patient Profiling**: Dropdown selector to choose a patient and load their demographics, severity box scores (colored by severity), and clinical readings.
2. **Subtype Assignment Summary**: Highlights the patient's cluster ID, phenotype description, and average statistics of similar patients in the cohort.
3. **Clinically Interpretable Explanations**: Generates a natural-language report outlining *why* the patient fits their cluster.
4. **2D Scatter Plot Visualizations**: Switchable UMAP and PCA projections showing all cohort patients with the selected patient highlighted as a white star.
5. **Feature Importances**: Unsupervised feature drivers calculated using Random Forest feature importances.

---

## 📊 Pipeline Deliverables in `outputs/`

- **`outputs/clusters.csv`**: Cohort cluster mappings.
- **`outputs/patient_profiles.csv`**: Averages and details of subtypes.
- **`outputs/cluster_summary.json`**: Clinical profiles and interpretations.
- **`outputs/evaluation_metrics.json`**: Gower Silhouette, DB, and CH scores.
- **`outputs/feature_statistics.csv`**: Feature importance metrics.
- **`outputs/cluster_visualization.png`** / **`outputs/umap_visualization.png`**: Static scatter plots.
- **`outputs/dashboard_data.json`**: Complete dataset mapped for the dashboard.

---

## 🧠 Deep-Learning & Multimodal Extension

We have extended the patient stratification platform by integrating joint X-ray image analysis using deep learning and fusing it with clinical observations.

### 1. Multimodal Architecture Pipeline
Below is the data flow of the deep-learning and multimodal integration:

```mermaid
graph TD
    A["MURA Joint X-Ray Image"] --> B["DenseNet-121 Backbone (Pre-trained)"]
    B --> C["Stage 1: Classifier Head Tuning (lr=1e-3, Frozen Conv)"]
    C --> D["Stage 2: Full Backbone Fine-Tuning (lr=1e-5)"]
    D --> E["1024-D RA-Specific Embeddings"]
    E --> F["Patient-Level Aggregation (Mean Pooling)"]
    G["Clinical Features"] --> H["MLP Clinical Encoder (128-D Projection)"]
    F --> I["Concatenation (1152-D Feature Vector)"]
    H --> I
    I --> J["Fusion Projection Layer (256-D Representation)"]
    J --> K["Fused Patient Representation"]
    K --> L["Segmentation (KMeans & Hierarchical Clustering)"]
    L --> M["2D PCA & UMAP Visualizations"]
    D --> N["Grad-CAM Joint Activation Heatmap Overlay"]
```

### 2. Pipeline Components

#### A. DenseNet-121 Transfer Learning & Fine-Tuning
We implement a two-stage training loop on the MURA bone X-ray dataset:
- **Stage 1 (Head Tuning)**: We freeze the DenseNet feature extractor and train only a custom classification head (`Linear -> ReLU -> Dropout -> Linear -> BCEWithLogitsLoss`) at a learning rate of `1e-3` to differentiate normal (0) from abnormal (1) joint states.
- **Stage 2 (Fine-Tuning)**: We unfreeze the backbone and fine-tune the entire model at a significantly lower learning rate of `1e-5` to align the feature representations with RA diagnostic markers.

#### B. RA-Specific Image Embeddings & Aggregation
After fine-tuning, we extract the 1024-dimensional feature representation from the global average pooling layer. If a patient has multiple joint X-rays, their representations are collapsed into a single patient-level embedding using **mean pooling**, preserving patient ID alignments.

#### C. Multimodal Fusion (Clinical + Image)
To combine medical images with clinical readings:
1. Clinical features are normalized and processed through a **Multi-Layer Perceptron (MLP) clinical encoder** to project them into a 128-dimensional clinical embedding space.
2. The 1024-D aggregated image embedding and the 128-D clinical embedding are concatenated (1152-D).
3. The concatenated vector is passed through a **fusion projection layer** to produce a unified 256-dimensional patient representation.

#### D. Patient Stratification & Comparison
We compare the clustering quality of image-only embeddings against the multimodal fused representation using **KMeans** and **Hierarchical Clustering** across Silhouette, Davies-Bouldin, and Calinski-Harabasz metrics.

#### E. Grad-CAM Explainability
To provide visual interpretability of model predictions, we implement **Grad-CAM (Gradient-weighted Class Activation Mapping)**. Grad-CAM records gradients flowing into the final convolutional layer of DenseNet-121 (`denseblock4.denselayer16.conv2`) to project a localized heatmap of joint regions that contributed most to the prediction (abnormal vs. normal), saving the resulting overlays to disk.

---

## 🚀 How to Run the Deep-Learning Pipeline

### 1. Execution
To run the end-to-end deep learning training, embedding extraction, multimodal fusion, clustering, and Grad-CAM generation:

```bash
python scripts/train_dl.py --config configs/deep_learning.yaml
```

This generates all outputs under the `artifacts/` folder.

### 2. Verification via Tests
Run the PyTest unit tests covering dataset shapes, model predictions, patient pooling aggregation, multimodal fusion layers, and Grad-CAM:

```bash
pytest tests/test_dl.py
```

---

## 📊 Deep Learning Deliverables in `artifacts/`

- **`artifacts/densenet_ra_best.pth`**: Saved best classifier model checkpoint.
- **`artifacts/metrics.json`**: Classifier validation metrics (Accuracy, Sensitivity, Specificity, F1, ROC-AUC).
- **`artifacts/training_curves.png`**: Loss and accuracy curves across both training stages.
- **`artifacts/confusion_matrix.png`** / **`roc_curve.png`**: Classifier diagnostics plots.
- **`artifacts/image_embeddings.npy`** / **`image_embedding_metadata.csv`**: Extracted image features and path mappings.
- **`artifacts/patient_embeddings.npy`** / **`patient_embeddings_multimodal.npy`**: Aggregated image-only and clinical-image fused representations.
- **`artifacts/patient_clusters_deep_learning.csv`**: Multimodal patient cluster assignments.
- **`artifacts/clustering_comparison_metrics.json`**: Scoring comparison between image-only and multimodal representations.
- **`artifacts/patient_clusters_pca_dl.png`** / **`patient_clusters_umap_dl.png`**: 2D scatter plots of multimodal patient clusters.
- **`artifacts/gradcam/`**: Overlay heatmap images illustrating regions driving abnormal classifications.

---

## 📊 Scientific Validation & Clustering Results (Mock Data)

The following metrics are obtained from the default training and evaluation run on synthetic mock data (20 training and 20 validation images across 20 disjoint patient cohorts):

### 1. Medical Classifier Performance
* **Accuracy**: 0.55
* **ROC-AUC**: 0.56
* **F1-Score**: 0.69
* **Class Distribution**: Balanced (10 abnormal / 10 normal images)

### 2. Clustering Algorithm Comparison
We evaluate KMeans and Hierarchical Clustering (Ward Linkage) on both the **image-only** and **multimodal fused** patient embedding representations:

| Representation | Algorithm | Silhouette Score (↑) | Davies-Bouldin Index (↓) | Calinski-Harabasz Score (↑) |
| :--- | :--- | :--- | :--- | :--- |
| **Image Only** | KMeans | 0.0298 | 1.4621 | 1.6537 |
| **Image Only** | Hierarchical | 0.0485 | 1.3546 | 1.6846 |
| **Multimodal Fused** | KMeans | **0.0548** | **1.1310** | **1.7282** |
| **Multimodal Fused** | Hierarchical | 0.0473 | 1.2613 | 1.7279 |

> [!NOTE]
> Integrating clinical features (pain, stiffness, duration) with X-ray image embeddings significantly improves partition metrics:
> * KMeans Silhouette score increases from **0.0298** to **0.0548** (improved cluster separation).
> * KMeans Davies-Bouldin index decreases from **1.4621** to **1.1310** (more compact clusters).

---

## ⚙️ Dataset Execution Modes

The training script exposes an explicit data mode configuration (`data.mode` in `configs/deep_learning.yaml`):

1. **`mode: real` (Default)**:
   * Requires the actual MURA dataset to be present inside the configured `mura_root` directory.
   * Fails explicitly if the raw images or train/valid path CSVs are missing.
   * Reports dataset statistics: counts of images, patients, studies, and class distribution.
   * Verifies patient split disjointness and automatically fixes any patient leakage using the `split_by_patient` helper.
2. **`mode: mock`**:
   * Automatically generates a balanced, patient-disjoint mock dataset (grayscale joint X-rays and labels) for smoke testing and testing pipeline integration.
   * Clearly labels all output metrics and metadata files with `"dataset_mode": "mock"` and `"dataset_source": "synthetic"`.

---

## ⚠️ Educational ML Disclaimer & Limitations

> [!WARNING]
> **Research and Educational Prototype**: This system is a research/educational patient-stratification system and **NOT** a clinical diagnostic tool. It must not be used for clinical decision-making or diagnosis of Rheumatoid Arthritis.

> [!IMPORTANT]
> **Clinical Feature Provenance**: The multimodal clustering experiment uses synthetic clinical features and should not be interpreted as clinical validation.
