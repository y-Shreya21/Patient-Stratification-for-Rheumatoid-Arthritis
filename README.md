🚀 Patient Stratification for Rheumatoid Arthritis

A research-focused interactive pipeline for generating image embeddings, clustering patients, and discovering clinically meaningful subgroups.
.

🧪 Research Topic
Patient Stratification for Rheumatoid Arthritis (RA) Using Multimodal Embeddings

This project explores how deep image embeddings (X-rays/ultrasound images) combined with clinical data can improve patient subgrouping in Rheumatoid Arthritis.
The goal is to:

Identify hidden phenotypes within RA patients

Stratify patients based on severity / disease progression

Support precision treatment decisions

Provide a reproducible analytic workflow for clinical research

This repo includes preprocessing scripts, embedding generation, clustering methods (K-Means, UMAP, hierarchical), and visualization tools.

📌 Overview

This repository provides an interactive, modular pipeline to run:

Data preprocessing

Image embedding generation

Dimensionality reduction

Patient clustering

Visualization of disease subgroups

Includes both research mode and interactive demo mode for quick testing.

✨ Features

🔹 Multimodal data processing (images + clinical)

🔹 Embedding extraction (e.g., ResNet, ViT, CLIP)

🔹 UMAP / PCA dimensionality reduction

🔹 KMeans / Agglomerative clustering

🔹 Heatmaps + cluster visualization

🔹 Interactive CLI demo

🔹 Configurable research pipeline (config.yaml)

🧰 Installation
1️⃣ Clone the repository
git clone https://github.com/y-Shreya21/Patient-Stratification-for-Rheumatoid-Arthritis.git
cd ra-patient-stratification
2️⃣ Create and activate a virtual environment
python -m venv .venv
source .venv/bin/activate   # macOS / Linux
# .venv\Scripts\activate    # Windows
3️⃣ Install dependencies
pip install -r requirements.txt

Research Workflow
1. Preprocessing

Standardize patient IDs

Normalize clinical variables

Resize images → tensors

2. Embedding Generation

Supports:

ResNet50

ViT

CLIP
Embeddings stored in .npz / .npy.
3. Dimensionality Reduction
python -m myproject.reduce --method umap
4. Clustering
python -m myproject.cluster --embeddings artifacts/embeddings/emb.npy --k 4

5. Visualization

UMAP plots

Heatmaps

Cluster separation figures

📊 Example Usage
Generate embeddings
python -m myproject.embed --input data/processed.csv --outdir artifacts/embeddings

Plot clusters
python -m myproject.visualize --clusters artifacts/clusters.json

🎮 Interactive Demo Script (included)

demo_cli.py is already complete — it lets users try the pipeline steps one by one.

⚙️ Configuration Example

config.yaml:

data:
  images_folder: data/images
  clinical_file: data/clinical.csv

model:
  embedding_model: "resnet50"
  embedding_dim: 2048

clustering:
  method: "kmeans"
  n_clusters: 4

🧪 Development
Run tests
pytest -q

Lint
flake8 .

❓ Troubleshooting
Problem	Likely Cause	Fix
Embeddings have negative values	Normal for many models	No issue
Slow GPU/CPU	Not using CUDA	Check torch.cuda.is_available()
File not found	Wrong working directory	Print os.getcwd()
🤝 Contributing

Feel free to open:

Issues

Feature requests

Pull requests
