# 🧠 Patient Stratification for Rheumatoid Arthritis  
> ML-driven clustering & embedding-based stratification using image + clinical data  

---

<div align="center">

🚀 **Interactive Patient Stratification Pipeline**  
<br/>
🔍 Powered by: Python • NumPy • Pandas • Scikit-learn • UMAP • LLM-based embeddings  
<br/>
📦 Large Files Managed with Git LFS  

</div>

---

## 📌 **Table of Contents**
- [Overview](#-overview)
- [Project Workflow](#-project-workflow)
- [Directory Structure](#-directory-structure)
- [Installation](#-installation)
- [Usage](#-usage)
- [Results](#-results)
- [Models & Embeddings](#-models--embeddings)
- [FAQ](#-faq)
- [Citation](#-citation)

---

## 🧩 **Overview**

Rheumatoid Arthritis (RA) patients exhibit highly heterogeneous profiles.  
This project builds a **data-driven stratification pipeline** using:

- Patient Image Embeddings  
- Clinical Features  
- Dimensionality Reduction (UMAP/PCA)  
- Clustering (k-means, hierarchical, DBSCAN)  

The goal is to identify **meaningful subtypes** to support decisions in:  
✔ disease management  
✔ treatment personalization  
✔ risk prediction  

---

## 🎯 **Project Workflow**

```mermaid
graph TD
A[Load Patient Data] --> B[Generate Image Embeddings]
B --> C[Normalize + Clean Features]
C --> D[Dimensionality Reduction (UMAP/PCA)]
D --> E[Clustering]
E --> F[Evaluate + Visualize Subgroups]
