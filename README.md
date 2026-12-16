# 🚦 Road Accident Risk Analysis & Hotspot Detection (ML Paper)

Machine learning research notebooks, automated audit/bug-fix scripts, and methodology documentation for **Road Accident Risk Analysis & Spatial Hotspot Detection**.

---

## 📂 Repository Contents

| File | Description |
| :--- | :--- |
| `road_accident_risk_analysis.ipynb` | Primary analysis notebook for road accident risk modeling and spatial clustering. |
| `ml-mini-prject-75929e.ipynb` | Extended ML mini-project notebook covering data preprocessing, weather feature imputation, DBSCAN clustering, and evaluation. |
| `audit.py` | Automated notebook auditing script to inspect cell structure and detect issues. |
| `fix_bugs.py` | Script applying methodological fixes (e.g., mean weather imputation instead of zero/sentinel bias, cluster quality metrics). |
| `fix_runtime.py` | Runtime and execution reliability fixes for notebook cells. |
| `Untitled document.md` | Detailed technical review and patch notes (DBSCAN $k$-distance $\varepsilon$ selection, Silhouette & Davies-Bouldin cluster metrics, and preprocessing improvements). |

---

## 🚀 Key Methodology Highlights
- **Weather Feature Imputation**: Replaces sentinel/zero filling with column-mean imputation to avoid physical bias in temperature and wind features.
- **Spatial Clustering (DBSCAN)**: Uses Haversine metric with $k$-distance elbow plots ($k=8$, $\varepsilon=0.5\text{ km}$) to justify spatial density parameters.
- **Cluster Evaluation**: Evaluates non-noise spatial clusters using **Silhouette Score (Haversine)** and **Davies-Bouldin Index**.
