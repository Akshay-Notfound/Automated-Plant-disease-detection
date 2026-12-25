<div align="center">

<!-- Animated Hero Banner -->
<img src="assets/hero_banner.svg" alt="LeafGuard AI — Automated Plant Disease Detection" width="100%"/>

<br/><br/>

<!-- Badges -->
<p>
  <a href="https://automated-plant-disease-detection-92s5694n92viqimcm3zu85.streamlit.app/"><img src="https://img.shields.io/badge/LIVE_DEMO-Streamlit_Cloud-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white" alt="Live Streamlit App"/></a>
  <img src="https://img.shields.io/badge/Python-3.11%2B-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python"/>
  <img src="https://img.shields.io/badge/PyTorch-2.x-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white" alt="PyTorch"/>
  <img src="https://img.shields.io/badge/EfficientNet--B0-96.26%25_Acc-10B981?style=for-the-badge" alt="Accuracy"/>
  <img src="https://img.shields.io/badge/Grad--CAM-Explainable_AI-7C3AED?style=for-the-badge" alt="Grad-CAM"/>
  <img src="https://img.shields.io/badge/Dataset-PlantVillage_54K-0284C7?style=for-the-badge" alt="PlantVillage"/>
</p>

<h3>Real-time plant disease diagnosis across <strong>38 classes &amp; 14 crops</strong> with <strong>Grad-CAM lesion localization</strong> and actionable agronomic guidance.</h3>

<p>
  <a href="https://automated-plant-disease-detection-92s5694n92viqimcm3zu85.streamlit.app/"><strong>🚀 Try Live App</strong></a> •
  <a href="#-live-grad-cam-demo"><strong>Grad-CAM Demo</strong></a> •
  <a href="#-model-benchmarks"><strong>Benchmarks</strong></a> •
  <a href="#-visual-outputs--analysis"><strong>Charts &amp; Visuals</strong></a> •
  <a href="#-interactive-project-structure"><strong>Architecture</strong></a> •
  <a href="#-quick-start"><strong>Quick Start</strong></a> •
  <a href="docs/Plant_Disease_Detection_Report.pdf"><strong>PDF Report</strong></a> •
  <a href="Plant_Disease_Detection.ipynb"><strong>Jupyter Notebook</strong></a>
</p>

</div>

---

## 📊 Key Metrics at a Glance

<div align="center">
  <img src="assets/kpi_cards.svg" alt="Key Metrics: 96.26% Accuracy, 96.22% Macro F1, 54,305 Images, 79.2 ms Latency" width="100%"/>
</div>

---

## ✨ Live Grad-CAM Demo

Smooth cross-fade transition across **real held-out PlantVillage test leaves** (`Original Leaf → Grad-CAM Heatmap → Lesion Overlay`) predicted live by our standalone **`models/best_model.pt`** (`EfficientNet-B0`):

<div align="center">
  <img src="assets/gradcam_transition.gif" alt="Grad-CAM transition animation across real diseased leaf samples" width="92%"/>
</div>

---

## 🔄 End-to-End Architecture Pipeline

<div align="center">
  <img src="assets/pipeline.svg" alt="Animated End-to-End Pipeline: Upload -> Preprocess -> EfficientNet-B0 -> Grad-CAM -> Actionable Advice" width="100%"/>
</div>

### Business Use Cases
| Audience | Value Delivered |
| :--- | :--- |
| **Farmers** | Instant smartphone leaf diagnosis with severity level, pathogen cause, and treatment steps. |
| **Agri-Tech Startups** | Lightweight `15.76 MB` PyTorch checkpoint ready to embed into advisory APIs. |
| **Students & Researchers** | Executed end-to-end Jupyter notebook comparing scratch CNN vs. transfer learning + Grad-CAM. |
| **Rural Communities** | Fast CPU-only inference (`79.2 ms/image`) requiring zero GPU infrastructure. |

---

## 🏆 Model Benchmarks

Evaluated on the **exact same `2,945` unseen held-out test images across all `38` PlantVillage classes**:

| Model | Input | Test Accuracy | Macro Precision | Macro Recall | Macro F1 | Weighted F1 | Params | Checkpoint | CPU Latency |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 🥇 **EfficientNet-B0 (Transfer)** | `224×224` | **`96.26%`** | **`96.28%`** | **`96.21%`** | **`96.22%`** | **`96.26%`** | `4.06M` | `15.76 MB` | `79.2 ms` |
| 🥈 **MobileNetV2 (Transfer)** | `224×224` | **`94.60%`** | `94.61%` | `94.52%` | `94.50%` | `94.58%` | `2.27M` | `8.90 MB` | `68.0 ms` |
| 🥉 **Baseline CNN (Scratch)** | `128×128` | `59.56%` | `60.79%` | `60.44%` | `57.00%` | `57.19%` | `0.46M` | `1.79 MB` | `17.8 ms` |

> **Key Engineering Insight:** Transfer learning delivers a **`+36.70` percentage point** accuracy jump over the custom CNN trained from scratch (`59.56% → 96.26%`). Freezing `BatchNorm` running statistics during Stage 2 fine-tuning prevented small-batch drift and stabilized adaptation (`69.7% → 95.12%`, with best-checkpoint guard retaining the `97.34%` validation peak).

---

## 📈 Visual Outputs & Analysis

### Model Comparison & Training Dynamics
<p align="center">
  <img src="outputs/figures/model_comparison.png" alt="Model Comparison on Held-Out Test Set" width="96%"/>
</p>
<p align="center">
  <img src="outputs/figures/training_curves.png" alt="Validation Accuracy and Loss Curves" width="96%"/>
</p>

<details open>
<summary><strong>🔥 Grad-CAM Explainability Showcase (6/6 Correct Lesion Localization)</strong></summary>
<br/>
<p align="center">
  <img src="outputs/figures/gradcam_showcase.png" alt="Grad-CAM Explainability Showcase" width="88%"/>
</p>
</details>

<details>
<summary><strong>🧩 Confusion Matrix (All 38 Classes — Normalized)</strong></summary>
<br/>
<p align="center">
  <img src="outputs/figures/confusion_matrix.png" alt="Normalized 38x38 Confusion Matrix" width="90%"/>
</p>
</details>

<details>
<summary><strong>📊 Per-Class F1-Score Across All 38 Categories</strong></summary>
<br/>
<p align="center">
  <img src="outputs/figures/per_class_f1.png" alt="Per-Class F1-Score Chart" width="88%"/>
</p>
</details>

<details>
<summary><strong>🌿 PlantVillage Dataset EDA (54,305 Images, 14 Crops, 38 Classes)</strong></summary>
<br/>
<p align="center">
  <img src="outputs/figures/dataset_distribution.png" alt="PlantVillage Dataset Distribution" width="95%"/>
</p>
<p align="center">
  <img src="outputs/figures/sample_leaves_grid.png" alt="Representative Held-Out PlantVillage Leaf Samples" width="85%"/>
</p>
<p align="center">
  <img src="outputs/figures/augmentation_preview.png" alt="Data Augmentation Pipeline Preview" width="96%"/>
</p>
</details>

---

## 🗂️ Interactive Project Structure

<div align="center">
  <img src="assets/project_structure.svg" alt="Interactive Animated Project Architecture & Directory Map" width="100%"/>
</div>

### 🔗 Module Dependency Flow

```mermaid
flowchart LR
    D["PlantVillage Dataset<br/>(54,305 images)"] --> P["src/data_prep.py<br/>EDA &amp; Augmentation"]
    P --> T["src/train.py<br/>Two-Stage Training"]
    M["src/models.py<br/>CNN • MobileNetV2 • EfficientNet"] --> T
    T --> W["models/best_model.pt<br/>EfficientNet-B0 (15.76 MB)"]
    W --> E["src/evaluate.py<br/>Metrics &amp; Charts"]
    W --> G["src/gradcam.py<br/>Attention Heatmaps"]
    R["src/recommendations.py<br/>38-Class Advice"] --> A["app.py<br/>Streamlit Cloud App"]
    G --> A
    W --> A
    E --> DOC["docs/ Report + .ipynb"]
```

### 📂 Click Any Folder to Explore Files

<details>
<summary><strong>📱 Entry Points &amp; Configuration</strong> — <code>app.py</code>, <code>Plant_Disease_Detection.ipynb</code>, <code>requirements.txt</code></summary>
<br/>

| File | Purpose | Size |
| :--- | :--- | :---: |
| [`app.py`](app.py) | Interactive Streamlit web app (upload, demo leaves, Grad-CAM slider, model switcher) | `16 KB` |
| [`Plant_Disease_Detection.ipynb`](Plant_Disease_Detection.ipynb) | Executed Jupyter notebook (`24` cells, `8` embedded PNG charts, live inference demo) | `11.85 MB` |
| [`requirements.txt`](requirements.txt) | Python packages for training, evaluation, and cloud deployment | `1 KB` |
| [`.gitignore`](.gitignore) | Excludes raw/processed `data/` shards & caches while keeping models & outputs | `1 KB` |

</details>

<details>
<summary><strong>⚙️ <code>src/</code></strong> — 10 Modular Python Scripts (Data, Training, Grad-CAM, Reporting)</summary>
<br/>

| Module | Role in Pipeline |
| :--- | :--- |
| [`src/config.py`](src/config.py) | Central paths, image constants (`224×224`), and all `38` PlantVillage class labels |
| [`src/data_prep.py`](src/data_prep.py) | Downloads Parquet shards, runs full 54K EDA, extracts stratified splits & augmentation visuals |
| [`src/models.py`](src/models.py) | Builds `BaselineCNN`, `MobileNetV2`, `EfficientNet-B0`, and `ResNet50` + Grad-CAM layer hooks |
| [`src/train.py`](src/train.py) | CPU-optimized 2-stage training with cached features & BN-frozen fine-tuning |
| [`src/evaluate.py`](src/evaluate.py) | Evaluates on `2,945` unseen test images, benchmarks latency, saves `best_model.pt` & charts |
| [`src/gradcam.py`](src/gradcam.py) | Reusable PyTorch Grad-CAM heatmap + overlay blending engine |
| [`src/recommendations.py`](src/recommendations.py) | Structured severity, pathogen, action & prevention guidance for all `38` classes |
| [`src/generate_report.py`](src/generate_report.py) | Generates styled multi-page PDF project report |
| [`src/build_notebook.py`](src/build_notebook.py) | Programmatically builds `Plant_Disease_Detection.ipynb` |
| [`src/build_readme_assets.py`](src/build_readme_assets.py) | Generates animated SVG banners, pipeline, KPI cards & Grad-CAM cross-fade GIF |

</details>

<details>
<summary><strong>🧠 <code>models/</code></strong> — Standalone Saved PyTorch Checkpoints (<code>42.2 MB</code>)</summary>
<br/>

| Artifact | Architecture | Test Accuracy | Size |
| :--- | :--- | :---: | :---: |
| [`models/best_model.pt`](models/best_model.pt) | **EfficientNet-B0 (Champion ★)** | **`96.26%`** | `15.76 MB` |
| [`models/efficientnet_b0.pt`](models/efficientnet_b0.pt) | EfficientNet-B0 (Transfer) | `96.26%` | `15.76 MB` |
| [`models/mobilenetv2.pt`](models/mobilenetv2.pt) | MobileNetV2 (Transfer) | `94.60%` | `8.90 MB` |
| [`models/baseline_cnn.pt`](models/baseline_cnn.pt) | Baseline CNN (Scratch) | `59.56%` | `1.79 MB` |
| [`models/model_metadata.json`](models/model_metadata.json) | Deployment config, class list & benchmark metrics | — | `3 KB` |

</details>

<details>
<summary><strong>📊 <code>outputs/</code></strong> — 8 Figures, 6 Metrics Files &amp; 12 Demo Leaf Samples</summary>
<br/>

| Subfolder | Contents |
| :--- | :--- |
| [`outputs/figures/`](outputs/figures/) | `dataset_distribution.png`, `sample_leaves_grid.png`, `augmentation_preview.png`, `training_curves.png`, `model_comparison.png`, `confusion_matrix.png`, `per_class_f1.png`, `gradcam_showcase.png` |
| [`outputs/metrics/`](outputs/metrics/) | `model_comparison.csv`, `classification_report.csv`, `classification_report.json`, `evaluation_summary.json`, `dataset_stats.json`, `training_history.json` |
| [`outputs/sample_images/`](outputs/sample_images/) | `12` held-out PlantVillage JPG leaves used by the Streamlit demo selector |

</details>

<details>
<summary><strong>🎨 <code>assets/</code> &amp; 📄 <code>docs/</code></strong> — Animated README Media &amp; Project Reports</summary>
<br/>

| File | Description |
| :--- | :--- |
| [`assets/hero_banner.svg`](assets/hero_banner.svg) | Animated gradient banner & leaf scanner reticle |
| [`assets/kpi_cards.svg`](assets/kpi_cards.svg) | Animated KPI progress cards |
| [`assets/gradcam_transition.gif`](assets/gradcam_transition.gif) | 35-frame real Grad-CAM cross-fade GIF (`1.63 MB`) |
| [`assets/pipeline.svg`](assets/pipeline.svg) | Animated 5-stage inference flow |
| [`assets/project_structure.svg`](assets/project_structure.svg) | Animated visual directory map above |
| [`assets/footer_wave.svg`](assets/footer_wave.svg) | Animated emerald/teal footer wave |
| [`docs/Plant_Disease_Detection_Report.pdf`](docs/Plant_Disease_Detection_Report.pdf) | Complete styled PDF deliverable (`8.0 MB`) |
| [`docs/PROJECT_REPORT.md`](docs/PROJECT_REPORT.md) | Markdown technical report with full results & timeline |

</details>

---

## 🚀 Quick Start

### 1. Clone & Install
```bash
git clone https://github.com/Akshay-Notfound/Automated-Plant-disease-detection.git
cd Automated-Plant-disease-detection
pip install -r requirements.txt
```

### 2. Launch the Interactive Web App
```bash
streamlit run app.py
```
Open **`http://localhost:8501`** — upload any JPG/PNG leaf image or pick from **12 built-in demo leaves**, tune the Grad-CAM overlay opacity, switch between models, and view Top-5 probabilities and agronomic recommendations.

### 3. Open the Executed Jupyter Notebook
```bash
jupyter lab Plant_Disease_Detection.ipynb
```

### 4. Reproduce Training & Evaluation from Scratch
```bash
python -m src.data_prep                                              # Download PlantVillage + EDA + splits
python -m src.train --models mobilenetv2,efficientnet_b0,baseline_cnn # Train all 3 models
python -m src.evaluate                                               # Evaluate + save best_model.pt + charts
python -m src.generate_report                                        # Build PDF report
python -m src.build_notebook                                         # Build notebook
python -m src.build_readme_assets                                    # Rebuild animated README assets
```

---

## ☁️ Cloud Deployment

- **🚀 Live Deployed App (Streamlit Community Cloud):** **[https://automated-plant-disease-detection-92s5694n92viqimcm3zu85.streamlit.app/](https://automated-plant-disease-detection-92s5694n92viqimcm3zu85.streamlit.app/)**
- **Deploy Your Own Copy:** Fork/push this repo → visit [share.streamlit.io](https://share.streamlit.io/) → select `app.py` → click **Deploy**.
- **Alternatives:** Hugging Face Spaces / Render / Railway using `streamlit run app.py --server.port $PORT --server.address 0.0.0.0`.
- Raw/processed datasets are excluded via `.gitignore`, while standalone deployment weights (`models/best_model.pt`) and visual deliverables are included directly.

---

## 🗓️ Project Timeline (6-Week Plan)

| Phase | Milestone | Key Deliverables | Status |
| :--- | :--- | :--- | :---: |
| **Week 1** | Setup & EDA | PlantVillage (`54,305` images), class balance & distribution charts | ✅ Done |
| **Week 2** | Preprocessing & Baseline | Resize/normalize/augment pipeline, 4-block scratch CNN | ✅ Done |
| **Week 3** | Transfer Learning | MobileNetV2 & EfficientNet-B0 with cached feature extraction + BN-frozen fine-tune | ✅ Done |
| **Week 4** | Evaluation & XAI | Held-out test metrics, 38×38 confusion matrix, per-class F1, Grad-CAM | ✅ Done |
| **Week 5** | Web Application | Streamlit app with upload, demo gallery, Top-5 chart & 38-class advice | ✅ Done |
| **Week 6** | Docs & Publishing | Executed `.ipynb`, PDF report, animated README & GitHub deployment | ✅ Done |

---

## 📚 Dataset Attribution
- Original Kaggle Dataset: [PlantVillage Disease Classification](https://www.kaggle.com/datasets/emmarex/plantdisease)
- Reproducible Parquet Mirror: [`BrandonFors/Plant-Diseases-PlantVillage-Dataset`](https://huggingface.co/datasets/BrandonFors/Plant-Diseases-PlantVillage-Dataset)
- Paper: Mohanty, S. P., Hughes, D. P., & Salathé, M. (2016). *Using deep learning for image-based plant disease detection*. Frontiers in Plant Science, 7, 1419.

<div align="center">
  <img src="assets/footer_wave.svg" alt="LeafGuard AI animated footer wave" width="100%"/>
</div>
