# Automated Plant Disease Detection Using Deep Learning and Cloud Deployment

**Project Name:** LeafGuard AI  
**Domain:** Computer Vision | Deep Learning | Agriculture Tech  
**Dataset:** PlantVillage (`54,305` labeled RGB leaf images across `38` classes and `14` crop species)  
**Champion Model:** `EfficientNet-B0` (Transfer Learning) — **`96.26%` Held-Out Test Accuracy**, **`96.22%` Macro F1**, **`15.76 MB`**, **`79.2 ms` CPU Latency**

---

## 1. Executive Summary
Manual inspection of crop foliage for plant diseases is slow, error-prone, and inaccessible to many smallholder farmers. **LeafGuard AI** addresses this with an end-to-end, lightweight computer vision system that:
1. Classifies uploaded leaf images into **38 healthy and diseased categories across 14 crop species**.
2. Explains every prediction visually using **Grad-CAM** lesion attention heatmaps.
3. Returns **actionable agronomic recommendations** (severity, pathogen/cause, treatment, prevention) for all 38 classes.
4. Runs in real time on CPU via a responsive, cloud-ready **Streamlit** web application (`app.py`) using standalone model weights (`models/best_model.pt`).

---

## 2. Dataset & Preprocessing Pipeline
- **Source:** `BrandonFors/Plant-Diseases-PlantVillage-Dataset` (Parquet mirror of Kaggle `emmarex/plantdisease`).
- **Full Dataset Scale:** **54,305** RGB images (`43,456` official train + `10,849` official test), natively `256×256` pixels.
- **Health Balance:** `39,221` diseased (`72.22%`) vs. `15,084` healthy (`27.78%`).
- **Crop Species (14):** Tomato (`18,160`), Orange (`5,507`), Soybean (`5,090`), Grape (`4,062`), Corn/Maize (`3,852`), Apple (`3,171`), Peach (`2,657`), Bell Pepper (`2,475`), Potato (`2,152`), Cherry (`1,906`), Squash (`1,835`), Strawberry (`1,565`), Blueberry (`1,502`), Raspberry (`371`).
- **Stratified Evaluation Split:** `6,764` train / `1,128` validation / **`2,945` held-out test** images covering all 38 classes.
- **Preprocessing & Augmentation:**
  - Resize to `224×224` (`128×128` for scratch Baseline CNN), scale to `[0, 1]`, normalize with ImageNet mean/std.
  - Training augmentations: random horizontal/vertical flips, `±20°` rotation, affine translation (`±6%`) and scale (`0.9×–1.1×`), and brightness/contrast/saturation/hue jitter.

![Dataset Distribution](../outputs/figures/dataset_distribution.png)

![Augmentation Preview](../outputs/figures/augmentation_preview.png)

---

## 3. Model Development & Comparative Evaluation
Three PyTorch architectures were trained and evaluated on the **exact same `2,945`-image held-out test set** (`ResNet50` is also implemented in `src/models.py`):

| Model | Input | Accuracy | Macro Precision | Macro Recall | Macro F1 | Weighted F1 | Params (M) | Size (MB) | Median CPU Latency |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **EfficientNet-B0 (Transfer)** | `224×224` | **`96.26%`** | **`96.28%`** | **`96.21%`** | **`96.22%`** | **`96.26%`** | `4.06` | `15.76` | `79.2 ms` |
| **MobileNetV2 (Transfer)** | `224×224` | **`94.60%`** | `94.61%` | `94.52%` | `94.50%` | `94.58%` | `2.27` | `8.90` | `68.0 ms` |
| **Baseline CNN (Scratch)** | `128×128` | `59.56%` | `60.79%` | `60.44%` | `57.00%` | `57.19%` | `0.46` | `1.79` | `17.8 ms` |

### Key Finding
Transfer learning boosted held-out accuracy by **+36.70 percentage points** over the custom CNN trained from scratch (`59.56% → 96.26%`), while keeping the deployment checkpoint lightweight (`15.76 MB`) and fast on CPU (`79.2 ms/image`).

During Stage 2 fine-tuning, keeping `BatchNorm` layers frozen in `.eval()` mode prevented running-statistic drift on small batches (lifting Stage 2 validation accuracy from `69.7%` → **`95.12%`**, with Stage 1 peak at **`97.34%`** selected by the best-checkpoint guard).

![Model Comparison](../outputs/figures/model_comparison.png)

![Training Curves](../outputs/figures/training_curves.png)

---

## 4. Confusion Matrix, Per-Class Performance & Explainability (Grad-CAM)
- Across all **38 classes**, every class achieved high recall along the main diagonal of the normalized confusion matrix.
- On **Grad-CAM**, `6/6` showcase diseases were predicted **correctly**, with warm red activation maps concentrating directly on fungal lesions, rust pustules, and blighted tissue.

![Confusion Matrix](../outputs/figures/confusion_matrix.png)

![Per-Class F1](../outputs/figures/per_class_f1.png)

![Grad-CAM Showcase](../outputs/figures/gradcam_showcase.png)

---

## 5. Web Application & Cloud Deployment
- **Framework:** Streamlit (`app.py`), decoupled cleanly from training scripts.
- **Standalone Artifact:** Loads `models/best_model.pt` and `models/model_metadata.json` via `@st.cache_resource`.
- **Interactive Features:**
  - Upload JPG/PNG leaf image or test 12 built-in held-out demo leaves.
  - Real-time disease prediction, confidence score, CPU latency, and severity badge.
  - Side-by-side Grad-CAM heatmap & adjustable leaf overlay opacity slider.
  - Actionable pathogen, treatment, and prevention advice for **all 38 classes**.
  - Top-5 class probability table & chart + sidebar model switcher.
- **Cloud Hosting:** Ready for 1-click deployment on **Streamlit Community Cloud**, **Hugging Face Spaces**, or **Render** using the included `requirements.txt` and `.gitignore`.

---

## 6. Project Timeline & Milestones (6-Week Plan)

| Phase | Milestone | Key Deliverables | Status |
| :--- | :--- | :--- | :--- |
| **Week 1** | Setup & Data Exploration | Download PlantVillage (`54,305` images), EDA & distribution charts | Completed |
| **Week 2** | Preprocessing & Baseline CNN | Resize/normalize/augment pipeline; train custom 4-block CNN | Completed |
| **Week 3** | Transfer Learning | Train & fine-tune MobileNetV2 & EfficientNet-B0 with cached features | Completed |
| **Week 4** | Evaluation & Explainability | Held-out test metrics, 38×38 confusion matrix, per-class F1, Grad-CAM | Completed |
| **Week 5** | Streamlit Web App | Interactive UI, demo gallery, recommendation engine, model switcher | Completed |
| **Week 6** | Documentation & Deployment | Executed `.ipynb`, PDF/Markdown reports, README, cloud deploy guide | Completed |

---

## 7. Limitations & Future Improvements
- **Real-Field Generalization:** PlantVillage images were captured on controlled backgrounds; fine-tuning with field datasets (e.g., *PlantDoc*) will improve robustness against clutter and shadows.
- **Multi-Disease Localization:** Object detection (YOLO) or semantic segmentation could detect multiple concurrent diseases and estimate infected leaf area %.
- **Offline Mobile Deployment:** Exporting `best_model.pt` to ONNX/INT8 enables offline inference on smartphones in low-connectivity rural areas.
