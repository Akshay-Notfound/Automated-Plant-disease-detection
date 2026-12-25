"""Programmatically build the complete Jupyter Notebook (Plant_Disease_Detection.ipynb)."""

from __future__ import annotations

from pathlib import Path

import nbformat as nbf

from src.config import PROJECT_ROOT


def md(text: str) -> nbf.NotebookNode:
    return nbf.v4.new_markdown_cell(text.strip() + "\n")


def code(text: str) -> nbf.NotebookNode:
    return nbf.v4.new_code_cell(text.strip() + "\n")


def build_notebook() -> Path:
    nb = nbf.v4.new_notebook()
    nb.metadata = {
        "kernelspec": {
            "display_name": "Python 3",
            "language": "python",
            "name": "python3",
        },
        "language_info": {
            "name": "python",
            "version": "3.14",
        },
    }

    cells = [
        md(
            """
# Automated Plant Disease Detection Using Deep Learning & Cloud Deployment

**Domain:** Computer Vision | Deep Learning | Agriculture Tech  
**Dataset:** PlantVillage (`54,305` labeled RGB leaf images across `38` classes and `14` crop species)  
**Models Compared:** Custom 4-Block Baseline CNN (scratch) vs. **MobileNetV2** & **EfficientNet-B0** (transfer learning)  
**Explainability:** Grad-CAM lesion attention heatmaps  
**Deployment:** Interactive Streamlit Web App (`app.py`) with standalone PyTorch checkpoints (`models/best_model.pt`)  
**🚀 Live Deployed App:** [https://automated-plant-disease-detection-92s5694n92viqimcm3zu85.streamlit.app/](https://automated-plant-disease-detection-92s5694n92viqimcm3zu85.streamlit.app/)

---

## Problem Statement & Business Use Cases
Plant diseases threaten global food security by reducing crop yields. Manual inspection is slow, subjective, and difficult to scale for smallholder farmers. This notebook walks through the complete end-to-end solution:

- **Farmers:** Upload a leaf image and receive instant disease diagnosis plus actionable treatment guidance.
- **Agri-Tech Startups:** Embed lightweight, CPU-friendly models (`~9–16 MB`) into advisory platforms.
- **Education:** Demonstrate transfer learning, evaluation metrics, and explainable AI (Grad-CAM).
- **Rural Communities:** Deliver cost-effective crop health monitoring accessible from any browser or mobile device.
            """
        ),
        md("## 1. Setup, Imports & Project Configuration"),
        code(
            """
import json
import sys
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from PIL import Image
from IPython.display import display, Image as IPyImage

# Ensure project root is importable
PROJECT_ROOT = Path.cwd()
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import (
    CLASS_NAMES,
    FIGURES_DIR,
    IMAGE_SIZE,
    METRICS_DIR,
    MODELS_DIR,
    SAMPLE_IMAGES_DIR,
    display_label,
    format_class_name,
)
from src.data_prep import get_augment_only_transforms, get_eval_transforms
from src.gradcam import GradCAM, overlay_heatmap
from src.models import build_model, count_parameters, get_target_layer
from src.recommendations import get_recommendation

plt.rcParams.update({"figure.dpi": 120, "font.size": 9})
print(f"PyTorch: {torch.__version__} | CUDA available: {torch.cuda.is_available()}")
print(f"Configured classes: {len(CLASS_NAMES)} | Target image size: {IMAGE_SIZE}x{IMAGE_SIZE}")
            """
        ),
        md("## 2. Dataset Overview & Exploratory Data Analysis (All 54,305 Images)"),
        code(
            """
dataset_stats = json.loads((METRICS_DIR / "dataset_stats.json").read_text(encoding="utf-8"))

summary_df = pd.DataFrame([
    ("Source Dataset", dataset_stats["source_dataset"]),
    ("Full Total Images", f"{dataset_stats['full_total_images']:,}"),
    ("Full Train / Test Split", f"{dataset_stats['full_train_images']:,} / {dataset_stats['full_test_images']:,}"),
    ("Classes / Crop Species", f"{dataset_stats['num_classes']} classes / {dataset_stats['num_crops']} crops"),
    ("Diseased Images", f"{dataset_stats['diseased_images']:,} ({dataset_stats['diseased_pct']}%)"),
    ("Healthy Images", f"{dataset_stats['healthy_images']:,} ({dataset_stats['healthy_pct']}%)"),
    ("Stratified Train / Val / Test Subsets",
     f"{dataset_stats['subset_train_images']:,} / {dataset_stats['subset_val_images']:,} / {dataset_stats['subset_test_images']:,}"),
], columns=["Metric", "Value"])
display(summary_df)

crop_df = pd.DataFrame(
    list(dataset_stats["crop_distribution"].items()),
    columns=["Crop Species", "Total Images"],
)
crop_df["Share (%)"] = (crop_df["Total Images"] / dataset_stats["full_total_images"] * 100).round(2)
display(crop_df)
            """
        ),
        md("### 2.1 Class Distribution, Crop Breakdown & Healthy vs. Diseased Balance"),
        code(
            """
classes_df = pd.DataFrame(dataset_stats["classes"])
display(classes_df[["label_id", "crop", "condition", "full_train", "full_test", "full_total", "subset_train", "subset_val", "subset_test"]].head(12))

display(IPyImage(filename=str(FIGURES_DIR / "dataset_distribution.png"), width=1050))
            """
        ),
        md("### 2.2 Representative Held-Out PlantVillage Leaf Samples"),
        code(
            """
display(IPyImage(filename=str(FIGURES_DIR / "sample_leaves_grid.png"), width=880))
            """
        ),
        md(
            """
## 3. Image Preprocessing & Data Augmentation Pipeline
All transfer learning images are resized to `224×224`, scaled to `[0, 1]`, and normalized with ImageNet channel statistics (`mean=[0.485, 0.456, 0.406]`, `std=[0.229, 0.224, 0.225]`). During training, geometric and photometric augmentations improve generalization:
- Random horizontal (`p=0.5`) and vertical (`p=0.25`) flips
- Random rotation (`±20°`)
- Random affine shift (`±6%`) and zoom (`0.9×–1.1×`)
- Brightness, contrast, saturation, and subtle hue jitter
            """
        ),
        code(
            """
display(IPyImage(filename=str(FIGURES_DIR / "augmentation_preview.png"), width=1050))
            """
        ),
        md(
            """
## 4. Model Architectures: Baseline CNN vs. Transfer Learning
We compare three PyTorch models trained on the same stratified PlantVillage splits (plus `ResNet50` supported directly in `src/models.py`):
1. **Baseline CNN (Scratch):** 4 convolutional blocks (`Conv2d → BatchNorm → ReLU → MaxPool`) + adaptive average pooling + MLP head (`128×128` input).
2. **MobileNetV2 (Transfer Learning):** Lightweight inverted-residual ImageNet backbone (`224×224` input) ideal for mobile/cloud CPU serving.
3. **EfficientNet-B0 (Transfer Learning):** Compound-scaled MBConv ImageNet backbone with Squeeze-and-Excitation attention (`224×224` input).

### Two-Stage CPU-Friendly Training Strategy
- **Stage 1:** Extract frozen ImageNet features (cached cleanly to disk) and train the classification head with `AdamW`, label smoothing (`0.05`), and `CosineAnnealingLR`.
- **Stage 2:** Fine-tune the final convolutional blocks with **frozen BatchNorm running statistics** to preserve pretrained feature scaling while adapting domain features and sharpening Grad-CAM attention.
            """
        ),
        code(
            """
arch_rows = []
for arch in ["baseline_cnn", "mobilenetv2", "efficientnet_b0", "resnet50"]:
    m = build_model(arch, pretrained=False)
    total_p, _ = count_parameters(m)
    arch_rows.append({
        "Architecture": arch,
        "Total Parameters (M)": round(total_p / 1e6, 2),
        "Default Input": "128x128" if arch == "baseline_cnn" else "224x224",
    })
display(pd.DataFrame(arch_rows))
            """
        ),
        md("## 5. Training Curves (Validation Accuracy & Cross-Entropy Loss)"),
        code(
            """
history_data = json.loads((METRICS_DIR / "training_history.json").read_text(encoding="utf-8"))
hist_summary = pd.DataFrame([
    {
        "Model": h["display_name"],
        "Input Size": f"{h['image_size']}x{h['image_size']}",
        "Params (M)": round(h["total_params"] / 1e6, 2),
        "Best Val Accuracy (%)": round(h["best_val_acc"] * 100, 2),
        "Epochs Logged": len(h["history"]["epoch"]),
        "Train Time (s)": h["train_time_sec"],
    }
    for h in history_data
])
display(hist_summary)

display(IPyImage(filename=str(FIGURES_DIR / "training_curves.png"), width=1020))
            """
        ),
        md("## 6. Held-Out Test Set Evaluation (`2,945` Unseen Images Across 38 Classes)"),
        code(
            """
eval_summary = json.loads((METRICS_DIR / "evaluation_summary.json").read_text(encoding="utf-8"))
comp_df = pd.read_csv(METRICS_DIR / "model_comparison.csv").sort_values("accuracy", ascending=False).reset_index(drop=True)

display_comp = comp_df.copy()
for col in ["accuracy", "precision_macro", "recall_macro", "f1_macro", "precision_weighted", "recall_weighted", "f1_weighted"]:
    display_comp[col] = (display_comp[col] * 100).round(2)

display(display_comp[[
    "model", "image_size", "accuracy", "precision_macro", "recall_macro",
    "f1_macro", "f1_weighted", "params_millions", "model_size_mb", "latency_ms_median"
]].rename(columns={
    "model": "Model",
    "image_size": "Input",
    "accuracy": "Accuracy (%)",
    "precision_macro": "Macro Prec (%)",
    "recall_macro": "Macro Rec (%)",
    "f1_macro": "Macro F1 (%)",
    "f1_weighted": "Weighted F1 (%)",
    "params_millions": "Params (M)",
    "model_size_mb": "Size (MB)",
    "latency_ms_median": "CPU Latency (ms)",
}))

print(f"Champion Model: {eval_summary['best_model_name']}")
print(f"Test Accuracy:  {eval_summary['metrics']['accuracy']*100:.2f}% (Target: >90%)")
print(f"Macro F1-Score: {eval_summary['metrics']['f1_macro']*100:.2f}%")
print(f"Checkpoint:     models/{eval_summary['checkpoint_file']} ({eval_summary['metrics']['model_size_mb']:.2f} MB)")

display(IPyImage(filename=str(FIGURES_DIR / "model_comparison.png"), width=1020))
            """
        ),
        md("## 7. Confusion Matrix & Per-Class Classification Report (All 38 Classes)"),
        code(
            """
report_df = pd.read_csv(METRICS_DIR / "classification_report.csv")
print("Top 8 Performing Classes:")
display(report_df.sort_values(["f1-score", "support"], ascending=[False, False]).head(8)[["display_name", "precision", "recall", "f1-score", "support"]])

print("Most Challenging 8 Classes:")
display(report_df.sort_values("f1-score", ascending=True).head(8)[["display_name", "precision", "recall", "f1-score", "support"]])

display(IPyImage(filename=str(FIGURES_DIR / "confusion_matrix.png"), width=900))
display(IPyImage(filename=str(FIGURES_DIR / "per_class_f1.png"), width=860))
            """
        ),
        md("## 8. Explainable AI: Grad-CAM Lesion Localization"),
        code(
            """
display(IPyImage(filename=str(FIGURES_DIR / "gradcam_showcase.png"), width=900))
            """
        ),
        md("## 9. Live Single-Image Inference, Grad-CAM & Agronomic Recommendation Demo"),
        code(
            """
# Load standalone champion model for deployment inference
best_ckpt_path = MODELS_DIR / "best_model.pt"
ckpt = torch.load(best_ckpt_path, map_location="cpu", weights_only=True)
model = build_model(ckpt["arch"], num_classes=ckpt["num_classes"], pretrained=False)
model.load_state_dict(ckpt["state_dict"])
model.eval()
tf = get_eval_transforms(ckpt["image_size"])
cam_engine = GradCAM(model, get_target_layer(model, ckpt["arch"]))

demo_paths = [
    SAMPLE_IMAGES_DIR / "tomato_late_blight.jpg",
    SAMPLE_IMAGES_DIR / "potato_early_blight.jpg",
    SAMPLE_IMAGES_DIR / "corn_common_rust.jpg",
    SAMPLE_IMAGES_DIR / "tomato_healthy.jpg",
]

fig, axes = plt.subplots(len(demo_paths), 3, figsize=(11, 3.2 * len(demo_paths)), facecolor="white")
for i, img_path in enumerate(demo_paths):
    img = Image.open(img_path).convert("RGB")
    x = tf(img).unsqueeze(0)
    t0 = time.perf_counter()
    cam, pred_idx, pred_prob, probs = cam_engine.generate(x)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    heatmap_pil, overlay_pil = overlay_heatmap(img, cam, alpha=0.45)

    raw_label = ckpt["class_names"][pred_idx]
    rec = get_recommendation(raw_label)

    axes[i, 0].imshow(img)
    axes[i, 0].set_title(f"Input: {img_path.stem.replace('_', ' ').title()}", fontweight="bold", fontsize=9)
    axes[i, 0].axis("off")

    axes[i, 1].imshow(heatmap_pil)
    axes[i, 1].set_title("Grad-CAM Heatmap", fontsize=9)
    axes[i, 1].axis("off")

    axes[i, 2].imshow(overlay_pil)
    axes[i, 2].set_title(f"Pred: {display_label(raw_label)}\\nConf: {pred_prob*100:.2f}% | {elapsed_ms:.0f} ms", fontweight="bold", fontsize=8.5, color="#065f46")
    axes[i, 2].axis("off")

    print(f"[{img_path.name}] -> {display_label(raw_label)} ({pred_prob*100:.2f}%, {elapsed_ms:.0f} ms)")
    print(f"   Severity: {rec['severity']} | Pathogen: {rec['pathogen']}")
    print(f"   Action:   {rec['action']}\\n")

cam_engine.remove_hooks()
fig.tight_layout()
plt.show()
            """
        ),
        md(
            """
## 10. Interactive Web App & Cloud Deployment

The interactive web application is implemented in **`app.py`** using **Streamlit** and strictly decoupled from training code:
- Upload any JPG/PNG leaf image or choose from 12 built-in held-out demo leaves.
- Switch between trained models (`Best Model`, `EfficientNet-B0`, `MobileNetV2`, `Baseline CNN`).
- View real-time confidence score, Top-5 class probability chart, adjustable Grad-CAM overlay, and structured treatment/prevention recommendations for all **38 classes**.

### Run Locally
```bash
streamlit run app.py
```

### Live Cloud Deployment (Streamlit Community Cloud)
**🚀 Live App URL:** [https://automated-plant-disease-detection-92s5694n92viqimcm3zu85.streamlit.app/](https://automated-plant-disease-detection-92s5694n92viqimcm3zu85.streamlit.app/)

To deploy your own copy:
1. Push repository (excluding `data/` via `.gitignore`) to GitHub.
2. Connect repo on [Streamlit Community Cloud](https://share.streamlit.io/).
3. Set main file path to `app.py` and Python version to `3.11+` (`requirements.txt` included).
4. Click **Deploy** — the app loads standalone `models/best_model.pt` automatically.

---

## 11. Project Timeline & Milestones (6-Week Plan)

| Phase | Milestone | Key Deliverables | Status |
| :--- | :--- | :--- | :--- |
| **Week 1** | Setup & Data Exploration | Download PlantVillage (`54,305` images), EDA charts & class balance | Completed |
| **Week 2** | Preprocessing & Baseline CNN | Resize/normalize/augment pipeline, custom 4-block CNN (`128×128`) | Completed |
| **Week 3** | Transfer Learning | Two-stage MobileNetV2 & EfficientNet-B0 (`224×224`) | Completed |
| **Week 4** | Evaluation & Explainability | Held-out test metrics, 38×38 confusion matrix, per-class F1, Grad-CAM | Completed |
| **Week 5** | Web App Development | Responsive Streamlit app, demo gallery, recommendation engine | Completed |
| **Week 6** | Documentation & Deployment | Executed `.ipynb`, PDF/Markdown reports, README, cloud deploy guide | Completed |
            """
        ),
    ]

    nb.cells = cells
    out_path = PROJECT_ROOT / "Plant_Disease_Detection.ipynb"
    nbf.write(nb, out_path)
    print(f"Created notebook -> {out_path} ({len(cells)} cells)")
    return out_path


if __name__ == "__main__":
    build_notebook()
