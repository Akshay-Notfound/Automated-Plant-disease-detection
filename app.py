"""Interactive Streamlit Web App — Automated Plant Disease Detection with Grad-CAM."""

from __future__ import annotations

import json
import time
from pathlib import Path

import pandas as pd
import streamlit as st
import torch
from PIL import Image

from src.config import (
    CLASS_NAMES,
    FIGURES_DIR,
    METRICS_DIR,
    MODELS_DIR,
    SAMPLE_IMAGES_DIR,
    display_label,
    format_class_name,
)
from src.data_prep import get_eval_transforms
from src.gradcam import GradCAM, overlay_heatmap
from src.models import build_model, get_target_layer
from src.recommendations import get_recommendation

st.set_page_config(
    page_title="LeafGuard AI — Plant Disease Detection",
    page_icon="🌿",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Clean modern CSS styling (responsive & mobile-friendly)
st.markdown(
    """
    <style>
    .hero-card {
        background: linear-gradient(135deg, #065f46 0%, #0f766e 55%, #0284c7 100%);
        color: white;
        padding: 1.5rem 1.75rem;
        border-radius: 16px;
        margin-bottom: 1.25rem;
        box-shadow: 0 8px 24px rgba(6, 95, 70, 0.16);
    }
    .hero-card h1 {
        margin: 0;
        font-size: 1.9rem;
        font-weight: 800;
        letter-spacing: -0.02em;
    }
    .hero-card p {
        margin: 0.4rem 0 0 0;
        font-size: 0.98rem;
        opacity: 0.93;
    }
    .metric-pill {
        background: #f0fdf4;
        border: 1px solid #bbf7d0;
        border-radius: 12px;
        padding: 0.85rem 1rem;
        margin-bottom: 0.6rem;
    }
    .alert-pill {
        background: #fef2f2;
        border: 1px solid #fecaca;
        border-radius: 12px;
        padding: 0.85rem 1rem;
        margin-bottom: 0.6rem;
    }
    .rec-box {
        background: #f8fafc;
        border-left: 5px solid #0f766e;
        border-radius: 10px;
        padding: 1rem 1.15rem;
        margin-top: 0.6rem;
    }
    .small-muted {
        color: #64748b;
        font-size: 0.85rem;
    }
    .severity-badge {
        display: inline-block;
        padding: 0.2rem 0.6rem;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 700;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner="Loading deep learning model...")
def load_inference_model(checkpoint_path: str) -> tuple[torch.nn.Module, dict]:
    device = torch.device("cpu")
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=True)
    arch = ckpt["arch"]
    model = build_model(arch, num_classes=ckpt["num_classes"], pretrained=False)
    model.load_state_dict(ckpt["state_dict"])
    model.to(device).eval()
    return model, ckpt


@st.cache_data
def load_json_if_exists(path_str: str) -> dict | None:
    p = Path(path_str)
    if p.exists():
        return json.loads(p.read_text(encoding="utf-8"))
    return None


@st.cache_data
def load_csv_if_exists(path_str: str) -> pd.DataFrame | None:
    p = Path(path_str)
    if p.exists():
        return pd.read_csv(p)
    return None


def severity_colors(severity: str) -> tuple[str, str]:
    s = severity.lower()
    if "none" in s:
        return "#dcfce7", "#166534"
    if "critical" in s:
        return "#fee2e2", "#991b1b"
    if "high" in s:
        return "#ffedd5", "#9a3412"
    return "#fef9c3", "#854d0e"


def get_available_models() -> dict[str, Path]:
    options: dict[str, Path] = {}
    meta = load_json_if_exists(str(MODELS_DIR / "model_metadata.json"))
    best_path = MODELS_DIR / "best_model.pt"
    if best_path.exists():
        label = f"Best Model — {meta['best_model_name']}" if meta else "Best Model (best_model.pt)"
        options[label] = best_path
    for fn, label in [
        ("efficientnet_b0.pt", "EfficientNet-B0 (Transfer)"),
        ("mobilenetv2.pt", "MobileNetV2 (Transfer)"),
        ("resnet50.pt", "ResNet50 (Transfer)"),
        ("baseline_cnn.pt", "Baseline CNN (Scratch)"),
    ]:
        p = MODELS_DIR / fn
        if p.exists():
            options[label] = p
    return options


def predict_with_gradcam(
    model: torch.nn.Module,
    arch: str,
    image_size: int,
    image: Image.Image,
    alpha: float,
) -> tuple[int, float, torch.Tensor, Image.Image, Image.Image, float]:
    tf = get_eval_transforms(image_size)
    x = tf(image.convert("RGB")).unsqueeze(0)

    t0 = time.perf_counter()
    cam_engine = GradCAM(model, get_target_layer(model, arch))
    try:
        cam, pred_idx, pred_prob, probs = cam_engine.generate(x)
    finally:
        cam_engine.remove_hooks()
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    heatmap_pil, overlay_pil = overlay_heatmap(image, cam, alpha=alpha)
    return pred_idx, pred_prob, probs, heatmap_pil, overlay_pil, elapsed_ms


def render_hero(meta: dict | None) -> None:
    acc_text = f"{meta['metrics']['accuracy']*100:.2f}%" if meta else "—"
    lat_text = f"{meta['metrics']['latency_ms_median']:.0f} ms" if meta else "—"
    best_name = meta["best_model_name"] if meta else "Plant Disease Classifier"
    st.markdown(
        f"""
        <div class="hero-card">
            <h1>🌿 LeafGuard AI — Automated Plant Disease Detection</h1>
            <p>Upload a leaf photo for real-time diagnosis across <b>38 plant disease &amp; healthy classes</b>,
            visual <b>Grad-CAM</b> attention heatmaps, and actionable treatment recommendations.</p>
            <p style="margin-top:0.55rem; font-size:0.86rem; opacity:0.9;">
                Active Champion: <b>{best_name}</b> &nbsp;|&nbsp; Held-out Accuracy: <b>{acc_text}</b>
                &nbsp;|&nbsp; Median CPU Latency: <b>{lat_text}</b>
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_diagnosis_tab(model: torch.nn.Module, ckpt: dict, alpha: float) -> None:
    arch = ckpt["arch"]
    img_size = int(ckpt["image_size"])
    class_names = ckpt.get("class_names", CLASS_NAMES)

    left_col, right_col = st.columns([1, 1.15], gap="large")
    with left_col:
        st.subheader("1. Provide a Leaf Image")
        mode = st.radio(
            "Input source",
            ["Upload Image", "Try Demo Leaf Sample"],
            horizontal=True,
            label_visibility="collapsed",
        )

        selected_image: Image.Image | None = None
        selected_caption = ""

        if mode == "Upload Image":
            uploaded = st.file_uploader(
                "Upload a clear JPG or PNG leaf image",
                type=["jpg", "jpeg", "png"],
                help="For best results, place a single leaf against a plain background with good lighting.",
            )
            if uploaded is not None:
                selected_image = Image.open(uploaded).convert("RGB")
                selected_caption = uploaded.name
        else:
            samples = sorted(SAMPLE_IMAGES_DIR.glob("*.jpg"))
            if samples:
                sample_map = {
                    p.stem.replace("_", " ").title(): p
                    for p in samples
                }
                choice = st.selectbox("Choose a held-out PlantVillage test leaf", list(sample_map.keys()))
                chosen_path = sample_map[choice]
                selected_image = Image.open(chosen_path).convert("RGB")
                selected_caption = f"Demo sample: {choice}"
            else:
                st.info("No demo sample images found yet. Run `python -m src.data_prep` first.")

        if selected_image is not None:
            st.image(selected_image, caption=selected_caption, use_container_width=True)
            st.markdown(
                f"<span class='small-muted'>Original resolution: {selected_image.width}×{selected_image.height} px "
                f"→ Preprocessed to {img_size}×{img_size} px</span>",
                unsafe_allow_html=True,
            )

    with right_col:
        st.subheader("2. Diagnosis & Grad-CAM Explanation")
        if selected_image is None:
            st.info("Upload a leaf image or select a demo sample on the left to run real-time detection.")
            st.markdown(
                """
                **Supported crops (14 species, 38 classes):**
                Apple, Blueberry, Cherry, Corn (Maize), Grape, Orange, Peach, Bell Pepper,
                Potato, Raspberry, Soybean, Squash, Strawberry, and Tomato.
                """
            )
            return

        with st.spinner("Analyzing leaf & computing Grad-CAM heatmap..."):
            pred_idx, pred_prob, probs, heatmap_pil, overlay_pil, latency_ms = predict_with_gradcam(
                model, arch, img_size, selected_image, alpha
            )

        raw_label = class_names[pred_idx]
        crop, condition = format_class_name(raw_label)
        is_healthy = condition.lower() == "healthy"
        rec = get_recommendation(raw_label)
        bg, fg = severity_colors(rec["severity"])

        card_cls = "metric-pill" if is_healthy else "alert-pill"
        status_icon = "✅" if is_healthy else "⚠️"
        st.markdown(
            f"""
            <div class="{card_cls}">
                <div style="font-size:0.82rem; font-weight:700; color:#475569; text-transform:uppercase;">
                    {status_icon} Detected Result
                </div>
                <div style="font-size:1.45rem; font-weight:800; color:#0f172a; margin-top:0.15rem;">
                    {crop} — {condition}
                </div>
                <div style="margin-top:0.35rem; font-size:0.9rem;">
                    <b>Confidence:</b> {pred_prob*100:.2f}% &nbsp;&nbsp;|&nbsp;&nbsp;
                    <b>Inference + Grad-CAM:</b> {latency_ms:.0f} ms &nbsp;&nbsp;|&nbsp;&nbsp;
                    <span class="severity-badge" style="background:{bg}; color:{fg};">
                        Severity: {rec['severity']}
                    </span>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        # Actionable Recommendation Box
        st.markdown(
            f"""
            <div class="rec-box">
                <div style="font-weight:700; color:#0f766e; margin-bottom:0.35rem;">
                    📋 Agronomic Recommendation
                </div>
                <div style="font-size:0.92rem; margin-bottom:0.3rem;">
                    <b>Pathogen / Cause:</b> {rec['pathogen']}
                </div>
                <div style="font-size:0.92rem; margin-bottom:0.3rem;">
                    <b>Suggested Action:</b> {rec['action']}
                </div>
                <div style="font-size:0.9rem; color:#334155;">
                    <b>Prevention:</b> {rec['prevention']}
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown("#### Visual Attention (Grad-CAM)")
        c1, c2 = st.columns(2)
        with c1:
            st.image(heatmap_pil, caption="Attention Heatmap", use_container_width=True)
        with c2:
            st.image(overlay_pil, caption="Leaf + Heatmap Overlay", use_container_width=True)

        st.markdown("#### Top-5 Class Probabilities")
        top_k = torch.topk(probs, k=5)
        top_rows = []
        for prob_val, idx_val in zip(top_k.values.tolist(), top_k.indices.tolist()):
            top_rows.append({
                "Class": display_label(class_names[idx_val]),
                "Confidence (%)": round(prob_val * 100.0, 2),
            })
        top_df = pd.DataFrame(top_rows)
        st.dataframe(top_df, use_container_width=True, hide_index=True)
        st.bar_chart(top_df.set_index("Class")["Confidence (%)"], height=200)


def render_performance_tab(meta: dict | None) -> None:
    st.subheader("Model Benchmarks & Evaluation Metrics")
    comp_df = load_csv_if_exists(str(METRICS_DIR / "model_comparison.csv"))
    if comp_df is not None:
        show_df = comp_df.sort_values("accuracy", ascending=False).copy()
        for col in ["accuracy", "precision_macro", "recall_macro", "f1_macro", "f1_weighted"]:
            show_df[col] = (show_df[col] * 100).round(2).astype(str) + "%"
        st.dataframe(
            show_df[
                [
                    "model",
                    "image_size",
                    "accuracy",
                    "precision_macro",
                    "recall_macro",
                    "f1_macro",
                    "f1_weighted",
                    "params_millions",
                    "model_size_mb",
                    "latency_ms_median",
                ]
            ].rename(
                columns={
                    "model": "Model",
                    "image_size": "Input",
                    "accuracy": "Accuracy",
                    "precision_macro": "Macro Precision",
                    "recall_macro": "Macro Recall",
                    "f1_macro": "Macro F1",
                    "f1_weighted": "Weighted F1",
                    "params_millions": "Params (M)",
                    "model_size_mb": "Size (MB)",
                    "latency_ms_median": "Latency (ms)",
                }
            ),
            use_container_width=True,
            hide_index=True,
        )

    for fig_name, caption in [
        ("model_comparison.png", "Held-out test performance and Accuracy vs. Latency / Model Size trade-off."),
        ("training_curves.png", "Validation accuracy and cross-entropy loss across training epochs."),
        ("confusion_matrix.png", "Row-normalized 38×38 confusion matrix for the champion model."),
        ("per_class_f1.png", "Per-class F1-score breakdown across all 38 PlantVillage categories."),
        ("gradcam_showcase.png", "Sample Grad-CAM lesion localization across diverse crop diseases."),
    ]:
        p = FIGURES_DIR / fig_name
        if p.exists():
            st.image(str(p), caption=caption, use_container_width=True)

    report_df = load_csv_if_exists(str(METRICS_DIR / "classification_report.csv"))
    if report_df is not None:
        with st.expander("View Full 38-Class Classification Report"):
            st.dataframe(report_df, use_container_width=True, hide_index=True)


def render_dataset_tab() -> None:
    st.subheader("PlantVillage Dataset Overview")
    stats = load_json_if_exists(str(METRICS_DIR / "dataset_stats.json"))
    if stats:
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Total Images", f"{stats['full_total_images']:,}")
        c2.metric("Classes", stats["num_classes"])
        c3.metric("Crop Species", stats["num_crops"])
        c4.metric("Diseased / Healthy", f"{stats['diseased_pct']}% / {stats['healthy_pct']}%")
        st.caption(
            f"Source: `{stats['source_dataset']}` (mirror of Kaggle PlantVillage). "
            f"Stratified training run used {stats['subset_train_images']:,} train / "
            f"{stats['subset_val_images']:,} val / {stats['subset_test_images']:,} held-out test images."
        )

    for fig_name, caption in [
        ("dataset_distribution.png", "Full class distribution (38 classes), crop counts (14 species), and health balance."),
        ("sample_leaves_grid.png", "Representative held-out leaf samples across major crops and diseases."),
        ("augmentation_preview.png", "Image augmentation pipeline (flips, rotation, affine zoom/shift, brightness/contrast)."),
    ]:
        p = FIGURES_DIR / fig_name
        if p.exists():
            st.image(str(p), caption=caption, use_container_width=True)


def render_about_tab() -> None:
    st.subheader("Methodology, Use Cases & Deployment")
    st.markdown(
        """
        ### Problem & Business Use Cases
        - **Farmers:** Upload a smartphone photo of a leaf to detect diseases instantly and act before yield loss spreads.
        - **Agri-Tech Startups:** Embed a lightweight PyTorch inference + Grad-CAM API into crop advisory platforms.
        - **Education:** Demonstrate transfer learning, explainable AI (Grad-CAM), and precision agriculture workflows.
        - **Rural Communities:** CPU-friendly model weights (~10–20 MB) run cleanly on low-cost cloud tiers without GPUs.

        ### Pipeline Architecture
        1. **Data Preparation:** PlantVillage dataset (54,305 labeled leaf images, 38 classes, 14 crops) resized to `224×224`, normalized with ImageNet statistics, and augmented with random flips, rotation, scale/translation, and color jitter.
        2. **Model Development:** Custom 4-block Baseline CNN compared against transfer learning backbones (**MobileNetV2** and **EfficientNet-B0**) with two-stage training (classifier head warm-up + final block fine-tuning).
        3. **Evaluation & Explainability:** Accuracy, Macro/Weighted Precision, Recall, F1-score, normalized 38×38 confusion matrix, single-image CPU latency, and **Grad-CAM** lesion attention maps.
        4. **Web App & Cloud Deployment:** Streamlit interface decoupled from training scripts, loading standalone `.pt` weights from `models/`.

        > **Disclaimer:** Predictions are AI-assisted decision support based on the PlantVillage dataset (controlled studio backgrounds).
        > Confirm severe or regulated diagnoses (e.g., Citrus Greening, Late Blight) with a certified agronomist before applying treatments.
        """
    )


def main() -> None:
    meta = load_json_if_exists(str(MODELS_DIR / "model_metadata.json"))
    available_models = get_available_models()

    with st.sidebar:
        st.image("https://img.icons8.com/color/96/leaf.png", width=56)
        st.title("LeafGuard AI")
        st.caption("Deep Learning + Grad-CAM Plant Disease Classifier")
        st.divider()

        if not available_models:
            st.error("No trained model checkpoints found in `models/`. Run training & evaluation first.")
            st.stop()

        selected_model_label = st.selectbox("Select Model", list(available_models.keys()))
        selected_ckpt_path = available_models[selected_model_label]
        alpha = st.slider("Grad-CAM Overlay Opacity", min_value=0.15, max_value=0.80, value=0.45, step=0.05)

        st.divider()
        st.markdown("**Quick Stats**")
        if meta:
            m = meta["metrics"]
            st.write(f"- **Accuracy:** {m['accuracy']*100:.2f}%")
            st.write(f"- **Macro F1:** {m['f1_macro']*100:.2f}%")
            st.write(f"- **Model Size:** {m['model_size_mb']:.2f} MB")
            st.write(f"- **Latency (CPU):** {m['latency_ms_median']:.1f} ms")
        st.divider()
        st.markdown(
            "<span class='small-muted'>Domain: Computer Vision | Deep Learning | AgriTech</span>",
            unsafe_allow_html=True,
        )

    model, ckpt = load_inference_model(str(selected_ckpt_path))
    render_hero(meta)

    tab1, tab2, tab3, tab4 = st.tabs([
        "🔍 Live Diagnosis",
        "📊 Model Performance",
        "🗂️ Dataset & Augmentation",
        "ℹ️ Methodology & Guide",
    ])
    with tab1:
        render_diagnosis_tab(model, ckpt, alpha)
    with tab2:
        render_performance_tab(meta)
    with tab3:
        render_dataset_tab()
    with tab4:
        render_about_tab()


if __name__ == "__main__":
    main()
