"""Evaluate trained models on the held-out PlantVillage test set & generate visual deliverables."""

from __future__ import annotations

import json
import os
import shutil
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)
from torch.utils.data import DataLoader

from src.config import (
    CLASS_NAMES,
    FIGURES_DIR,
    METRICS_DIR,
    MODELS_DIR,
    PROCESSED_DATA_DIR,
    display_label,
    ensure_dirs,
    format_class_name,
)
from src.data_prep import PlantVillageDiskDataset, get_eval_transforms
from src.gradcam import GradCAM, overlay_heatmap
from src.models import build_model, count_parameters, get_target_layer

DISPLAY_NAMES = {
    "baseline_cnn": "Baseline CNN (Scratch)",
    "mobilenetv2": "MobileNetV2 (Transfer)",
    "efficientnet_b0": "EfficientNet-B0 (Transfer)",
    "resnet50": "ResNet50 (Transfer)",
}


def load_checkpoint(ckpt_path: Path, device: torch.device = torch.device("cpu")) -> tuple[torch.nn.Module, dict]:
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)
    arch = ckpt["arch"]
    model = build_model(arch, num_classes=ckpt["num_classes"], pretrained=False)
    model.load_state_dict(ckpt["state_dict"])
    model.to(device).eval()
    return model, ckpt


def evaluate_single_model(
    ckpt_path: Path,
    test_df: pd.DataFrame,
    device: torch.device = torch.device("cpu"),
) -> tuple[dict, np.ndarray, np.ndarray]:
    model, ckpt = load_checkpoint(ckpt_path, device)
    arch = ckpt["arch"]
    img_size = ckpt["image_size"]
    tf = get_eval_transforms(img_size)
    ds = PlantVillageDiskDataset(test_df, transform=tf)
    loader = DataLoader(ds, batch_size=64, shuffle=False, num_workers=0)

    preds, trues = [], []
    with torch.no_grad():
        for x, y in loader:
            out = model(x.to(device))
            preds.extend(out.argmax(dim=1).cpu().numpy().tolist())
            trues.extend(y.numpy().tolist())

    y_true = np.array(trues)
    y_pred = np.array(preds)

    acc = accuracy_score(y_true, y_pred)
    p_macro, r_macro, f1_macro, _ = precision_recall_fscore_support(y_true, y_pred, average="macro", zero_division=0)
    p_weighted, r_weighted, f1_weighted, _ = precision_recall_fscore_support(y_true, y_pred, average="weighted", zero_division=0)

    # Single-image CPU latency benchmark (median over 25 runs after 5 warmups)
    dummy_paths = test_df["path"].iloc[:30].tolist()
    latencies = []
    with torch.no_grad():
        for idx, p in enumerate(dummy_paths):
            img = Image.open(p).convert("RGB")
            x = tf(img).unsqueeze(0).to(device)
            t0 = time.perf_counter()
            _ = model(x)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            if idx >= 5:
                latencies.append(elapsed_ms)

    total_params, _ = count_parameters(model)
    row = {
        "arch": arch,
        "model": DISPLAY_NAMES.get(arch, arch),
        "image_size": img_size,
        "accuracy": round(float(acc), 4),
        "precision_macro": round(float(p_macro), 4),
        "recall_macro": round(float(r_macro), 4),
        "f1_macro": round(float(f1_macro), 4),
        "precision_weighted": round(float(p_weighted), 4),
        "recall_weighted": round(float(r_weighted), 4),
        "f1_weighted": round(float(f1_weighted), 4),
        "params_millions": round(total_params / 1e6, 2),
        "model_size_mb": round(ckpt_path.stat().st_size / (1024 * 1024), 2),
        "latency_ms_median": round(float(np.median(latencies)), 1),
        "checkpoint_file": ckpt_path.name,
    }
    print(
        f"  {row['model']:<28} | Acc: {acc*100:.2f}% | Macro F1: {f1_macro*100:.2f}% "
        f"| Latency: {row['latency_ms_median']:.1f} ms | Size: {row['model_size_mb']:.2f} MB"
    )
    return row, y_true, y_pred


def plot_model_comparison(comp_df: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), facecolor="white")

    # Left: Accuracy & Macro F1
    x = np.arange(len(comp_df))
    w = 0.25
    axes[0].bar(x - w, comp_df["accuracy"] * 100, w, label="Accuracy", color="#0f766e")
    axes[0].bar(x, comp_df["f1_macro"] * 100, w, label="Macro F1", color="#0284c7")
    axes[0].bar(x + w, comp_df["f1_weighted"] * 100, w, label="Weighted F1", color="#16a34a")
    axes[0].axhline(90, color="#dc2626", linestyle="--", linewidth=1, label="90% Target")
    for i, acc in enumerate(comp_df["accuracy"] * 100):
        axes[0].text(i - w, acc + 1.0, f"{acc:.1f}%", ha="center", va="bottom", fontsize=8, fontweight="bold")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(comp_df["model"], rotation=12, ha="right", fontsize=8.5)
    axes[0].set_ylim(0, 108)
    axes[0].set_ylabel("Score (%)")
    axes[0].set_title("Model Performance on Held-Out Test Set", fontsize=11.5, fontweight="bold")
    axes[0].legend(fontsize=8, loc="lower right")
    axes[0].grid(axis="y", linestyle="--", alpha=0.35)
    axes[0].spines["top"].set_visible(False)
    axes[0].spines["right"].set_visible(False)

    # Right: Accuracy vs Latency bubble chart (size = model MB)
    colors = ["#64748b", "#0284c7", "#16a34a", "#7c3aed"]
    offsets = {
        "baseline_cnn": (10, 14),
        "mobilenetv2": (-28, -28),
        "efficientnet_b0": (-16, 15),
        "resnet50": (0, 14),
    }
    for i, row in comp_df.iterrows():
        c = colors[i % len(colors)]
        dx, dy = offsets.get(row["arch"], (0, 14))
        axes[1].scatter(
            row["latency_ms_median"],
            row["accuracy"] * 100,
            s=max(120, row["model_size_mb"] * 22),
            color=c,
            alpha=0.85,
            edgecolors="white",
            linewidth=1.5,
        )
        axes[1].annotate(
            f"{row['model']}\n({row['model_size_mb']:.1f} MB)",
            (row["latency_ms_median"], row["accuracy"] * 100),
            textcoords="offset points",
            xytext=(dx, dy),
            ha="center",
            fontsize=8,
            fontweight="bold",
        )
    axes[1].set_xlabel("Median CPU Inference Latency (ms / image)")
    axes[1].set_ylabel("Test Accuracy (%)")
    axes[1].set_xlim(10, 92)
    axes[1].set_ylim(min(comp_df["accuracy"] * 100) - 8, 105)
    axes[1].set_title("Accuracy vs. Latency & Checkpoint Size", fontsize=11.5, fontweight="bold")
    axes[1].grid(True, linestyle="--", alpha=0.35)
    axes[1].spines["top"].set_visible(False)
    axes[1].spines["right"].set_visible(False)

    fig.tight_layout()
    out_path = FIGURES_DIR / "model_comparison.png"
    fig.savefig(out_path, dpi=170, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved figure -> {out_path}")


def plot_confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray, model_name: str) -> None:
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(CLASS_NAMES))), normalize="true")
    short_labels = [f"{format_class_name(c)[0][:9]}: {format_class_name(c)[1][:15]}" for c in CLASS_NAMES]

    fig, ax = plt.subplots(figsize=(15, 13.5), facecolor="white")
    im = ax.imshow(cm, interpolation="nearest", cmap="YlGnBu", vmin=0.0, vmax=1.0)
    cbar = fig.colorbar(im, ax=ax, fraction=0.035, pad=0.02)
    cbar.set_label("Recall (Row-Normalized)", fontsize=10)

    ax.set_xticks(np.arange(len(CLASS_NAMES)))
    ax.set_yticks(np.arange(len(CLASS_NAMES)))
    ax.set_xticklabels(short_labels, rotation=90, fontsize=7)
    ax.set_yticklabels(short_labels, fontsize=7)
    ax.set_xlabel("Predicted Class", fontsize=11, fontweight="bold")
    ax.set_ylabel("True Class", fontsize=11, fontweight="bold")
    ax.set_title(f"Normalized Confusion Matrix (38 Classes) — {model_name}", fontsize=13.5, fontweight="bold", pad=12)

    fig.tight_layout()
    out_path = FIGURES_DIR / "confusion_matrix.png"
    fig.savefig(out_path, dpi=170, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved figure -> {out_path}")


def plot_per_class_f1(report_df: pd.DataFrame, model_name: str) -> None:
    df_sorted = report_df.sort_values("f1-score")
    fig, ax = plt.subplots(figsize=(11, 10.5), facecolor="white")
    colors = ["#dc2626" if v < 0.85 else "#d97706" if v < 0.92 else "#16a34a" for v in df_sorted["f1-score"]]
    ax.barh(df_sorted["display_name"], df_sorted["f1-score"] * 100, color=colors, height=0.72)
    ax.axvline(90, color="#1e293b", linestyle="--", linewidth=1.1, label="90% Benchmark")
    ax.set_xlim(0, 105)
    ax.set_xlabel("F1-Score (%)")
    ax.set_title(f"Per-Class F1-Score — {model_name}", fontsize=12.5, fontweight="bold", pad=10)
    ax.tick_params(axis="y", labelsize=7.5)
    ax.grid(axis="x", linestyle="--", alpha=0.35)
    ax.legend(loc="lower left", fontsize=9)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    out_path = FIGURES_DIR / "per_class_f1.png"
    fig.savefig(out_path, dpi=170, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved figure -> {out_path}")


def plot_gradcam_showcase(ckpt_path: Path, test_df: pd.DataFrame, model_name: str) -> None:
    model, ckpt = load_checkpoint(ckpt_path)
    arch = ckpt["arch"]
    tf = get_eval_transforms(ckpt["image_size"])
    cam_engine = GradCAM(model, get_target_layer(model, arch))

    showcase_classes = [
        "Tomato___Late_blight",
        "Tomato___Early_blight",
        "Potato___Late_blight",
        "Apple___Cedar_apple_rust",
        "Corn_(maize)___Northern_Leaf_Blight",
        "Grape___Black_rot",
    ]
    rows = []
    for cls_name in showcase_classes:
        sub = test_df[test_df["class_name"] == cls_name]
        if not sub.empty:
            rows.append(sub.iloc[0])

    fig, axes = plt.subplots(len(rows), 3, figsize=(10.5, 3.1 * len(rows)), facecolor="white")
    for r_idx, row in enumerate(rows):
        img = Image.open(row["path"]).convert("RGB")
        x = tf(img).unsqueeze(0)
        cam, pred_idx, pred_prob, _ = cam_engine.generate(x)
        heatmap_pil, overlay_pil = overlay_heatmap(img, cam, alpha=0.45)

        true_disp = display_label(row["class_name"])
        pred_disp = display_label(CLASS_NAMES[pred_idx])
        is_ok = CLASS_NAMES[pred_idx] == row["class_name"]
        badge = "CORRECT" if is_ok else "MISMATCH"
        color = "#15803d" if is_ok else "#dc2626"

        axes[r_idx, 0].imshow(img)
        axes[r_idx, 0].set_title(f"Original\nTrue: {true_disp}", fontsize=8.5, fontweight="bold")
        axes[r_idx, 0].axis("off")

        axes[r_idx, 1].imshow(heatmap_pil)
        axes[r_idx, 1].set_title("Grad-CAM Attention Heatmap", fontsize=8.5)
        axes[r_idx, 1].axis("off")

        axes[r_idx, 2].imshow(overlay_pil)
        axes[r_idx, 2].set_title(
            f"Overlay [{badge}]\nPred: {pred_disp} ({pred_prob*100:.1f}%)",
            fontsize=8.5,
            fontweight="bold",
            color=color,
        )
        axes[r_idx, 2].axis("off")

    cam_engine.remove_hooks()
    fig.suptitle(f"Grad-CAM Explainability Showcase — {model_name}", fontsize=13.5, fontweight="bold", y=0.995)
    fig.tight_layout(rect=[0, 0, 1, 0.985])
    out_path = FIGURES_DIR / "gradcam_showcase.png"
    fig.savefig(out_path, dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved figure -> {out_path}")


def main() -> None:
    ensure_dirs()
    torch.set_num_threads(os.cpu_count() or 4)
    test_df = pd.read_csv(PROCESSED_DATA_DIR / "test_manifest.csv")
    print(
        f"Evaluating models on held-out test set ({len(test_df):,} images across {test_df['label'].nunique()} classes) "
        f"[threads={torch.get_num_threads()}]...",
        flush=True,
    )

    candidates = ["baseline_cnn.pt", "mobilenetv2.pt", "efficientnet_b0.pt", "resnet50.pt"]
    comp_rows = []
    eval_cache: dict[str, tuple[np.ndarray, np.ndarray, Path]] = {}

    for fn in candidates:
        p = MODELS_DIR / fn
        if p.exists():
            cache_file = PROCESSED_DATA_DIR / f"eval_preds_{p.stem}.json"
            if cache_file.exists():
                cached = json.loads(cache_file.read_text(encoding="utf-8"))
                row = cached["row"]
                y_true = np.array(cached["y_true"])
                y_pred = np.array(cached["y_pred"])
                print(
                    f"  [CACHED] {row['model']:<28} | Acc: {row['accuracy']*100:.2f}% | Macro F1: {row['f1_macro']*100:.2f}% "
                    f"| Latency: {row['latency_ms_median']:.1f} ms | Size: {row['model_size_mb']:.2f} MB",
                    flush=True,
                )
            else:
                row, y_true, y_pred = evaluate_single_model(p, test_df)
                cache_file.write_text(
                    json.dumps({"row": row, "y_true": y_true.tolist(), "y_pred": y_pred.tolist()}),
                    encoding="utf-8",
                )
            comp_rows.append(row)
            eval_cache[row["arch"]] = (y_true, y_pred, p)

    comp_df = pd.DataFrame(comp_rows).sort_values("accuracy", ascending=True).reset_index(drop=True)
    comp_csv = METRICS_DIR / "model_comparison.csv"
    comp_df.to_csv(comp_csv, index=False)
    print(f"Saved -> {comp_csv}")

    # Select best model by accuracy (tie-break by macro F1, then lower latency)
    best_row = (
        comp_df.sort_values(["accuracy", "f1_macro", "latency_ms_median"], ascending=[False, False, True])
        .iloc[0]
        .to_dict()
    )
    best_arch = best_row["arch"]
    best_name = best_row["model"]
    y_true_best, y_pred_best, best_src_ckpt = eval_cache[best_arch]

    # Save standalone best_model.pt for deployment
    best_dst_ckpt = MODELS_DIR / "best_model.pt"
    shutil.copy2(best_src_ckpt, best_dst_ckpt)

    # Full classification report for best model
    report_dict = classification_report(
        y_true_best,
        y_pred_best,
        labels=list(range(len(CLASS_NAMES))),
        target_names=CLASS_NAMES,
        output_dict=True,
        zero_division=0,
    )
    report_rows = []
    for cls_id, cls_name in enumerate(CLASS_NAMES):
        m = report_dict[cls_name]
        report_rows.append({
            "label_id": cls_id,
            "class_name": cls_name,
            "display_name": display_label(cls_name),
            "precision": round(float(m["precision"]), 4),
            "recall": round(float(m["recall"]), 4),
            "f1-score": round(float(m["f1-score"]), 4),
            "support": int(m["support"]),
        })
    report_df = pd.DataFrame(report_rows)
    report_df.to_csv(METRICS_DIR / "classification_report.csv", index=False)
    (METRICS_DIR / "classification_report.json").write_text(json.dumps(report_dict, indent=2), encoding="utf-8")

    # Save deployment metadata alongside best_model.pt
    metadata = {
        "best_model_arch": best_arch,
        "best_model_name": best_name,
        "checkpoint_file": "best_model.pt",
        "image_size": int(best_row["image_size"]),
        "num_classes": len(CLASS_NAMES),
        "class_names": CLASS_NAMES,
        "metrics": best_row,
        "all_models": comp_df.sort_values("accuracy", ascending=False).to_dict(orient="records"),
    }
    (MODELS_DIR / "model_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    (METRICS_DIR / "evaluation_summary.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    # Generate evaluation & explainability visualizations
    plot_model_comparison(comp_df)
    plot_confusion_matrix(y_true_best, y_pred_best, best_name)
    plot_per_class_f1(report_df, best_name)
    plot_gradcam_showcase(best_dst_ckpt, test_df, best_name)

    print(
        f"\nBEST MODEL SELECTED: {best_name} | Accuracy: {best_row['accuracy']*100:.2f}% "
        f"| Macro F1: {best_row['f1_macro']*100:.2f}% | Latency: {best_row['latency_ms_median']:.1f} ms"
    )


if __name__ == "__main__":
    main()
