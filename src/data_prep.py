"""Dataset download, EDA, preprocessing, augmentation preview, and split generation."""

from __future__ import annotations

import io
import json
import random
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

from src.config import (
    CLASS_NAMES,
    FIGURES_DIR,
    HF_DATASET_REPO,
    IMAGE_SIZE,
    IMAGENET_MEAN,
    IMAGENET_STD,
    METRICS_DIR,
    PROCESSED_DATA_DIR,
    RAW_DATA_DIR,
    SAMPLE_IMAGES_DIR,
    display_label,
    ensure_dirs,
    format_class_name,
)

SEED = 42


def get_train_transforms(image_size: int = IMAGE_SIZE) -> transforms.Compose:
    """Training preprocessing + augmentation pipeline."""
    return transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomVerticalFlip(p=0.25),
        transforms.RandomRotation(degrees=20),
        transforms.RandomAffine(degrees=0, translate=(0.06, 0.06), scale=(0.9, 1.1)),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.15, hue=0.02),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])


def get_eval_transforms(image_size: int = IMAGE_SIZE) -> transforms.Compose:
    """Validation/test/inference preprocessing pipeline."""
    return transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])


def get_augment_only_transforms(image_size: int = IMAGE_SIZE) -> transforms.Compose:
    """PIL-only augmentation pipeline for visual preview."""
    return transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.RandomHorizontalFlip(p=0.6),
        transforms.RandomVerticalFlip(p=0.3),
        transforms.RandomRotation(degrees=25),
        transforms.RandomAffine(degrees=0, scale=(0.85, 1.15)),
        transforms.ColorJitter(brightness=0.3, contrast=0.25, saturation=0.2, hue=0.03),
    ])


class PlantVillageParquetDataset(Dataset):
    """Memory-efficient PyTorch Dataset backed by pre-decoded JPEG bytes."""

    def __init__(
        self,
        image_bytes_list: list[bytes],
        labels: list[int],
        transform: transforms.Compose | None = None,
    ) -> None:
        self.image_bytes_list = image_bytes_list
        self.labels = labels
        self.transform = transform

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor | Image.Image, int]:
        img = Image.open(io.BytesIO(self.image_bytes_list[idx])).convert("RGB")
        if self.transform is not None:
            img = self.transform(img)
        return img, self.labels[idx]


class PlantVillageDiskDataset(Dataset):
    """PyTorch Dataset backed by extracted image files listed in a CSV manifest."""

    def __init__(
        self,
        manifest_df: pd.DataFrame,
        transform: transforms.Compose | None = None,
    ) -> None:
        self.paths = manifest_df["path"].tolist()
        self.labels = manifest_df["label"].astype(int).tolist()
        self.transform = transform

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor | Image.Image, int]:
        img = Image.open(self.paths[idx]).convert("RGB")
        if self.transform is not None:
            img = self.transform(img)
        return img, self.labels[idx]


def ensure_parquets_downloaded() -> tuple[list[Path], list[Path]]:
    """Verify or download PlantVillage parquet shards from Hugging Face."""
    from huggingface_hub import hf_hub_download

    raw_base = RAW_DATA_DIR.parent
    raw_base.mkdir(parents=True, exist_ok=True)
    train_files = [
        "data/train-00000-of-00002.parquet",
        "data/train-00001-of-00002.parquet",
    ]
    test_files = ["data/test-00000-of-00001.parquet"]

    train_paths = []
    for rel in train_files:
        p = raw_base / rel
        if not p.exists():
            p = Path(
                hf_hub_download(
                    HF_DATASET_REPO,
                    rel,
                    repo_type="dataset",
                    local_dir=str(raw_base),
                )
            )
        train_paths.append(p)

    test_paths = []
    for rel in test_files:
        p = raw_base / rel
        if not p.exists():
            p = Path(
                hf_hub_download(
                    HF_DATASET_REPO,
                    rel,
                    repo_type="dataset",
                    local_dir=str(raw_base),
                )
            )
        test_paths.append(p)

    return train_paths, test_paths


def run_eda_and_build_subsets(
    max_train_per_class: int = 180,
    val_per_class: int = 30,
    max_test_per_class: int = 80,
    seed: int = SEED,
) -> dict:
    """Compute full dataset EDA across all 54k+ images and extract stratified subsets.

    Writes:
      - data/processed/train_subset/ & train_manifest.csv
      - data/processed/val_subset/   & val_manifest.csv
      - data/processed/test_subset/  & test_manifest.csv
      - outputs/sample_images/       (real held-out demo leaves for Streamlit app)
      - outputs/metrics/dataset_stats.json
      - outputs/figures/dataset_distribution.png
      - outputs/figures/sample_leaves_grid.png
      - outputs/figures/augmentation_preview.png
    """
    ensure_dirs()
    rng = random.Random(seed)
    np.random.seed(seed)

    train_paths, test_paths = ensure_parquets_downloaded()

    # Pass 1: Collect full label counts and per-class indices across ALL parquet shards
    print("Scanning full PlantVillage parquet shards for EDA...")
    train_counts: Counter[int] = Counter()
    test_counts: Counter[int] = Counter()
    sample_dims: Counter[tuple[int, int]] = Counter()
    train_indices_by_cls: dict[int, list[tuple[int, int]]] = {i: [] for i in range(len(CLASS_NAMES))}
    test_indices_by_cls: dict[int, list[tuple[int, int]]] = {i: [] for i in range(len(CLASS_NAMES))}

    for shard_idx, p in enumerate(train_paths):
        pf = pq.ParquetFile(p)
        labels_tbl = pf.read(columns=["label"])
        labels = labels_tbl.column("label").to_pylist()
        for row_idx, lbl in enumerate(labels):
            train_counts[lbl] += 1
            train_indices_by_cls[lbl].append((shard_idx, row_idx))

    for shard_idx, p in enumerate(test_paths):
        pf = pq.ParquetFile(p)
        labels_tbl = pf.read(columns=["label"])
        labels = labels_tbl.column("label").to_pylist()
        for row_idx, lbl in enumerate(labels):
            test_counts[lbl] += 1
            test_indices_by_cls[lbl].append((shard_idx, row_idx))

    total_train = sum(train_counts.values())
    total_test = sum(test_counts.values())
    total_images = total_train + total_test
    print(f"Full dataset counts -> Train: {total_train:,} | Test: {total_test:,} | Total: {total_images:,}")

    # Select stratified train, val (from train), and test subsets
    selected_train: dict[int, dict[int, int]] = {0: {}, 1: {}}  # shard -> {row_idx: lbl}
    selected_val: dict[int, dict[int, int]] = {0: {}, 1: {}}
    selected_test: dict[int, dict[int, int]] = {0: {}}

    for cls_id in range(len(CLASS_NAMES)):
        idxs = train_indices_by_cls[cls_id][:]
        rng.shuffle(idxs)
        n_avail = len(idxs)
        n_val = min(val_per_class, max(10, int(0.15 * n_avail)))
        n_train = min(max_train_per_class, max(1, n_avail - n_val))

        for shard_idx, row_idx in idxs[:n_val]:
            selected_val[shard_idx][row_idx] = cls_id
        for shard_idx, row_idx in idxs[n_val : n_val + n_train]:
            selected_train[shard_idx][row_idx] = cls_id

        t_idxs = test_indices_by_cls[cls_id][:]
        rng.shuffle(t_idxs)
        n_test = min(max_test_per_class, len(t_idxs))
        for shard_idx, row_idx in t_idxs[:n_test]:
            selected_test[shard_idx][row_idx] = cls_id

    # Extract selected images to disk cleanly (fast I/O & low RAM for training)
    def extract_split(
        paths: list[Path],
        selected_map: dict[int, dict[int, int]],
        split_name: str,
        collect_dims: bool = False,
    ) -> pd.DataFrame:
        split_dir = PROCESSED_DATA_DIR / split_name
        split_dir.mkdir(parents=True, exist_ok=True)
        rows = []
        for shard_idx, p in enumerate(paths):
            wanted = selected_map.get(shard_idx, {})
            if not wanted:
                continue
            table = pq.read_table(p, columns=["image", "label"])
            images_col = table.column("image")
            for row_idx, cls_id in wanted.items():
                cls_name = CLASS_NAMES[cls_id]
                cls_dir = split_dir / cls_name
                cls_dir.mkdir(parents=True, exist_ok=True)
                img_struct = images_col[row_idx].as_py()
                img_bytes = img_struct["bytes"]
                out_path = cls_dir / f"{shard_idx}_{row_idx}.jpg"
                if not out_path.exists():
                    with Image.open(io.BytesIO(img_bytes)) as im:
                        im = im.convert("RGB")
                        if collect_dims:
                            sample_dims[im.size] += 1
                        im.save(out_path, format="JPEG", quality=92)
                elif collect_dims and len(sample_dims) < 5000:
                    with Image.open(out_path) as im:
                        sample_dims[im.size] += 1
                rows.append({
                    "path": str(out_path),
                    "label": cls_id,
                    "class_name": cls_name,
                    "split": split_name,
                })
        manifest_path = PROCESSED_DATA_DIR / f"{split_name}_manifest.csv"
        df = pd.DataFrame(rows).sort_values(["label", "path"]).reset_index(drop=True)
        df.to_csv(manifest_path, index=False)
        print(f"Extracted {split_name}: {len(df):,} images -> {manifest_path}")
        return df

    train_df = extract_split(train_paths, selected_train, "train", collect_dims=True)
    val_df = extract_split(train_paths, selected_val, "val")
    test_df = extract_split(test_paths, selected_test, "test")

    # Copy curated held-out test sample images for the Streamlit app demo
    demo_classes = [
        ("Tomato___Late_blight", "tomato_late_blight.jpg"),
        ("Tomato___Early_blight", "tomato_early_blight.jpg"),
        ("Tomato___healthy", "tomato_healthy.jpg"),
        ("Potato___Late_blight", "potato_late_blight.jpg"),
        ("Potato___Early_blight", "potato_early_blight.jpg"),
        ("Apple___Apple_scab", "apple_scab.jpg"),
        ("Apple___Cedar_apple_rust", "apple_cedar_rust.jpg"),
        ("Corn_(maize)___Northern_Leaf_Blight", "corn_northern_blight.jpg"),
        ("Corn_(maize)___Common_rust_", "corn_common_rust.jpg"),
        ("Grape___Black_rot", "grape_black_rot.jpg"),
        ("Pepper,_bell___Bacterial_spot", "pepper_bacterial_spot.jpg"),
        ("Strawberry___Leaf_scorch", "strawberry_leaf_scorch.jpg"),
    ]
    for cls_name, filename in demo_classes:
        subset = test_df[test_df["class_name"] == cls_name]
        if not subset.empty:
            src_img = Path(subset.iloc[0]["path"])
            dst_img = SAMPLE_IMAGES_DIR / filename
            with Image.open(src_img) as im:
                im.convert("RGB").save(dst_img, format="JPEG", quality=95)

    # Build summary statistics JSON
    class_rows = []
    crop_counts: Counter[str] = Counter()
    healthy_total = 0
    diseased_total = 0
    for cls_id, cls_name in enumerate(CLASS_NAMES):
        crop, condition = format_class_name(cls_name)
        n_tr = train_counts[cls_id]
        n_te = test_counts[cls_id]
        tot = n_tr + n_te
        crop_counts[crop] += tot
        if condition == "Healthy":
            healthy_total += tot
        else:
            diseased_total += tot
        class_rows.append({
            "label_id": cls_id,
            "class_name": cls_name,
            "display_name": display_label(cls_name),
            "crop": crop,
            "condition": condition,
            "full_train": n_tr,
            "full_test": n_te,
            "full_total": tot,
            "subset_train": int((train_df["label"] == cls_id).sum()),
            "subset_val": int((val_df["label"] == cls_id).sum()),
            "subset_test": int((test_df["label"] == cls_id).sum()),
        })

    stats = {
        "source_dataset": HF_DATASET_REPO,
        "num_classes": len(CLASS_NAMES),
        "num_crops": len(crop_counts),
        "full_total_images": total_images,
        "full_train_images": total_train,
        "full_test_images": total_test,
        "healthy_images": healthy_total,
        "diseased_images": diseased_total,
        "healthy_pct": round(100.0 * healthy_total / total_images, 2),
        "diseased_pct": round(100.0 * diseased_total / total_images, 2),
        "subset_train_images": int(len(train_df)),
        "subset_val_images": int(len(val_df)),
        "subset_test_images": int(len(test_df)),
        "image_size_target": IMAGE_SIZE,
        "dominant_raw_dimensions": [
            {"width": w, "height": h, "count": c}
            for (w, h), c in sample_dims.most_common(5)
        ],
        "crop_distribution": dict(crop_counts.most_common()),
        "classes": class_rows,
    }
    stats_path = METRICS_DIR / "dataset_stats.json"
    stats_path.write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(f"Saved dataset stats -> {stats_path}")

    # Generate EDA visualizations
    _plot_dataset_distribution(class_rows, crop_counts, healthy_total, diseased_total)
    _plot_sample_leaves_grid(test_df)
    _plot_augmentation_preview(train_df)

    return stats


def _plot_dataset_distribution(
    class_rows: list[dict],
    crop_counts: Counter[str],
    healthy_total: int,
    diseased_total: int,
) -> None:
    """Create a 2-panel figure: class counts (38 classes) + crop/health breakdown."""
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": "#cbd5e1"})
    fig = plt.figure(figsize=(16, 10), facecolor="white")
    gs = fig.add_gridspec(2, 2, width_ratios=[1.8, 1.0], height_ratios=[1, 1], hspace=0.35, wspace=0.25)

    # Panel A: All 38 classes
    ax1 = fig.add_subplot(gs[:, 0])
    sorted_rows = sorted(class_rows, key=lambda r: r["full_total"])
    names = [r["display_name"] for r in sorted_rows]
    totals = [r["full_total"] for r in sorted_rows]
    colors = ["#16a34a" if r["condition"] == "Healthy" else "#0f766e" for r in sorted_rows]
    ax1.barh(names, totals, color=colors, height=0.72)
    ax1.set_title("PlantVillage Class Distribution (54,305 Images, 38 Classes)", fontsize=12, fontweight="bold", pad=10)
    ax1.set_xlabel("Number of Images")
    ax1.tick_params(axis="y", labelsize=7.5)
    ax1.grid(axis="x", linestyle="--", alpha=0.4)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    from matplotlib.patches import Patch
    ax1.legend(
        handles=[Patch(color="#0f766e", label="Diseased"), Patch(color="#16a34a", label="Healthy")],
        loc="lower right",
        frameon=True,
    )

    # Panel B: Crop breakdown
    ax2 = fig.add_subplot(gs[0, 1])
    crops, counts = zip(*crop_counts.most_common())
    ax2.barh(list(reversed(crops)), list(reversed(counts)), color="#0284c7", height=0.68)
    ax2.set_title("Images by Crop Species (14 Crops)", fontsize=11, fontweight="bold", pad=8)
    ax2.set_xlabel("Images")
    ax2.tick_params(axis="y", labelsize=8.5)
    ax2.grid(axis="x", linestyle="--", alpha=0.4)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    # Panel C: Healthy vs Diseased donut
    ax3 = fig.add_subplot(gs[1, 1])
    vals = [diseased_total, healthy_total]
    lbls = [f"Diseased\n{diseased_total:,} ({100*diseased_total/(healthy_total+diseased_total):.1f}%)",
            f"Healthy\n{healthy_total:,} ({100*healthy_total/(healthy_total+diseased_total):.1f}%)"]
    ax3.pie(
        vals,
        labels=lbls,
        colors=["#ea580c", "#16a34a"],
        startangle=140,
        wedgeprops={"width": 0.45, "edgecolor": "white", "linewidth": 2},
        textprops={"fontsize": 10, "fontweight": "bold"},
    )
    ax3.set_title("Healthy vs. Diseased Leaf Balance", fontsize=11, fontweight="bold", pad=8)

    out_path = FIGURES_DIR / "dataset_distribution.png"
    fig.savefig(out_path, dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved figure -> {out_path}")


def _plot_sample_leaves_grid(test_df: pd.DataFrame) -> None:
    """Create a 4x4 grid of diverse PlantVillage leaf samples."""
    chosen = [
        "Apple___Apple_scab",
        "Apple___Cedar_apple_rust",
        "Cherry_(including_sour)___Powdery_mildew",
        "Corn_(maize)___Common_rust_",
        "Corn_(maize)___Northern_Leaf_Blight",
        "Grape___Black_rot",
        "Grape___Esca_(Black_Measles)",
        "Orange___Haunglongbing_(Citrus_greening)",
        "Pepper,_bell___Bacterial_spot",
        "Potato___Early_blight",
        "Potato___Late_blight",
        "Strawberry___Leaf_scorch",
        "Tomato___Early_blight",
        "Tomato___Late_blight",
        "Tomato___Tomato_Yellow_Leaf_Curl_Virus",
        "Tomato___healthy",
    ]
    fig, axes = plt.subplots(4, 4, figsize=(12, 12), facecolor="white")
    for ax, cls_name in zip(axes.flat, chosen):
        sub = test_df[test_df["class_name"] == cls_name]
        if sub.empty:
            ax.axis("off")
            continue
        im = Image.open(sub.iloc[0]["path"]).convert("RGB")
        ax.imshow(im)
        crop, cond = format_class_name(cls_name)
        color = "#15803d" if cond == "Healthy" else "#1e293b"
        ax.set_title(f"{crop}\n{cond}", fontsize=8.5, fontweight="bold", color=color)
        ax.axis("off")
    fig.suptitle("Representative PlantVillage Leaf Samples (Held-Out Test Split)", fontsize=14, fontweight="bold", y=0.99)
    fig.tight_layout(rect=[0, 0, 1, 0.965])
    out_path = FIGURES_DIR / "sample_leaves_grid.png"
    fig.savefig(out_path, dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved figure -> {out_path}")


def _plot_augmentation_preview(train_df: pd.DataFrame) -> None:
    """Visualize original leaf image alongside 5 augmented variants."""
    target = train_df[train_df["class_name"] == "Tomato___Early_blight"]
    sample_row = target.iloc[0] if not target.empty else train_df.iloc[0]
    orig = Image.open(sample_row["path"]).convert("RGB").resize((IMAGE_SIZE, IMAGE_SIZE))
    aug = get_augment_only_transforms(IMAGE_SIZE)

    torch.manual_seed(42)
    fig, axes = plt.subplots(1, 6, figsize=(16, 3.3), facecolor="white")
    axes[0].imshow(orig)
    axes[0].set_title("Original (224×224)", fontsize=9.5, fontweight="bold")
    axes[0].axis("off")
    for i in range(1, 6):
        axes[i].imshow(aug(orig))
        axes[i].set_title(f"Augmented #{i}", fontsize=9.5)
        axes[i].axis("off")
    fig.suptitle(
        f"Data Augmentation Pipeline — {display_label(sample_row['class_name'])}",
        fontsize=12,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    out_path = FIGURES_DIR / "augmentation_preview.png"
    fig.savefig(out_path, dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved figure -> {out_path}")


if __name__ == "__main__":
    run_eda_and_build_subsets()
