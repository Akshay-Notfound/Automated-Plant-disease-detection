"""Train Baseline CNN and Transfer Learning models on PlantVillage (CPU-optimized & resumable)."""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from src.config import (
    BASELINE_IMAGE_SIZE,
    CLASS_NAMES,
    FIGURES_DIR,
    IMAGE_SIZE,
    METRICS_DIR,
    MODELS_DIR,
    NUM_CLASSES,
    PROCESSED_DATA_DIR,
    ensure_dirs,
)
from src.data_prep import PlantVillageDiskDataset, get_eval_transforms, get_train_transforms
from src.models import build_model, count_parameters, get_backbone_and_head

SEED = 42


def set_seed(seed: int = SEED) -> None:
    torch.manual_seed(seed)
    np.random.seed(seed)


def load_manifests() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    train_df = pd.read_csv(PROCESSED_DATA_DIR / "train_manifest.csv")
    val_df = pd.read_csv(PROCESSED_DATA_DIR / "val_manifest.csv")
    test_df = pd.read_csv(PROCESSED_DATA_DIR / "test_manifest.csv")
    return train_df, val_df, test_df


def save_checkpoint(model: nn.Module, arch: str, img_size: int, val_acc: float, path: Path) -> None:
    payload = {
        "arch": arch,
        "num_classes": NUM_CLASSES,
        "class_names": CLASS_NAMES,
        "image_size": img_size,
        "val_accuracy": float(val_acc),
        "state_dict": model.state_dict(),
    }
    torch.save(payload, path)
    size_mb = path.stat().st_size / (1024 * 1024)
    print(f"  Saved checkpoint -> {path.name} ({size_mb:.2f} MB, val_acc={val_acc*100:.2f}%)", flush=True)


def extract_or_load_features(
    feature_extractor: nn.Module,
    loader: DataLoader,
    device: torch.device,
    cache_path: Path,
    desc: str,
) -> tuple[torch.Tensor, torch.Tensor]:
    if cache_path.exists():
        cached = torch.load(cache_path, map_location="cpu", weights_only=True)
        print(f"  [{desc}] Loaded cached features from {cache_path.name} ({len(cached['labels'])} imgs)", flush=True)
        return cached["features"], cached["labels"]

    feature_extractor.eval()
    feats_list, labels_list = [], []
    t0 = time.time()
    n_seen = 0
    with torch.no_grad():
        for step, (x, y) in enumerate(loader, start=1):
            x = x.to(device)
            f = feature_extractor(x).cpu()
            feats_list.append(f)
            labels_list.append(y)
            n_seen += len(y)
            if step % 30 == 0 or step == len(loader):
                dt = max(time.time() - t0, 0.01)
                print(
                    f"  [{desc}] {step}/{len(loader)} batches ({n_seen} imgs, {dt:.1f}s, {n_seen/dt:.1f} img/s)",
                    flush=True,
                )
    feats = torch.cat(feats_list, dim=0)
    labels = torch.cat(labels_list, dim=0)
    torch.save({"features": feats, "labels": labels}, cache_path)
    return feats, labels


def train_baseline_cnn(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    epochs: int = 8,
    per_class: int = 55,
    batch_size: int = 64,
    lr: float = 2.0e-3,
    device: torch.device = torch.device("cpu"),
) -> dict:
    """Train custom 4-block BaselineCNN from scratch (128x128)."""
    print(f"\n=== Training Baseline CNN (from scratch, 128x128, {per_class}/class) ===", flush=True)
    set_seed(SEED)
    model = build_model("baseline_cnn", pretrained=False, dropout=0.30).to(device)
    total_params, _ = count_parameters(model)

    if per_class > 0:
        sub_train_df = (
            train_df.groupby("label", group_keys=False)
            .apply(lambda g: g.sample(n=min(len(g), per_class), random_state=SEED))
            .reset_index(drop=True)
        )
    else:
        sub_train_df = train_df

    print(f"  Using {len(sub_train_df):,} train / {len(val_df):,} val images", flush=True)
    train_ds = PlantVillageDiskDataset(sub_train_df, transform=get_train_transforms(BASELINE_IMAGE_SIZE))
    val_ds = PlantVillageDiskDataset(val_df, transform=get_eval_transforms(BASELINE_IMAGE_SIZE))
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=0)

    criterion = nn.CrossEntropyLoss(label_smoothing=0.05)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    history = {"epoch": [], "train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}
    best_val_acc = -1.0
    best_state = None
    t_start = time.time()

    for epoch in range(1, epochs + 1):
        model.train()
        tr_loss_sum, tr_correct, tr_total = 0.0, 0, 0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            out = model(x)
            loss = criterion(out, y)
            loss.backward()
            optimizer.step()
            tr_loss_sum += loss.item() * len(y)
            tr_correct += (out.argmax(1) == y).sum().item()
            tr_total += len(y)
        scheduler.step()

        model.eval()
        va_loss_sum, va_correct, va_total = 0.0, 0, 0
        with torch.no_grad():
            for x, y in val_loader:
                x, y = x.to(device), y.to(device)
                out = model(x)
                loss = criterion(out, y)
                va_loss_sum += loss.item() * len(y)
                va_correct += (out.argmax(1) == y).sum().item()
                va_total += len(y)

        tr_loss = tr_loss_sum / tr_total
        tr_acc = tr_correct / tr_total
        va_loss = va_loss_sum / va_total
        va_acc = va_correct / va_total

        history["epoch"].append(epoch)
        history["train_loss"].append(round(tr_loss, 4))
        history["train_acc"].append(round(tr_acc, 4))
        history["val_loss"].append(round(va_loss, 4))
        history["val_acc"].append(round(va_acc, 4))
        print(
            f"  Epoch {epoch:02d}/{epochs} | train_loss={tr_loss:.4f} acc={tr_acc*100:.2f}% "
            f"| val_loss={va_loss:.4f} acc={va_acc*100:.2f}% ({time.time()-t_start:.1f}s)",
            flush=True,
        )
        if va_acc > best_val_acc:
            best_val_acc = va_acc
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    ckpt_path = MODELS_DIR / "baseline_cnn.pt"
    save_checkpoint(model, "baseline_cnn", BASELINE_IMAGE_SIZE, best_val_acc, ckpt_path)
    return {
        "arch": "baseline_cnn",
        "display_name": "Baseline CNN (Scratch)",
        "image_size": BASELINE_IMAGE_SIZE,
        "total_params": total_params,
        "train_time_sec": round(time.time() - t_start, 1),
        "best_val_acc": round(best_val_acc, 4),
        "checkpoint": str(ckpt_path),
        "history": history,
    }


def train_transfer_model(
    arch: str,
    display_name: str,
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    head_epochs: int = 35,
    aug_passes: int = 0,
    finetune_epochs: int = 2,
    finetune_per_class: int = 20,
    batch_size: int = 32,
    device: torch.device = torch.device("cpu"),
) -> dict:
    """Two-stage CPU-friendly transfer learning with cached feature extraction:
    Stage 1: Extract frozen ImageNet features and train head fast with AdamW + Cosine LR.
    Stage 2: Fine-tune the final convolutional blocks on augmented samples for domain adaptation & Grad-CAM.
    """
    print(f"\n=== Training {display_name} ({arch}, 224x224) ===", flush=True)
    set_seed(SEED)
    t_start = time.time()

    model = build_model(arch, pretrained=True, dropout=0.30).to(device)
    total_params, _ = count_parameters(model)
    feature_extractor, head = get_backbone_and_head(model, arch)

    eval_tf = get_eval_transforms(IMAGE_SIZE)
    train_tf = get_train_transforms(IMAGE_SIZE)

    val_loader = DataLoader(PlantVillageDiskDataset(val_df, transform=eval_tf), batch_size=batch_size, shuffle=False, num_workers=0)
    val_feats, val_labels = extract_or_load_features(
        feature_extractor, val_loader, device, PROCESSED_DATA_DIR / f"cache_{arch}_val.pt", f"{arch}:val"
    )

    tr_feats_all, tr_labels_all = [], []
    clean_loader = DataLoader(PlantVillageDiskDataset(train_df, transform=eval_tf), batch_size=batch_size, shuffle=False, num_workers=0)
    f_clean, y_clean = extract_or_load_features(
        feature_extractor, clean_loader, device, PROCESSED_DATA_DIR / f"cache_{arch}_train_clean.pt", f"{arch}:train_clean"
    )
    tr_feats_all.append(f_clean)
    tr_labels_all.append(y_clean)

    for aug_i in range(aug_passes):
        aug_loader = DataLoader(PlantVillageDiskDataset(train_df, transform=train_tf), batch_size=batch_size, shuffle=False, num_workers=0)
        f_aug, y_aug = extract_or_load_features(
            feature_extractor, aug_loader, device, PROCESSED_DATA_DIR / f"cache_{arch}_train_aug{aug_i+1}.pt", f"{arch}:train_aug{aug_i+1}"
        )
        tr_feats_all.append(f_aug)
        tr_labels_all.append(y_aug)

    train_feats = torch.cat(tr_feats_all, dim=0)
    train_labels = torch.cat(tr_labels_all, dim=0)

    head_train_loader = DataLoader(TensorDataset(train_feats, train_labels), batch_size=128, shuffle=True)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.05)
    optimizer = torch.optim.AdamW(head.parameters(), lr=3.0e-3, weight_decay=5e-3)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=head_epochs)

    history = {"epoch": [], "train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}
    best_val_acc = -1.0
    best_head_state = None

    for epoch in range(1, head_epochs + 1):
        head.train()
        tr_loss_sum, tr_correct, tr_total = 0.0, 0, 0
        for fx, fy in head_train_loader:
            fx, fy = fx.to(device), fy.to(device)
            optimizer.zero_grad()
            out = head(fx)
            loss = criterion(out, fy)
            loss.backward()
            optimizer.step()
            tr_loss_sum += loss.item() * len(fy)
            tr_correct += (out.argmax(1) == fy).sum().item()
            tr_total += len(fy)
        scheduler.step()

        head.eval()
        with torch.no_grad():
            v_out = head(val_feats.to(device))
            v_loss = criterion(v_out, val_labels.to(device)).item()
            v_acc = (v_out.argmax(1) == val_labels.to(device)).float().mean().item()

        tr_loss = tr_loss_sum / tr_total
        tr_acc = tr_correct / tr_total
        history["epoch"].append(epoch)
        history["train_loss"].append(round(tr_loss, 4))
        history["train_acc"].append(round(tr_acc, 4))
        history["val_loss"].append(round(v_loss, 4))
        history["val_acc"].append(round(v_acc, 4))

        if epoch in {1, 5, 10, 15, 25, head_epochs}:
            print(
                f"  [Head] Ep {epoch:02d}/{head_epochs} | train_loss={tr_loss:.4f} acc={tr_acc*100:.2f}% "
                f"| val_loss={v_loss:.4f} acc={v_acc*100:.2f}%",
                flush=True,
            )
        if v_acc > best_val_acc:
            best_val_acc = v_acc
            best_head_state = {k: v.cpu().clone() for k, v in head.state_dict().items()}

    head.load_state_dict(best_head_state)
    best_model_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    if finetune_epochs > 0 and finetune_per_class > 0:
        print(f"  [Fine-tune] Unfreezing final 2 blocks for {finetune_epochs} epochs ({finetune_per_class}/class)...", flush=True)
        for p in model.parameters():
            p.requires_grad = False
        if arch in {"mobilenetv2", "efficientnet_b0"}:
            for block in model.features[-2:]:
                for p in block.parameters():
                    p.requires_grad = True
            for p in model.classifier.parameters():
                p.requires_grad = True
        elif arch == "resnet50":
            for p in model.layer4.parameters():
                p.requires_grad = True
            for p in model.fc.parameters():
                p.requires_grad = True

        ft_df = (
            train_df.groupby("label", group_keys=False)
            .apply(lambda g: g.sample(n=min(len(g), finetune_per_class), random_state=SEED))
            .reset_index(drop=True)
        )
        ft_loader = DataLoader(PlantVillageDiskDataset(ft_df, transform=train_tf), batch_size=24, shuffle=True, num_workers=0)
        ft_params = [p for p in model.parameters() if p.requires_grad]
        ft_opt = torch.optim.AdamW(ft_params, lr=5e-5, weight_decay=1e-4)

        for ep in range(1, finetune_epochs + 1):
            model.train()
            # Keep ALL BatchNorm layers in eval mode to prevent running-stat drift on small batches
            for module in model.modules():
                if isinstance(module, (nn.BatchNorm1d, nn.BatchNorm2d)):
                    module.eval()
            tr_loss_sum, tr_correct, tr_total = 0.0, 0, 0
            for x, y in ft_loader:
                x, y = x.to(device), y.to(device)
                ft_opt.zero_grad()
                out = model(x)
                loss = criterion(out, y)
                loss.backward()
                ft_opt.step()
                tr_loss_sum += loss.item() * len(y)
                tr_correct += (out.argmax(1) == y).sum().item()
                tr_total += len(y)

            model.eval()
            va_loss_sum, va_correct, va_total = 0.0, 0, 0
            with torch.no_grad():
                for x, y in val_loader:
                    x, y = x.to(device), y.to(device)
                    out = model(x)
                    loss = criterion(out, y)
                    va_loss_sum += loss.item() * len(y)
                    va_correct += (out.argmax(1) == y).sum().item()
                    va_total += len(y)

            va_acc = va_correct / va_total
            va_loss = va_loss_sum / va_total
            tr_acc = tr_correct / tr_total
            tr_loss = tr_loss_sum / tr_total
            ep_idx = head_epochs + ep
            history["epoch"].append(ep_idx)
            history["train_loss"].append(round(tr_loss, 4))
            history["train_acc"].append(round(tr_acc, 4))
            history["val_loss"].append(round(va_loss, 4))
            history["val_acc"].append(round(va_acc, 4))
            print(
                f"  [Fine-tune] Ep {ep}/{finetune_epochs} | train_loss={tr_loss:.4f} acc={tr_acc*100:.2f}% "
                f"| val_loss={va_loss:.4f} acc={va_acc*100:.2f}% ({time.time()-t_start:.1f}s)",
                flush=True,
            )
            if va_acc >= best_val_acc:
                best_val_acc = va_acc
                best_model_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_model_state)
    ckpt_path = MODELS_DIR / f"{arch}.pt"
    save_checkpoint(model, arch, IMAGE_SIZE, best_val_acc, ckpt_path)
    return {
        "arch": arch,
        "display_name": display_name,
        "image_size": IMAGE_SIZE,
        "total_params": total_params,
        "train_time_sec": round(time.time() - t_start, 1),
        "best_val_acc": round(best_val_acc, 4),
        "checkpoint": str(ckpt_path),
        "history": history,
    }


def merge_and_save_history(new_result: dict) -> list[dict]:
    history_path = METRICS_DIR / "training_history.json"
    existing: dict[str, dict] = {}
    if history_path.exists():
        for item in json.loads(history_path.read_text(encoding="utf-8")):
            existing[item["arch"]] = item
    existing[new_result["arch"]] = new_result
    order = ["baseline_cnn", "mobilenetv2", "efficientnet_b0", "resnet50"]
    merged = [existing[k] for k in order if k in existing]
    for k, v in existing.items():
        if k not in order:
            merged.append(v)
    history_path.write_text(json.dumps(merged, indent=2), encoding="utf-8")
    plot_training_curves(merged)
    return merged


def plot_training_curves(histories: list[dict]) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), facecolor="white")
    palette = {
        "baseline_cnn": "#64748b",
        "mobilenetv2": "#0284c7",
        "efficientnet_b0": "#16a34a",
        "resnet50": "#7c3aed",
    }
    for info in histories:
        h = info["history"]
        c = palette.get(info["arch"], "#0f766e")
        axes[0].plot(
            h["epoch"],
            [v * 100 for v in h["val_acc"]],
            marker="o",
            markersize=3,
            linewidth=2,
            color=c,
            label=f"{info['display_name']} (best {info['best_val_acc']*100:.1f}%)",
        )
        axes[1].plot(h["epoch"], h["val_loss"], marker="o", markersize=3, linewidth=2, color=c, label=info["display_name"])

    axes[0].set_title("Validation Accuracy Curve", fontsize=12, fontweight="bold")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Validation Accuracy (%)")
    axes[0].axhline(90, color="#dc2626", linestyle="--", linewidth=1, alpha=0.7, label="90% Target")
    axes[0].grid(True, linestyle="--", alpha=0.35)
    axes[0].legend(fontsize=8.5, loc="lower right")
    axes[0].spines["top"].set_visible(False)
    axes[0].spines["right"].set_visible(False)

    axes[1].set_title("Validation Loss Curve", fontsize=12, fontweight="bold")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Cross-Entropy Loss")
    axes[1].grid(True, linestyle="--", alpha=0.35)
    axes[1].legend(fontsize=8.5, loc="upper right")
    axes[1].spines["top"].set_visible(False)
    axes[1].spines["right"].set_visible(False)

    fig.tight_layout()
    out_path = FIGURES_DIR / "training_curves.png"
    fig.savefig(out_path, dpi=170, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved figure -> {out_path}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train PlantVillage disease detection models.")
    parser.add_argument("--models", type=str, default="mobilenetv2,efficientnet_b0,baseline_cnn")
    parser.add_argument("--baseline-epochs", type=int, default=8)
    parser.add_argument("--baseline-per-class", type=int, default=55)
    parser.add_argument("--head-epochs", type=int, default=35)
    parser.add_argument("--aug-passes", type=int, default=0)
    parser.add_argument("--finetune-epochs", type=int, default=2)
    parser.add_argument("--finetune-per-class", type=int, default=20)
    args = parser.parse_args()

    ensure_dirs()
    n_threads = os.cpu_count() or 4
    torch.set_num_threads(n_threads)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device} | PyTorch threads: {torch.get_num_threads()}", flush=True)

    train_df, val_df, _ = load_manifests()
    print(f"Loaded manifests -> train: {len(train_df):,}, val: {len(val_df):,}", flush=True)

    model_list = [m.strip().lower() for m in args.models.split(",") if m.strip()]
    for m in model_list:
        if m == "baseline_cnn":
            res = train_baseline_cnn(
                train_df,
                val_df,
                epochs=args.baseline_epochs,
                per_class=args.baseline_per_class,
                device=device,
            )
        elif m == "mobilenetv2":
            res = train_transfer_model(
                "mobilenetv2",
                "MobileNetV2 (Transfer)",
                train_df,
                val_df,
                head_epochs=args.head_epochs,
                aug_passes=args.aug_passes,
                finetune_epochs=args.finetune_epochs,
                finetune_per_class=args.finetune_per_class,
                device=device,
            )
        elif m == "efficientnet_b0":
            res = train_transfer_model(
                "efficientnet_b0",
                "EfficientNet-B0 (Transfer)",
                train_df,
                val_df,
                head_epochs=args.head_epochs,
                aug_passes=args.aug_passes,
                finetune_epochs=args.finetune_epochs,
                finetune_per_class=args.finetune_per_class,
                device=device,
            )
        elif m == "resnet50":
            res = train_transfer_model(
                "resnet50",
                "ResNet50 (Transfer)",
                train_df,
                val_df,
                head_epochs=args.head_epochs,
                aug_passes=args.aug_passes,
                finetune_epochs=1,
                finetune_per_class=15,
                device=device,
            )
        else:
            raise ValueError(f"Unknown model key: {m}")
        merge_and_save_history(res)

    print("\nAll requested models finished training!", flush=True)


if __name__ == "__main__":
    main()
