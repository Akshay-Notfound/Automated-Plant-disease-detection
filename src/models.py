"""Model architectures: Baseline CNN and Transfer Learning backbones."""

from __future__ import annotations

import torch
import torch.nn as nn
import torchvision.models as models

from src.config import NUM_CLASSES


class BaselineCNN(nn.Module):
    """Lightweight 4-block custom CNN trained from scratch as a baseline."""

    def __init__(self, num_classes: int = NUM_CLASSES, dropout: float = 0.35) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(256, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout * 0.7),
            nn.Linear(256, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(x))


def build_classifier_head(in_features: int, num_classes: int = NUM_CLASSES, dropout: float = 0.3) -> nn.Module:
    """Shared lightweight classification head for transfer learning models."""
    return nn.Sequential(
        nn.Dropout(dropout),
        nn.Linear(in_features, num_classes),
    )


def build_model(
    arch: str,
    num_classes: int = NUM_CLASSES,
    pretrained: bool = True,
    dropout: float = 0.3,
) -> nn.Module:
    """Instantiate a model by architecture name."""
    arch_key = arch.lower()
    if arch_key == "baseline_cnn":
        return BaselineCNN(num_classes=num_classes, dropout=dropout)

    if arch_key == "mobilenetv2":
        weights = models.MobileNet_V2_Weights.DEFAULT if pretrained else None
        model = models.mobilenet_v2(weights=weights)
        in_features = model.classifier[1].in_features
        model.classifier = build_classifier_head(in_features, num_classes, dropout)
        return model

    if arch_key == "efficientnet_b0":
        weights = models.EfficientNet_B0_Weights.DEFAULT if pretrained else None
        model = models.efficientnet_b0(weights=weights)
        in_features = model.classifier[1].in_features
        model.classifier = build_classifier_head(in_features, num_classes, dropout)
        return model

    if arch_key == "resnet50":
        weights = models.ResNet50_Weights.DEFAULT if pretrained else None
        model = models.resnet50(weights=weights)
        in_features = model.fc.in_features
        model.fc = build_classifier_head(in_features, num_classes, dropout)
        return model

    raise ValueError(f"Unsupported architecture: {arch}")


def get_target_layer(model: nn.Module, arch: str) -> nn.Module:
    """Return the final convolutional layer for Grad-CAM visualization."""
    arch_key = arch.lower()
    if arch_key == "baseline_cnn":
        # Last Conv2d inside self.features
        for module in reversed(list(model.features.modules())):
            if isinstance(module, nn.Conv2d):
                return module
    elif arch_key == "mobilenetv2":
        return model.features[-1]
    elif arch_key == "efficientnet_b0":
        return model.features[-1]
    elif arch_key == "resnet50":
        return model.layer4[-1]
    raise ValueError(f"No Grad-CAM target layer configured for: {arch}")


def get_backbone_and_head(model: nn.Module, arch: str) -> tuple[nn.Module, nn.Module]:
    """Split a transfer learning model into feature extractor + pooling and classifier head."""
    arch_key = arch.lower()
    if arch_key in {"mobilenetv2", "efficientnet_b0"}:
        feature_extractor = nn.Sequential(
            model.features,
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
        )
        return feature_extractor, model.classifier
    if arch_key == "resnet50":
        feature_extractor = nn.Sequential(
            model.conv1,
            model.bn1,
            model.relu,
            model.maxpool,
            model.layer1,
            model.layer2,
            model.layer3,
            model.layer4,
            model.avgpool,
            nn.Flatten(),
        )
        return feature_extractor, model.fc
    raise ValueError(f"Unsupported backbone split for: {arch}")


def count_parameters(model: nn.Module) -> tuple[int, int]:
    """Return (total_params, trainable_params)."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable
