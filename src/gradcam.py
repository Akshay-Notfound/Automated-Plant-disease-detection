"""Grad-CAM visual explanation utilities for PyTorch CNN / transfer models."""

from __future__ import annotations

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image


class GradCAM:
    """Computes class-discriminative Grad-CAM heatmaps for a target convolutional layer."""

    def __init__(self, model: nn.Module, target_layer: nn.Module) -> None:
        self.model = model
        self.target_layer = target_layer
        self.activations: torch.Tensor | None = None
        self.gradients: torch.Tensor | None = None
        self._handles = [
            target_layer.register_forward_hook(self._save_activation),
            target_layer.register_full_backward_hook(self._save_gradient),
        ]

    def _save_activation(self, module: nn.Module, inputs: tuple, output: torch.Tensor) -> None:
        self.activations = output.detach()

    def _save_gradient(
        self,
        module: nn.Module,
        grad_input: tuple,
        grad_output: tuple,
    ) -> None:
        self.gradients = grad_output[0].detach()

    def remove_hooks(self) -> None:
        for handle in self._handles:
            handle.remove()
        self._handles.clear()

    def generate(
        self,
        input_tensor: torch.Tensor,
        class_idx: int | None = None,
    ) -> tuple[np.ndarray, int, float, torch.Tensor]:
        """Generate normalized [0, 1] Grad-CAM map plus prediction info.

        Args:
            input_tensor: Shape (1, 3, H, W).
            class_idx: Target class index; defaults to argmax predicted class.

        Returns:
            cam: 2D float32 numpy array in [0, 1] resized to (H, W).
            pred_idx: Predicted top-1 class index.
            pred_prob: Softmax probability of the target class.
            probs: Full softmax probability vector (C,).
        """
        self.model.eval()
        self.model.zero_grad(set_to_none=True)

        x = input_tensor.clone().requires_grad_(True)
        logits = self.model(x)
        probs = F.softmax(logits, dim=1)[0]
        pred_idx = int(torch.argmax(probs).item())
        target_idx = pred_idx if class_idx is None else int(class_idx)
        score = logits[0, target_idx]
        score.backward()

        if self.activations is None or self.gradients is None:
            raise RuntimeError("Grad-CAM hooks did not capture activations/gradients.")

        # Global-average pool gradients over spatial dims
        weights = self.gradients.mean(dim=(2, 3), keepdim=True)
        cam_map = (weights * self.activations).sum(dim=1, keepdim=True)
        cam_map = F.relu(cam_map)
        cam_map = F.interpolate(
            cam_map,
            size=input_tensor.shape[2:],
            mode="bilinear",
            align_corners=False,
        )
        cam = cam_map[0, 0].cpu().numpy().astype(np.float32)
        cam_min, cam_max = float(cam.min()), float(cam.max())
        if cam_max - cam_min > 1e-8:
            cam = (cam - cam_min) / (cam_max - cam_min)
        else:
            cam = np.zeros_like(cam)

        return cam, pred_idx, float(probs[target_idx].item()), probs.detach().cpu()


def overlay_heatmap(
    image: Image.Image,
    cam: np.ndarray,
    alpha: float = 0.45,
    colormap: int = cv2.COLORMAP_JET,
) -> tuple[Image.Image, Image.Image]:
    """Overlay a [0, 1] Grad-CAM map onto an RGB PIL image.

    Returns:
        (heatmap_only_pil, overlay_pil) resized to match the original image.
    """
    rgb = np.array(image.convert("RGB"))
    h, w = rgb.shape[:2]
    cam_resized = cv2.resize(cam, (w, h), interpolation=cv2.INTER_CUBIC)
    cam_resized = np.clip(cam_resized, 0.0, 1.0)
    heatmap_uint8 = np.uint8(255 * cam_resized)
    heatmap_bgr = cv2.applyColorMap(heatmap_uint8, colormap)
    heatmap_rgb = cv2.cvtColor(heatmap_bgr, cv2.COLOR_BGR2RGB)

    blended = (1.0 - alpha) * rgb.astype(np.float32) + alpha * heatmap_rgb.astype(np.float32)
    blended = np.clip(blended, 0, 255).astype(np.uint8)
    return Image.fromarray(heatmap_rgb), Image.fromarray(blended)
