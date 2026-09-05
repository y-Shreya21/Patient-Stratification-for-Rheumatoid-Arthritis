"""Grad-CAM explainability module for DenseNet-121."""

import logging
import os
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image
from torch import nn

from dataset import get_image_transform

logger = logging.getLogger("patient_stratification")


class GradCAM:
    """Gradient-weighted Class Activation Mapping for generating model predictions heatmap."""

    def __init__(self, model: nn.Module, target_layer: nn.Module):
        self.model = model
        self.target_layer = target_layer
        self.gradients = None
        self.activations = None
        self.hook_handles = []
        
        # Register forward and backward hooks to capture activations and gradients
        self.hook_handles.append(self.target_layer.register_forward_hook(self._save_activation))
        self.hook_handles.append(self.target_layer.register_full_backward_hook(self._save_gradient))

    def _save_activation(self, module, input, output):
        self.activations = output.detach()

    def _save_gradient(self, module, grad_input, grad_output):
        self.gradients = grad_output[0].detach()

    def remove_hooks(self):
        """Remove registered hooks from the model."""
        for handle in self.hook_handles:
            handle.remove()

    def generate(self, input_tensor: torch.Tensor) -> tuple[np.ndarray, float]:
        """Generate Grad-CAM activation map for the given input tensor.
        
        Returns:
            Tuple[np.ndarray, float]: Heatmap activation array and model probability score.
        """
        self.model.zero_grad()
        
        # Forward pass
        logits = self.model(input_tensor)
        if logits.numel() != 1:
            raise ValueError(
                "GradCAM.generate expects a model that returns one logit for one input image."
            )
        prob = torch.sigmoid(logits.reshape(-1)[0]).item()
        
        # Binary classification score (gradient target)
        score = logits.reshape(-1)[0]
        score.backward()

        # Capture gradients and activations
        if self.gradients is None or self.activations is None:
            raise RuntimeError("Grad-CAM hooks did not capture activations and gradients.")
        if self.gradients.ndim != 4 or self.activations.ndim != 4:
            raise RuntimeError("Grad-CAM target layer must produce a 4D feature map.")

        gradients = self.gradients[0].cpu().numpy()  # [channels, H, W]
        activations = self.activations[0].cpu().numpy()  # [channels, H, W]

        # Global average pool the gradients
        weights = np.mean(gradients, axis=(1, 2))  # [channels]

        # Compute weighted sum of activations
        cam = np.zeros(activations.shape[1:], dtype=np.float32)
        for i, w in enumerate(weights):
            cam += w * activations[i]

        # Apply ReLU to keep only positive activations
        cam = np.maximum(cam, 0)
        
        # Normalize between [0, 1]
        if cam.max() > 0:
            cam = cam / cam.max()

        return cam, prob


def generate_gradcam_visualizations(
    model: nn.Module,
    image_path: str,
    output_dir: str = "artifacts/gradcam",
    device: str = "cpu"
) -> str:
    """Load image, run Grad-CAM, overlay heatmap on the original X-ray, and save output.
    
    Returns:
        str: Absolute filepath of the saved Grad-CAM image.
    """
    device = torch.device(device)
    model.to(device)
    model.eval()

    # 1. Identify the last convolutional layer before global pooling.
    try:
        feature_extractor = model.backbone.features
    except AttributeError as exc:
        raise AttributeError("Model must expose convolutional features at backbone.features.") from exc

    target_layer = next(
        (layer for layer in reversed(list(feature_extractor.modules())) if isinstance(layer, nn.Conv2d)),
        None,
    )
    if target_layer is None:
        raise ValueError("Could not find a convolutional target layer for Grad-CAM.")

    # 2. Load and preprocess image
    if not os.path.exists(image_path):
        raise FileNotFoundError(f"Image not found at path: {image_path}")
        
    orig_img = Image.open(image_path).convert("RGB")
    transform = get_image_transform(image_size=224, is_training=False)
    input_tensor = transform(orig_img).unsqueeze(0).to(device)

    # 3. Generate heatmap
    gradcam = GradCAM(model, target_layer)
    try:
        heatmap, prob = gradcam.generate(input_tensor)
    finally:
        gradcam.remove_hooks()

    # 4. Resize and overlay heatmap
    w, h = orig_img.size
    heatmap_resized = cv2.resize(heatmap, (w, h))
    
    # Scale heatmap to [0, 255]
    heatmap_color = np.uint8(255 * heatmap_resized)
    heatmap_color = cv2.applyColorMap(heatmap_color, cv2.COLORMAP_JET)
    heatmap_color = cv2.cvtColor(heatmap_color, cv2.COLOR_BGR2RGB)

    # Blend original and heatmap
    orig_np = np.array(orig_img)
    blended = cv2.addWeighted(orig_np, 0.6, heatmap_color, 0.4, 0)

    # 5. Plot and Save
    plt.figure(figsize=(10, 5))
    
    # Subplot 1: Original X-Ray
    plt.subplot(1, 2, 1)
    plt.imshow(orig_img)
    plt.title("Original X-Ray")
    plt.axis("off")
    
    # Subplot 2: Grad-CAM Overlay
    plt.subplot(1, 2, 2)
    plt.imshow(blended)
    label_str = "Abnormal" if prob >= 0.5 else "Normal"
    plt.title(f"Grad-CAM Heatmap\nPred: {label_str} (Prob: {prob:.4f})")
    plt.axis("off")

    plt.tight_layout()
    
    # Save file
    output_path = Path(output_dir).expanduser().resolve()
    output_path.mkdir(parents=True, exist_ok=True)
    img_name = os.path.splitext(os.path.basename(image_path))[0]
    # Include patient_id from path if available for clear labeling
    parts = Path(image_path).parts
    patient_id = next((part for part in parts if "patient" in part), "unknown")
    save_filename = f"{patient_id}_{img_name}_gradcam.png"
    save_path = output_path / save_filename
    
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    
    logger.info("Grad-CAM visualization saved to %s", save_path)
    return str(save_path)
