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
        self.activations = output

    def _save_gradient(self, module, grad_input, grad_output):
        self.gradients = grad_output[0]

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
        prob = torch.sigmoid(logits).item()
        
        # Binary classification score (gradient target)
        score = logits[0, 0]
        score.backward()

        # Capture gradients and activations
        gradients = self.gradients.cpu().data.numpy()[0]  # [channels, H, W]
        activations = self.activations.cpu().data.numpy()[0]  # [channels, H, W]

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

    # 1. Identify target layer in DenseNet-121
    # Standard layer is the last conv layer in the dense block 4
    try:
        target_layer = model.backbone.features.denseblock4.denselayer16.conv2
    except AttributeError:
        # Fallback to the end of the features sequential module
        target_layer = model.backbone.features[-1]
        logger.info(f"Target layer fallback used: {target_layer}")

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
    os.makedirs(output_dir, exist_ok=True)
    img_name = os.path.splitext(os.path.basename(image_path))[0]
    # Include patient_id from path if available for clear labeling
    parts = Path(image_path).parts
    patient_id = next((part for part in parts if "patient" in part), "unknown")
    save_filename = f"{patient_id}_{img_name}_gradcam.png"
    save_path = os.path.join(output_dir, save_filename)
    
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    
    logger.info(f"Grad-CAM visualization saved to {save_path}")
    return save_path
