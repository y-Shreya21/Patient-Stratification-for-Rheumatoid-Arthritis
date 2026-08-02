"""Unit tests for preprocessing module."""

import torch
from PIL import Image
from patient_stratification.preprocessing import get_image_transform


def test_get_image_transform():
    """Verify that image transforms correctly resize and format PIL images."""
    transform = get_image_transform(image_size=224)
    # Create a small dummy red image
    dummy_img = Image.new("RGB", (100, 150), color=(255, 0, 0))

    tensor = transform(dummy_img)

    assert isinstance(tensor, torch.Tensor)
    assert tensor.shape == (3, 224, 224)
    # Mean of normalization makes it numeric
    assert tensor.dtype == torch.float32
