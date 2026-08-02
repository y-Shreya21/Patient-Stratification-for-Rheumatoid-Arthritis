"""Preprocessing functions for images and clinical features."""

from typing import List, Optional
from torchvision import transforms


def get_image_transform(
    image_size: int = 224,
    mean: Optional[List[float]] = None,
    std: Optional[List[float]] = None,
) -> transforms.Compose:
    """Return standard ImageNet transformation pipeline for PIL images.

    Args:
        image_size: Dimension to resize image.
        mean: List of channel means for normalization.
        std: List of channel stds for normalization.

    Returns:
        transforms.Compose: Composed transforms.
    """
    if mean is None:
        mean = [0.485, 0.456, 0.406]
    if std is None:
        std = [0.229, 0.224, 0.225]

    return transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=mean, std=std),
        ]
    )
