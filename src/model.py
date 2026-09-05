"""DenseNet-121 binary classifier architecture for rheumatoid arthritis diagnosis classification."""

import torch
from torch import nn
from torchvision import models


class DenseNetBinaryClassifier(nn.Module):
    """DenseNet-121 classifier for normal vs abnormal X-ray classification."""

    def __init__(self, dropout_rate: float = 0.5):
        super().__init__()
        # Load DenseNet-121 with modern weights API
        self.backbone = models.densenet121(weights=models.DenseNet121_Weights.DEFAULT)
        
        # Get classifier input dimension (should be 1024)
        in_features = self.backbone.classifier.in_features
        
        # Replace the original classification head with Identity to extract raw embeddings
        self.backbone.classifier = nn.Identity()
        
        # Custom binary classification head with dropout regularization
        self.classifier_head = nn.Sequential(
            nn.Linear(in_features, 256),
            nn.ReLU(),
            nn.Dropout(p=dropout_rate),
            nn.Linear(256, 1)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass through DenseNet backbone and custom binary classification head."""
        features = self.backbone(x)
        logits = self.classifier_head(features)
        return logits

    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        """Extract the 1024-dimensional feature representation after global average pooling."""
        return self.backbone(x)

    def freeze_features(self) -> None:
        """Freeze the DenseNet convolutional feature extractor."""
        for param in self.backbone.parameters():
            param.requires_grad = False

    def unfreeze_features(self) -> None:
        """Unfreeze all DenseNet parameters for end-to-end fine-tuning."""
        for param in self.backbone.parameters():
            param.requires_grad = True


class DenseNetD07JointScorer(nn.Module):
    """DenseNet-121 architecture for D07 RA joint X-rays predicting mTSS scores and phenotypes.
    
    Extracts 1024-D joint damage representations and predicts continuous erosion,
    joint space narrowing (JSN), and structural phenotype category.
    """

    def __init__(self, dropout_rate: float = 0.3):
        super().__init__()
        self.backbone = models.densenet121(weights=models.DenseNet121_Weights.DEFAULT)
        in_features = self.backbone.classifier.in_features
        self.backbone.classifier = nn.Identity()

        # Continuous score prediction heads
        self.erosion_head = nn.Sequential(
            nn.Linear(in_features, 256),
            nn.ReLU(),
            nn.Dropout(p=dropout_rate),
            nn.Linear(256, 1)
        )
        self.jsn_head = nn.Sequential(
            nn.Linear(in_features, 256),
            nn.ReLU(),
            nn.Dropout(p=dropout_rate),
            nn.Linear(256, 1)
        )
        # Phenotype classification head (4 clinical structural subtypes)
        self.phenotype_head = nn.Sequential(
            nn.Linear(in_features, 256),
            nn.ReLU(),
            nn.Dropout(p=dropout_rate),
            nn.Linear(256, 4)
        )

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        """Forward pass predicting erosion, JSN, phenotype logits, and returning embeddings."""
        features = self.backbone(x)
        pred_erosion = self.erosion_head(features)
        pred_jsn = self.jsn_head(features)
        pred_phenotype = self.phenotype_head(features)

        return {
            "erosion": pred_erosion.squeeze(-1),
            "jsn": pred_jsn.squeeze(-1),
            "phenotype": pred_phenotype,
            "features": features
        }

    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        """Extract the 1024-dimensional feature representation."""
        return self.backbone(x)

    def freeze_features(self) -> None:
        """Freeze convolutional feature extractor."""
        for param in self.backbone.parameters():
            param.requires_grad = False

    def unfreeze_features(self) -> None:
        """Unfreeze all parameters for fine-tuning."""
        for param in self.backbone.parameters():
            param.requires_grad = True

