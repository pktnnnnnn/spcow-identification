from __future__ import annotations

from typing import Literal

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as tvm


BackboneName = Literal[
    "convnext_tiny",
    "resnet18",
    "resnet50",
]


class EmbeddingNet(nn.Module):
    """
    Image embedding model for metric learning.

    Output:
      L2-normalized embedding of shape [B, embedding_dim]
    """

    def __init__(
        self,
        backbone_name: BackboneName = "convnext_tiny",
        embedding_dim: int = 128,
        pretrained: bool = True,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()

        self.backbone_name = backbone_name
        self.embedding_dim = embedding_dim

        self.feature_extractor: nn.Module
        self.pool: nn.Module
        feat_dim: int

        if backbone_name == "convnext_tiny":
            weights = tvm.ConvNeXt_Tiny_Weights.IMAGENET1K_V1 if pretrained else None
            model = tvm.convnext_tiny(weights=weights)

            self.feature_extractor = model.features
            self.pool = model.avgpool
            feat_dim = model.classifier[2].in_features  # usually 768

        elif backbone_name == "resnet18":
            weights = tvm.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
            model = tvm.resnet18(weights=weights)

            # everything except final fc
            self.feature_extractor = nn.Sequential(*list(model.children())[:-1])
            self.pool = nn.Identity()
            feat_dim = model.fc.in_features  # 512

        elif backbone_name == "resnet50":
            weights = tvm.ResNet50_Weights.IMAGENET1K_V2 if pretrained else None
            model = tvm.resnet50(weights=weights)

            self.feature_extractor = nn.Sequential(*list(model.children())[:-1])
            self.pool = nn.Identity()
            feat_dim = model.fc.in_features  # 2048

        else:
            raise ValueError(f"Unsupported backbone_name: {backbone_name}")

        head_layers: list[nn.Module] = []
        if dropout > 0:
            head_layers.append(nn.Dropout(dropout))
        head_layers.append(nn.Linear(feat_dim, embedding_dim))
        self.embedding_head = nn.Sequential(*head_layers)

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        x = self.feature_extractor(x)
        x = self.pool(x)
        x = torch.flatten(x, 1)
        return x

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feats = self.forward_features(x)
        emb = self.embedding_head(feats)
        emb = F.normalize(emb, p=2, dim=1)
        return emb
    