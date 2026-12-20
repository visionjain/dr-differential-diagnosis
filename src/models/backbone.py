from __future__ import annotations

from typing import Optional, Tuple

import timm
import torch
import torch.nn as nn
from torchvision import models


class CBAM(nn.Module):
    """Convolutional Block Attention Module — channel + spatial attention gates.
    Documented +1-2% QWK on DR grading (Woo et al. ECCV 2018).
    Lightweight: ~50K extra params for 1792-ch B4, ~130K for 2560-ch B7.
    """
    def __init__(self, channels: int, reduction: int = 16) -> None:
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.channel_mlp = nn.Sequential(
            nn.Linear(channels, channels // reduction, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(channels // reduction, channels, bias=False),
        )
        self.spatial_conv = nn.Conv2d(2, 1, kernel_size=7, padding=3, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        avg_c = self.channel_mlp(self.avg_pool(x).flatten(1))
        max_c = self.channel_mlp(self.max_pool(x).flatten(1))
        x = x * self.sigmoid(avg_c + max_c).unsqueeze(-1).unsqueeze(-1)
        avg_s = x.mean(dim=1, keepdim=True)
        max_s = x.max(dim=1, keepdim=True)[0]
        x = x * self.sigmoid(self.spatial_conv(torch.cat([avg_s, max_s], dim=1)))
        return x


class CNNBranch(nn.Module):
    """CNN feature extractor.
    Supported backbones:
      resnet18         → 512-dim
      efficientnet_b4  → 1792-dim  (strong baseline, 380px)
      efficientnet_b5  → 2048-dim  (IN-12k pretrained, 456px)
      efficientnetv2_m → 1280-dim  (AGC trained, 480px)
      convnext_base    → 1024-dim  (CLIP pretrained, 224px)
      convnext_large   → 1536-dim  (IN-22k pretrained, 384px)
    """

    _TIMM_CONFIGS = {
        "efficientnet_b4":  ("efficientnet_b4.ra2_in1k",                    1792),
        "efficientnet_b5":  ("efficientnet_b5.sw_in12k_ft_in1k",            2048),
        "efficientnetv2_m": ("efficientnetv2_rw_m.agc_in1k",                2152),
        "convnext_base":    ("convnext_base.clip_laion2b_augreg_ft_in1k",   1024),
        "convnext_large":   ("convnext_large.fb_in22k_ft_in1k_384",         1536),
    }

    def __init__(
        self,
        backbone_type: str = "resnet18",
        pretrained_simclr_path: Optional[str] = None,
        use_cbam: bool = False,
    ) -> None:
        super().__init__()
        self.backbone_type = backbone_type

        if backbone_type == "resnet18":
            base = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
            self.feature_extractor = nn.Sequential(*list(base.children())[:-2])
            self.feature_dim = 512
        elif backbone_type in self._TIMM_CONFIGS:
            timm_name, feat_dim = self._TIMM_CONFIGS[backbone_type]
            self.feature_extractor = timm.create_model(
                timm_name, pretrained=True, num_classes=0, global_pool=""
            )
            self.feature_dim = feat_dim
        else:
            raise ValueError(f"Unknown backbone_type: {backbone_type}. "
                             f"Choose from: resnet18, {', '.join(self._TIMM_CONFIGS)}")

        self.cbam = CBAM(self.feature_dim) if use_cbam else None
        self.gap = nn.AdaptiveAvgPool2d(1)

        if pretrained_simclr_path is not None:
            state = torch.load(pretrained_simclr_path, map_location="cpu")
            self.load_state_dict(state, strict=False)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        feature_maps = self.feature_extractor(x)  # (B, C, H, W)
        if self.cbam is not None:
            feature_maps = self.cbam(feature_maps)
        pooled = self.gap(feature_maps).flatten(1)
        return pooled, feature_maps


class ViTBranch(nn.Module):
    """ViT-Base feature extractor. Always uses 224-input ViT with internal resize if needed."""

    def __init__(self, img_size: int = 224, freeze: bool = False) -> None:
        super().__init__()
        # ViT is fixed at 224; we resize internally if main img_size differs
        self.vit = timm.create_model("vit_base_patch16_224", pretrained=True, num_classes=0)
        self.vit_dim = 768
        self._needs_resize = (img_size != 224)

        if freeze:
            for p in self.vit.parameters():
                p.requires_grad = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self._needs_resize:
            import torch.nn.functional as F
            x = F.interpolate(x, size=(224, 224), mode="bilinear", align_corners=False)
        return self.vit(x)  # (B, 768)


class AttentionFusionBlock(nn.Module):
    def __init__(
        self,
        cnn_dim: int = 512,
        vit_dim: int = 768,
        proj_dim: int = 256,
        num_heads: int = 4,
    ) -> None:
        super().__init__()
        self.cnn_proj = nn.Linear(cnn_dim, proj_dim)
        self.vit_proj = nn.Linear(vit_dim, proj_dim)
        self.attn = nn.MultiheadAttention(embed_dim=proj_dim, num_heads=num_heads, batch_first=True)
        self.out_proj = nn.Linear(proj_dim * 2, 512)
        self.norm = nn.LayerNorm(proj_dim * 2)

    def forward(self, cnn_feat: torch.Tensor, vit_feat: torch.Tensor) -> torch.Tensor:
        c = self.cnn_proj(cnn_feat).unsqueeze(1)  # (B, 1, 256)
        v = self.vit_proj(vit_feat).unsqueeze(1)  # (B, 1, 256)
        tokens = torch.cat([c, v], dim=1)          # (B, 2, 256)
        attn_out, _ = self.attn(tokens, tokens, tokens)
        fused = attn_out.flatten(1)                # (B, 512)
        fused = self.norm(fused)
        return self.out_proj(fused)                # always (B, 512)


class HybridDRModel(nn.Module):
    def __init__(
        self,
        num_classes: int = 5,
        use_ordinal: bool = False,
        pretrained_simclr_path: Optional[str] = None,
        backbone_type: str = "resnet18",
        img_size: int = 224,
        freeze_vit: bool = False,
        use_cbam: bool = False,
    ) -> None:
        super().__init__()
        self.cnn = CNNBranch(backbone_type=backbone_type, pretrained_simclr_path=pretrained_simclr_path, use_cbam=use_cbam)
        self.vit = ViTBranch(img_size=img_size, freeze=freeze_vit)
        self.fusion = AttentionFusionBlock(cnn_dim=self.cnn.feature_dim, vit_dim=768)
        self.use_ordinal = use_ordinal
        self.cnn_feature_dim = self.cnn.feature_dim

        if use_ordinal:
            from .ordinal import OrdinalHead
            self.head = OrdinalHead(in_features=512, num_classes=num_classes)
        else:
            self.head = nn.Sequential(
                nn.Linear(512, 256),
                nn.ReLU(),
                nn.Dropout(0.3),
                nn.Linear(256, num_classes),
            )

        self._feature_maps: Optional[torch.Tensor] = None

    def get_cnn_feature_maps(self) -> Optional[torch.Tensor]:
        return self._feature_maps

    def forward(
        self, x: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        cnn_feat, feature_maps = self.cnn(x)
        self._feature_maps = feature_maps
        vit_feat = self.vit(x)
        fused = self.fusion(cnn_feat, vit_feat)
        logits = self.head(fused)
        return logits, cnn_feat, vit_feat, fused
