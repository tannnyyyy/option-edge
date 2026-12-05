"""Multi-Modal Vision Transformer Architectures for OptionEdge (Phases 4, 5 & 6).

Provides two ONNX-export-friendly PyTorch modules:
    1. CandlestickViT: Pretrained vit_tiny_patch16_224 (last 2 blocks unfrozen) +
       regularized classification head -> logits [B, 1].
    2. MultiModalOptionEdgeNet: Late-Fusion Neural Head combining vit_tiny_patch16_224
       visual embeddings (192-d) + Tabular MLP embeddings (64-d) -> 256-d fusion head
       -> logits [B, 1].

Both expose `extract_last_attention(image_tensor)` as a separate method outside
`forward()` so `torch.onnx.export` traces a completely static graph in Phase 5.
"""

from __future__ import annotations

import os

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

import timm
import torch
import torch.nn as nn
import torch.nn.functional as F

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

_PRETRAINED_VIT_STATE: dict[str, torch.Tensor] | None = None


def _create_vit_backbone(pretrained: bool = True, unfreeze_last_n: int = 2) -> nn.Module:
    """Create vit_tiny_patch16_224 (192-d) freezing patch_embed and early blocks."""
    global _PRETRAINED_VIT_STATE

    if pretrained:
        if _PRETRAINED_VIT_STATE is None:
            backbone = timm.create_model(
                "vit_tiny_patch16_224",
                pretrained=True,
                num_classes=0,
            )
            _PRETRAINED_VIT_STATE = {
                k: v.detach().cpu().clone() for k, v in backbone.state_dict().items()
            }
        else:
            backbone = timm.create_model(
                "vit_tiny_patch16_224",
                pretrained=False,
                num_classes=0,
            )
            backbone.load_state_dict(_PRETRAINED_VIT_STATE)
    else:
        backbone = timm.create_model(
            "vit_tiny_patch16_224",
            pretrained=False,
            num_classes=0,
        )
    # Freeze all backbone parameters first
    for param in backbone.parameters():
        param.requires_grad = False

    # Unfreeze last `unfreeze_last_n` transformer blocks + final norm only when unfreeze_last_n > 0
    if unfreeze_last_n > 0:
        num_blocks = len(backbone.blocks)
        for idx in range(num_blocks - unfreeze_last_n, num_blocks):
            for param in backbone.blocks[idx].parameters():
                param.requires_grad = True

        if hasattr(backbone, "norm") and backbone.norm is not None:
            for param in backbone.norm.parameters():
                param.requires_grad = True

    return backbone


@torch.no_grad()
def _extract_vit_last_attention(backbone: nn.Module, image_tensor: torch.Tensor) -> torch.Tensor:
    """Extract last-block CLS-to-patch attention heatmap upsampled to (B, 224, 224).

    Computes attention weights explicitly from the last block's qkv projection so it
    works identically whether timm fused SDPA is enabled or disabled.
    """
    was_training = backbone.training
    backbone.eval()

    x = backbone.patch_embed(image_tensor)
    x = backbone._pos_embed(x)
    x = backbone.patch_drop(x)
    x = backbone.norm_pre(x)

    for blk in backbone.blocks[:-1]:
        x = blk(x)

    last_blk = backbone.blocks[-1]
    h = last_blk.norm1(x)
    attn = last_blk.attn

    B, N, C = h.shape
    qkv = attn.qkv(h).reshape(B, N, 3, attn.num_heads, attn.head_dim).permute(2, 0, 3, 1, 4)
    q, k, _ = qkv.unbind(0)
    if hasattr(attn, "q_norm") and attn.q_norm is not None:
        q = attn.q_norm(q)
    if hasattr(attn, "k_norm") and attn.k_norm is not None:
        k = attn.k_norm(k)

    scores = (q * attn.scale) @ k.transpose(-2, -1)  # (B, heads, N, N)
    weights = scores.softmax(dim=-1)

    # CLS token (index 0) attention over the 196 spatial patches (14x14)
    n_prefix = getattr(backbone, "num_prefix_tokens", 1)
    cls_attn = weights[:, :, 0, n_prefix:].mean(dim=1)  # (B, 196)
    grid_size = int(cls_attn.shape[-1] ** 0.5)
    attn_map = cls_attn.reshape(B, 1, grid_size, grid_size)

    # Upsample to input image resolution (224, 224) and min-max normalize per sample
    upsampled = F.interpolate(
        attn_map,
        size=(image_tensor.shape[-2], image_tensor.shape[-1]),
        mode="bilinear",
        align_corners=False,
    ).squeeze(1)

    flat_min = upsampled.amin(dim=(1, 2), keepdim=True)
    flat_max = upsampled.amax(dim=(1, 2), keepdim=True)
    normalized = (upsampled - flat_min) / (flat_max - flat_min + 1e-8)

    if was_training:
        backbone.train()

    return normalized


class CandlestickViT(nn.Module):
    """Visual-only ViT classifier over 224x224 candlestick charts."""

    def __init__(self, pretrained: bool = True, unfreeze_last_n: int = 2) -> None:
        super().__init__()
        self.backbone = _create_vit_backbone(pretrained=pretrained, unfreeze_last_n=unfreeze_last_n)
        embed_dim = int(self.backbone.num_features)  # 192 for vit_tiny_patch16_224
        self.head = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(embed_dim, 64),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(64, 1),
        )

    def backbone_trainable_params(self) -> list[nn.Parameter]:
        return [p for p in self.backbone.parameters() if p.requires_grad]

    def head_trainable_params(self) -> list[nn.Parameter]:
        return [p for p in self.head.parameters() if p.requires_grad]

    def forward(self, image_tensor: torch.Tensor) -> torch.Tensor:
        """Forward pass returning direction logits of shape [B, 1]."""
        vis_emb = self.backbone(image_tensor)
        return self.head(vis_emb)

    def extract_last_attention(self, image_tensor: torch.Tensor) -> torch.Tensor:
        """Return normalized [B, 224, 224] last-block CLS attention heatmap."""
        return _extract_vit_last_attention(self.backbone, image_tensor)


class MultiModalOptionEdgeNet(nn.Module):
    """Late-Fusion Multi-Modal Network (Candlestick ViT + Tabular MLP) -> logits [B, 1].

    ONNX-clean static forward graph taking:
        - image_tensor:   FloatTensor [B, 3, 224, 224]
        - tabular_tensor: FloatTensor [B, tabular_dim] (default 41)
    and returning direction logits [B, 1].
    """

    def __init__(
        self,
        tabular_dim: int = 41,
        pretrained: bool = True,
        unfreeze_last_n: int = 2,
    ) -> None:
        super().__init__()
        self.tabular_dim = int(tabular_dim)
        self.backbone = _create_vit_backbone(pretrained=pretrained, unfreeze_last_n=unfreeze_last_n)
        vis_dim = int(self.backbone.num_features)  # 192 for vit_tiny_patch16_224

        self.tabular_branch = nn.Sequential(
            nn.Linear(self.tabular_dim, 64),
            nn.LayerNorm(64),
            nn.GELU(),
            nn.Dropout(0.3),
            nn.Linear(64, 64),
            nn.GELU(),
        )

        fusion_dim = vis_dim + 64  # 256
        self.fusion_head = nn.Sequential(
            nn.LayerNorm(fusion_dim),
            nn.Dropout(0.35),
            nn.Linear(fusion_dim, 64),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(64, 1),
        )

    def backbone_trainable_params(self) -> list[nn.Parameter]:
        return [p for p in self.backbone.parameters() if p.requires_grad]

    def head_trainable_params(self) -> list[nn.Parameter]:
        params = list(self.tabular_branch.parameters()) + list(self.fusion_head.parameters())
        return [p for p in params if p.requires_grad]

    def forward(
        self,
        image_tensor: torch.Tensor,
        tabular_tensor: torch.Tensor,
    ) -> torch.Tensor:
        """Static ONNX-exportable forward pass returning direction logits [B, 1]."""
        vis_emb = self.backbone(image_tensor)
        tab_emb = self.tabular_branch(tabular_tensor)
        fused = torch.cat((vis_emb, tab_emb), dim=1)
        return self.fusion_head(fused)

    def extract_last_attention(self, image_tensor: torch.Tensor) -> torch.Tensor:
        """Return normalized [B, 224, 224] last-block CLS attention heatmap."""
        return _extract_vit_last_attention(self.backbone, image_tensor)


class OptionEdgeV2Net(nn.Module):
    """Upgraded v2 Frozen-ViT + Compact 15-Feature Late-Fusion Net with Baked Platt Calibration.

    - All 12 ViT blocks are frozen (fixed 192-dim visual encoder) to prevent Fold-1 overfitting.
    - Visual projection: Linear(192, 32) -> LayerNorm(32) -> GELU -> Dropout(0.4)
    - Tabular branch:    Linear(15, 32)  -> LayerNorm(32) -> GELU -> Dropout(0.4)
    - Fusion MLP:        LayerNorm(64) -> Dropout(0.35) -> Linear(64, 32) -> GELU -> Dropout(0.25) -> Linear(32, 1)
    - Platt calibration buffers (`platt_scale`, `platt_bias`) applied linearly inside `forward()`
      so exported ONNX FP32/FP16/INT8 artifacts output calibrated logits directly.
    """

    def __init__(self, tabular_dim: int = 15, pretrained: bool = True) -> None:
        super().__init__()
        self.tabular_dim = int(tabular_dim)
        self.backbone = _create_vit_backbone(pretrained=pretrained, unfreeze_last_n=0)
        vis_dim = int(self.backbone.num_features)  # 192 for vit_tiny_patch16_224

        self.visual_proj = nn.Sequential(
            nn.Linear(vis_dim, 32),
            nn.LayerNorm(32),
            nn.GELU(),
            nn.Dropout(0.4),
        )
        self.tabular_branch = nn.Sequential(
            nn.Linear(self.tabular_dim, 32),
            nn.LayerNorm(32),
            nn.GELU(),
            nn.Dropout(0.4),
        )
        self.fusion_head = nn.Sequential(
            nn.LayerNorm(64),
            nn.Dropout(0.35),
            nn.Linear(64, 32),
            nn.GELU(),
            nn.Dropout(0.25),
            nn.Linear(32, 1),
        )
        # Monotonic Platt scaling parameters fit strictly on val_idx (identity during training)
        self.register_buffer("platt_scale", torch.ones(1, dtype=torch.float32))
        self.register_buffer("platt_bias", torch.zeros(1, dtype=torch.float32))

    def trainable_params(self) -> list[nn.Parameter]:
        return [p for p in self.parameters() if p.requires_grad]

    def set_platt_calibration(self, scale: float, bias: float) -> None:
        self.platt_scale.fill_(float(scale))
        self.platt_bias.fill_(float(bias))

    def forward_from_embeddings(
        self,
        vis_emb: torch.Tensor,
        tabular_tensor: torch.Tensor,
        apply_calibration: bool = True,
    ) -> torch.Tensor:
        """Fast head-only forward pass from precomputed 192-dim frozen ViT embeddings."""
        v = self.visual_proj(vis_emb)
        t = self.tabular_branch(tabular_tensor)
        fused = torch.cat((v, t), dim=1)
        raw_logit = self.fusion_head(fused)
        if apply_calibration:
            return raw_logit * self.platt_scale + self.platt_bias
        return raw_logit

    def forward(
        self,
        image_tensor: torch.Tensor,
        tabular_tensor: torch.Tensor,
    ) -> torch.Tensor:
        """Static ONNX-exportable end-to-end forward pass returning calibrated logits [B, 1]."""
        vis_emb = self.backbone(image_tensor)
        v = self.visual_proj(vis_emb)
        t = self.tabular_branch(tabular_tensor)
        fused = torch.cat((v, t), dim=1)
        raw_logit = self.fusion_head(fused)
        return raw_logit * self.platt_scale + self.platt_bias

    def extract_last_attention(self, image_tensor: torch.Tensor) -> torch.Tensor:
        """Return normalized [B, 224, 224] last-block CLS attention heatmap."""
        return _extract_vit_last_attention(self.backbone, image_tensor)


class OptionEdgeV3Net(OptionEdgeV2Net):
    """Upgraded v3 Frozen-ViT + Top-20 Options/Macro/Price Late-Fusion Net with Baked Platt Calibration."""

    def __init__(self, tabular_dim: int = 20, pretrained: bool = True) -> None:
        super().__init__(tabular_dim=tabular_dim, pretrained=pretrained)
