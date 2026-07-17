"""
Visual Feature Encoder Branch (`VisualEncoder`)

Receives multi-scale feature pyramid [F_1, F_2, F_3] from the shared backbone,
aligns channels via 1x1 convolutions (`proj_blocks`), upsamples strides 8 and 16
to stride 4 resolution, sums them (`fused = fused + upsampled`), and applies a
depthwise-separable 3x3 smoothing block (`smoothing_block`) to eliminate checkerboard/aliasing artifacts.

Why is this branch named `VisualEncoder`?
Because it encodes multi-scale semantic appearance cues (Car vs. Pedestrian, 2D boundaries,
textures) at a uniform Stride 4 resolution (`[B, 128, H/4, W/4]`), ready to be fused
with `DepthFeatureDecoder` inside `ConvGRUFusionModule`.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List


class VisualEncoder(nn.Module):
    """
    Visual feature encoder branch with depthwise-separable checkerboard smoothing.
    
    Input Shapes (from shared backbone pyramid):
        - F_1 (Stride 4):  [B, C1, H/4, W/4]   (e.g. C1=24 for MobileNetV3)
        - F_2 (Stride 8):  [B, C2, H/8, W/8]   (e.g. C2=40)
        - F_3 (Stride 16): [B, C3, H/16, W/16] (e.g. C3=112)       
    Output Shape:
        - visual_feats: [B, feature_dim=128, H/4, W/4]
    """
    def __init__(self,
                 in_channels_list: List[int],
                 feature_dim: int = 128,
                 group_norm_groups: int = 16):
        """
        Args:
            in_channels_list: Channel counts of backbone stages (e.g., [24, 40, 112]).
            feature_dim: Output unified feature dimension (default 128).
            group_norm_groups: Number of groups for GroupNorm (default 16).
        """
        super().__init__()
        self.in_channels_list = in_channels_list
        self.feature_dim = feature_dim

        # Channel Alignment (`proj_blocks`) - NO UPSAMPLING HERE!
        # Projections to align each scale to uniform `feature_dim` (128) channels.
        self.proj_blocks = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(in_c, feature_dim, kernel_size=1, bias=False),
                nn.GroupNorm(group_norm_groups, feature_dim),
                nn.GELU()
            )
            for in_c in in_channels_list
        ])

        # Feature Mixing & Smoothing (`smoothing_block`) - NO UPSAMPLING HERE!
        # Depthwise-separable smoothing block at Stride 4 resolution (`[H/4, W/4]`)
        # to eliminate checkerboard/aliasing artifacts after multi-scale addition.
        self.smoothing_block = nn.Sequential(
            # Depthwise 3x3 convolution: local spatial smoothing inside each channel independently
            nn.Conv2d(feature_dim, feature_dim, kernel_size=3, padding=1, groups=feature_dim, bias=False),
            nn.GroupNorm(group_norm_groups, feature_dim),
            nn.GELU(),
            # Pointwise 1x1 convolution: cross-channel mixing across all 128 channels
            nn.Conv2d(feature_dim, feature_dim, kernel_size=1, bias=False),
            nn.GroupNorm(group_norm_groups, feature_dim),
            nn.GELU()
        )

    def forward(self, features: List[torch.Tensor]) -> torch.Tensor:
        """
        Args:
            features: Multi-scale feature list [F_1, F_2, F_3] from backbone.
            
        Returns:
            visual_feats of shape [B, 128, H/4, W/4].
        """
        # Project each backbone stage to uniform `feature_dim` (128) channels.
        projected = [
            proj(feat) for proj, feat in zip(self.proj_blocks, features[:len(self.proj_blocks)])
        ]

        # The Upsampling Loop (`F.interpolate`)
        # Reference resolution at Stride 4 (e.g., 96 x 320 for 384 x 1280 input image)
        target_h, target_w = projected[0].shape[2:]

        fused = projected[0]
        for p in projected[1:]:
            # Bilinear interpolation stretches deeper stages (`p`) by 2x and 4x
            # up to uniform Stride 4 (`96 x 320`) so all scales can be added together:
            upsampled = F.interpolate(p, size=(target_h, target_w), mode="bilinear", align_corners=False)
            fused = fused + upsampled

        # Pass through depthwise-separable smoothing block
        visual_feats = self.smoothing_block(fused)  # shape: [B, 128, H/4, W/4]
        return visual_feats
