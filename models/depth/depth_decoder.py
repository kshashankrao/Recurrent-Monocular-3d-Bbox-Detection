r"""
Auxiliary Depth Feature Decoder Branch (`DepthFeatureDecoder`)

In strict encoder-decoder terminology:
  - Encoder (Backbone): Downsamples the image (`Stride 1 -> 4 -> 8 -> 16`).
  - Decoder / Neck: Upsamples deeper stages (`Stride 16 & 8 -> Stride 4`) and merges them.

Why does this branch run IN PARALLEL with `VisualFeaturePyramid` right after the shared backbone?
Because we want clean separation of concerns before fusion:
  1. `VisualFeaturePyramid` specializes in Semantic & Appearance cues (Car vs. Pedestrian, 2D edges).
  2. `DepthFeatureDecoder` specializes in 3D Geometric Distance cues (meters away from camera).
If either branch took the other's output directly before fusion, one signal would overpower the other.
By keeping them parallel and feeding both into `ConvGRU`, `ConvGRU` receives two independent,
highly specialized representations and recurrently diffuses them over T=3 steps!

Why do we predict at Stride 4 (`H/4, W/4`, or `96 x 320` for `384 x 1280` image)?
  1. Memory & Compute on 4GB VRAM (`GTX 1050 Ti`): Upsampling to Stride 1 (`384 x 1280`) increases spatial
     area by 16x ($4 \times 4 = 16$). A single `[4, 128, 384, 1280]` tensor consumes ~1 GB of VRAM alone!
     Operating at Stride 4 (`96 x 320`) cuts activation memory by 93.75%, keeping VRAM usage under ~62 MB.
  2. Sub-pixel Precision: CenterNet's 2D Offset Head (`Head_off2d`) predicts continuous sub-pixel
     remainders (`+0.25`), so multiplying back up by 4 recovers 100% full-resolution precision ($101.0, 250.0$)
     without losing a single fraction of a pixel!

Why `GroupNorm` over `BatchNorm`?
  - `BatchNorm2d` computes mean/variance across `(Batch, Height, Width)`. At small micro-batch size ($B \le 4$),
    sample variance across 4 images is extremely noisy (`BatchNorm degradation`), destabilizing training.
  - `GroupNorm(16, 128)` normalizes across 16 groups within EACH individual image ($B=1$) independently across
    its spatial dimensions. Accuracy and numerical stability are 100% identical regardless of batch size!
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Dict, Any, Tuple


class DepthFeatureDecoder(nn.Module):
    """
    Depth pyramid decoder branch with auxiliary depth supervision head.
    
    Input Shapes (from shared backbone pyramid):
        - F_1 (Stride 4):  [B, C1, H/4, W/4]   (e.g. C1=24 for MobileNetV3)
        - F_2 (Stride 8):  [B, C2, H/8, W/8]   (e.g. C2=40)
        - F_3 (Stride 16): [B, C3, H/16, W/16] (e.g. C3=112)
        
    Output Shapes:
        - depth_feats:   [B, feature_dim=128, H/4, W/4]
        - aux_depth_map: [B, 1, H/4, W/4]  (Physical distance in meters at Stride 4)
    """
    def __init__(self,
                 in_channels_list: List[int],
                 feature_dim: int = 128,
                 group_norm_groups: int = 16):
        """
        Args:
            in_channels_list: List of channel dimensions from backbone stages (e.g., [24, 40, 112]).
            feature_dim: Unified channel output dimension (default 128).
            group_norm_groups: Number of groups for GroupNorm (independent of micro-batch size).
        """
        super().__init__()
        self.in_channels_list = in_channels_list
        self.feature_dim = feature_dim

        # Projections to align each scale to `feature_dim` channels
        self.proj_blocks = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(in_c, feature_dim, kernel_size=1, bias=False),
                nn.GroupNorm(group_norm_groups, feature_dim),
                nn.GELU()
            )
            for in_c in in_channels_list
        ])

        # Depthwise-separable smoothing block to eliminate checkerboard/aliasing artifacts after upsampling
        self.smoothing_block = nn.Sequential(
            # Depthwise convolution
            nn.Conv2d(feature_dim, feature_dim, kernel_size=3, padding=1, groups=feature_dim, bias=False),
            nn.GroupNorm(group_norm_groups, feature_dim),
            nn.GELU(),
            # Pointwise convolution
            nn.Conv2d(feature_dim, feature_dim, kernel_size=1, bias=False),
            nn.GroupNorm(group_norm_groups, feature_dim),
            nn.GELU()
        )

        # Auxiliary coarse depth prediction head [B, 1, H/4, W/4]
        self.aux_depth_head = nn.Sequential(
            nn.Conv2d(feature_dim, feature_dim // 2, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(min(group_norm_groups, feature_dim // 2), feature_dim // 2),
            nn.GELU(),
            nn.Conv2d(feature_dim // 2, 1, kernel_size=1, bias=True)
        )

    def forward(self, features: List[torch.Tensor], return_full_res: bool = False) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            features: List of multi-scale tensors [F_1, F_2, F_3] from backbone.
                      - features[0] (Stride 4):  [B, 24,  H/4,  W/4]  (e.g., [B, 24,  96, 320])
                      - features[1] (Stride 8):  [B, 40,  H/8,  W/8]  (e.g., [B, 40,  48, 160])
                      - features[2] (Stride 16): [B, 112, H/16, W/16] (e.g., [B, 112, 24,  80])
            return_full_res: If True, bilinearly upscales `aux_depth_map` by 4x to return
                             a full-resolution depth map [B, 1, H, W] equaling the original image.
            
        Returns:
            Tuple of:
                - depth_feats:   Refined depth features of shape [B, 128, H/4, W/4] (e.g., [B, 128, 96, 320])
                - aux_depth_map: Coarse auxiliary depth map of shape [B, 1, H/4, W/4] (or [B, 1, H, W] if return_full_res=True).
        """
        # Channel Alignment (`proj_blocks`) -> Projects all stages to uniform `feature_dim` (128) channels
        # Shape transformations:
        #   projected[0] (Stride 4):  [B, 24,  96, 320] -> [B, 128, 96, 320]
        #   projected[1] (Stride 8):  [B, 40,  48, 160] -> [B, 128, 48, 160]
        #   projected[2] (Stride 16): [B, 112, 24,  80] -> [B, 128, 24,  80]
        projected = [
            proj(feat) for proj, feat in zip(self.proj_blocks, features[:len(self.proj_blocks)])]

        # Stride 4 reference resolution [H/4, W/4] (e.g., target_h=96, target_w=320)
        target_h, target_w = projected[0].shape[2:]

        # Upsampling & Summation (`F.interpolate`)
        # Start with Stride 4 projected map -> shape: [B, 128, H/4, W/4] (e.g., [B, 128, 96, 320])
        fused = projected[0]
        
        for p in projected[1:]:
            # When p is projected[1] ([B, 128, 48, 160]), upsampled -> shape: [B, 128, 96, 320] (2x stretch)
            # When p is projected[2] ([B, 128, 24,  80]), upsampled -> shape: [B, 128, 96, 320] (4x stretch)
            upsampled = F.interpolate(p, size=(target_h, target_w), mode="bilinear", align_corners=False)
            fused = fused + upsampled  # shape after each addition remains: [B, 128, 96, 320]

        # Pass through depthwise-separable smoothing block for checkerboard smoothing
        # Shape transition: [B, 128, H/4, W/4] -> [B, 128, H/4, W/4] (e.g., [B, 128, 96, 320])
        depth_feats = self.smoothing_block(fused)

        # Predict coarse auxiliary depth map at Stride 4 resolution
        # Shape transition: [B, 128, H/4, W/4] -> [B, 1, H/4, W/4] (e.g., [B, 1, 96, 320])
        aux_depth_map = self.aux_depth_head(depth_feats)

        # Optional: If full resolution matching original image is requested (e.g., for demo visualization)
        # Bilinear interpolation scales: [B, 1, H/4, W/4] -> [B, 1, H, W] (e.g., [B, 1, 96, 320] -> [B, 1, 384, 1280])
        if return_full_res:
            aux_depth_map = F.interpolate(aux_depth_map, scale_factor=4.0, mode="bilinear", align_corners=False)

        return depth_feats, aux_depth_map
