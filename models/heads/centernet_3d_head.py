"""
CenterNet 3D Dense Prediction Heads (`CenterNet3DHead`)

Receives the refined multi-modal feature representation `H_out` [B, 128, H/4, W/4]
from `ConvGRUFusionModule` and projects it into 7 specialized dense prediction heads:
  1. `heatmap`     [B, num_classes, H/4, W/4]: Vehicle center point probability map (Car/Vehicle)
  2. `offset2d`    [B, 2,           H/4, W/4]: Sub-pixel 2D center offset (x_off, y_off) to recover downsampling loss
  3. `size2d`      [B, 2,           H/4, W/4]: 2D bounding box width and height in pixels (w_2d, h_2d)
  4. `depth`       [B, 2,           H/4, W/4]: Continuous metric distance d and uncertainty log-sigma
  5. `offset3d`    [B, 2,           H/4, W/4]: Projected 3D center offset on the 2D image plane (u_off, v_off)
  6. `size3d`      [B, 3,           H/4, W/4]: 3D physical bounding box dimensions in meters (length, height, width)
  7. `orientation` [B, 8,           H/4, W/4]: Multi-bin orientation encoding (2 bin classification logits + 4 sin/cos + 2 aux)

Memory Budget Engineering (4GB VRAM Optimization):
  - Each head consists of a lightweight 3x3 convolution (`128 -> 64` channels) with `GroupNorm(16)`
    followed by a 1x1 projection (`64 -> out_channels`).
  - Total parameter contribution for all 7 heads combined: ~0.53M parameters (~2.1 MB storage)!
  - Heatmap bias is strictly initialized to `b_0 = -4.595` (prior probability pi = 0.01) to ensure
    stable early training without gradient explosions.
"""

import math
import torch
import torch.nn as nn
from typing import Dict, Any, Tuple


def _make_prediction_head(in_channels: int = 128,
                          mid_channels: int = 64,
                          out_channels: int = 2,
                          group_norm_groups: int = 16,
                          prior_prob: float = None) -> nn.Sequential:
    """
    Constructs a memory-efficient dense prediction head block:
        Conv2d(3x3) -> GroupNorm -> GELU -> Conv2d(1x1)
        
    Args:
        in_channels: Input channels (`H_out` from ConvGRU, default 128)
        mid_channels: Intermediate channels before final projection (default 64)
        out_channels: Number of output prediction channels for this head
        group_norm_groups: Number of groups for GroupNorm (default 16)
        prior_prob: If specified (e.g. 0.01 for heatmap), initializes 1x1 bias to -log((1-pi)/pi)
    """
    head = nn.Sequential(
        # Spatial feature gathering inside local 3x3 window
        nn.Conv2d(in_channels, mid_channels, kernel_size=3, padding=1, bias=False),
        nn.GroupNorm(min(group_norm_groups, mid_channels), mid_channels),
        nn.GELU(),
        # Pointwise projection to final target channels
        nn.Conv2d(mid_channels, out_channels, kernel_size=1, bias=True)
    )

    # Initialize weights
    for m in head.modules():
        if isinstance(m, nn.Conv2d):
            if m.kernel_size == (1, 1) and prior_prob is not None:
                # Special prior bias initialization for focal loss heatmap stability
                # b_0 = -log((1 - pi) / pi)
                bias_val = -math.log((1.0 - prior_prob) / prior_prob)
                nn.init.constant_(m.bias, bias_val)
                nn.init.normal_(m.weight, std=0.001)
            elif m.kernel_size == (1, 1):
                nn.init.normal_(m.weight, std=0.001)
                nn.init.constant_(m.bias, 0.0)
            else:
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0.0)

    return head


class CenterNet3DHead(nn.Module):
    """
    7-branch CenterNet 3D detection heads optimized for monocular inference under 4GB VRAM.
    
    Input Shape:
        - H_out (from ConvGRUFusionModule): [B, 128, H/4, W/4]  (e.g., [B, 128, 96, 320])
        
    Output Shapes (Dictionary of predictions):
        - heatmap:     [B, num_classes=1, H/4, W/4] -> Sigmoid vehicle center point heatmap
        - offset2d:    [B, 2,             H/4, W/4] -> Sub-pixel (x_off, y_off)
        - size2d:      [B, 2,             H/4, W/4] -> 2D box width/height (w_2d, h_2d)
        - depth:       [B, 2,             H/4, W/4] -> Metric depth (mean d, uncertainty log-sigma)
        - offset3d:    [B, 2,             H/4, W/4] -> Projected 3D center offset (u_off, v_off)
        - size3d:      [B, 3,             H/4, W/4] -> 3D dimensions (length, height, width) in log/meters
        - orientation: [B, 8,             H/4, W/4] -> Multi-bin observation angle encoding
    """
    def __init__(self,
                 in_channels: int = 128,
                 mid_channels: int = 64,
                 num_classes: int = 1,
                 multibin_channels: int = 8,
                 group_norm_groups: int = 16):
        super().__init__()
        self.in_channels = in_channels
        self.mid_channels = mid_channels
        self.num_classes = num_classes

        # 1. Heatmap Head (`heatmap`): Predicts object center locations
        # Prior probability pi = 0.01 prevents massive false-positive gradients at initialization
        self.heatmap_head = _make_prediction_head(
            in_channels=in_channels,
            mid_channels=mid_channels,
            out_channels=num_classes,
            group_norm_groups=group_norm_groups,
            prior_prob=0.01
        )

        # 2. 2D Sub-pixel Center Offset Head (`offset2d`)
        # Recovers fine localization accuracy lost during 4x downsampling (values in [-0.5, 0.5])
        self.offset2d_head = _make_prediction_head(
            in_channels=in_channels,
            mid_channels=mid_channels,
            out_channels=2,
            group_norm_groups=group_norm_groups
        )

        # 3. 2D Bounding Box Dimensions Head (`size2d`)
        # Predicts pixel-space width and height of the 2D bounding box
        self.size2d_head = _make_prediction_head(
            in_channels=in_channels,
            mid_channels=mid_channels,
            out_channels=2,
            group_norm_groups=group_norm_groups
        )

        # 4. Continuous Metric Depth Head (`depth`)
        # Predicts 2 channels: [depth_mean, depth_log_uncertainty]
        # Using uncertainty formulation allows Laplacian/Gaussian attenuation during high-error regions
        self.depth_head = _make_prediction_head(
            in_channels=in_channels,
            mid_channels=mid_channels,
            out_channels=2,
            group_norm_groups=group_norm_groups
        )

        # 5. Projected 3D Center Offset Head (`offset3d`)
        # Predicts 2D image-plane offset of the true 3D bounding box center relative to the 2D box center
        self.offset3d_head = _make_prediction_head(
            in_channels=in_channels,
            mid_channels=mid_channels,
            out_channels=2,
            group_norm_groups=group_norm_groups
        )

        # 6. 3D Physical Dimensions Head (`size3d`)
        # Predicts physical 3D box size (length, height, width) in meters (or log-residuals relative to category means)
        self.size3d_head = _make_prediction_head(
            in_channels=in_channels,
            mid_channels=mid_channels,
            out_channels=3,
            group_norm_groups=group_norm_groups
        )

        # 7. Multi-Bin Orientation Head (`orientation`)
        # Predicts 8 channels: 2 bin classification logits + 4 sine/cosine offsets + 2 auxiliary uncertainty/weights
        self.orientation_head = _make_prediction_head(
            in_channels=in_channels,
            mid_channels=mid_channels,
            out_channels=multibin_channels,
            group_norm_groups=group_norm_groups
        )

    def forward(self, h_out: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        Args:
            h_out: Refined multi-modal feature representation [B, 128, H/4, W/4]
                   received directly from `ConvGRUFusionModule`.
                   
        Returns:
            Dictionary mapping each prediction task name to its dense tensor map.
        """
        # 1. Center heatmap logits (Sigmoid applied during inference or inside focal loss)
        heatmap = self.heatmap_head(h_out)          # [B, num_classes, H/4, W/4]

        # 2. 2D center sub-pixel offset
        offset2d = self.offset2d_head(h_out)        # [B, 2, H/4, W/4]

        # 3. 2D box size (width, height)
        size2d = self.size2d_head(h_out)            # [B, 2, H/4, W/4]

        # 4. Continuous metric depth (mean d and uncertainty)
        depth = self.depth_head(h_out)              # [B, 2, H/4, W/4]

        # 5. Projected 3D center offset
        offset3d = self.offset3d_head(h_out)        # [B, 2, H/4, W/4]

        # 6. 3D physical box dimensions (length, height, width)
        size3d = self.size3d_head(h_out)            # [B, 3, H/4, W/4]

        # 7. Multi-bin orientation encoding
        orientation = self.orientation_head(h_out)  # [B, 8, H/4, W/4]

        return {
            "heatmap": heatmap,
            "offset2d": offset2d,
            "size2d": size2d,
            "depth": depth,
            "offset3d": offset3d,
            "size3d": size3d,
            "orientation": orientation
        }
