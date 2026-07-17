"""
Recurrent ConvGRU Feature Refinement & Fusion Block (`ConvGRUFusionModule`)

Inspired by Metric3D v2, this module replaces memory-heavy spatial attention
transformers ($O(N^2)$ memory) with iterative local $3 \times 3$ ConvGRU refinement
steps ($O(N)$ memory). Fuses `visual_feats` ($F_v$) and `depth_feats` ($F_d$) across
$T$ iterations to diffuse 3D geometric depth sensitivity across the entire visual scene.
"""

import torch
import torch.nn as nn
from typing import Tuple, Optional


class ConvGRUFusionModule(nn.Module):
    """
    Iterative ConvGRU refinement fusing visual features and depth features.
    
    Input Shapes:
        - visual_feats (F_v): [B, feature_dim=128, H/4, W/4]
        - depth_feats  (F_d): [B, feature_dim=128, H/4, W/4]
            
    Output Shape:
        - H_out (refined representation): [B, feature_dim=128, H/4, W/4]
    """
    def __init__(self,
                 feature_dim: int = 128,
                 num_steps: int = 3,
                 group_norm_groups: int = 16):
        """
        Args:
            feature_dim: Feature channels (128).
            num_steps: Number of recurrent refinement iterations T (default 3).
            group_norm_groups: GroupNorm groups independent of micro-batch size.
        """
        super().__init__()
        self.feature_dim = feature_dim
        self.num_steps = num_steps

        # Input to ConvGRU is concat(F_v, F_d) -> 2 * feature_dim
        in_channels = feature_dim * 2

        # Update gate Z_t: W_z * X_t + U_z * H_{t-1}
        self.conv_wz = nn.Conv2d(in_channels, feature_dim, kernel_size=3, padding=1, bias=False)
        self.norm_wz = nn.GroupNorm(group_norm_groups, feature_dim)
        self.conv_uz = nn.Conv2d(feature_dim, feature_dim, kernel_size=3, padding=1, bias=False)
        self.norm_uz = nn.GroupNorm(group_norm_groups, feature_dim)

        # Reset gate R_t: W_r * X_t + U_r * H_{t-1}
        self.conv_wr = nn.Conv2d(in_channels, feature_dim, kernel_size=3, padding=1, bias=False)
        self.norm_wr = nn.GroupNorm(group_norm_groups, feature_dim)
        self.conv_ur = nn.Conv2d(feature_dim, feature_dim, kernel_size=3, padding=1, bias=False)
        self.norm_ur = nn.GroupNorm(group_norm_groups, feature_dim)

        # Candidate hidden state \tilde{H}_t: W_h * X_t + U_h * (R_t \odot H_{t-1})
        self.conv_wh = nn.Conv2d(in_channels, feature_dim, kernel_size=3, padding=1, bias=False)
        self.norm_wh = nn.GroupNorm(group_norm_groups, feature_dim)
        self.conv_uh = nn.Conv2d(feature_dim, feature_dim, kernel_size=3, padding=1, bias=False)
        self.norm_uh = nn.GroupNorm(group_norm_groups, feature_dim)

    def _step(self, x_t: torch.Tensor, h_prev: torch.Tensor) -> torch.Tensor:
        """Single ConvGRU cell iteration."""
        # 1. Update gate Z_t = sigmoid(W_z * X + U_z * H_{t-1})
        z_t = torch.sigmoid(self.norm_wz(self.conv_wz(x_t)) + self.norm_uz(self.conv_uz(h_prev)))

        # 2. Reset gate R_t = sigmoid(W_r * X + U_r * H_{t-1})
        r_t = torch.sigmoid(self.norm_wr(self.conv_wr(x_t)) + self.norm_ur(self.conv_ur(h_prev)))

        # 3. Candidate state \tilde{H}_t = tanh(W_h * X + U_h * (R_t \odot H_{t-1}))
        h_tilde = torch.tanh(
            self.norm_wh(self.conv_wh(x_t)) + self.norm_uh(self.conv_uh(r_t * h_prev))
        )

        # 4. State update: H_t = (1 - Z_t) \odot H_{t-1} + Z_t \odot \tilde{H}_t
        h_next = (1.0 - z_t) * h_prev + z_t * h_tilde
        return h_next

    def forward(self,
                visual_feats: torch.Tensor,
                depth_feats: torch.Tensor,
                initial_state: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Args:
            visual_feats: Visual features F_v of shape [B, 128, H/4, W/4].
            depth_feats:  Depth features F_d of shape [B, 128, H/4, W/4].
            initial_state: Optional initial hidden state H_0. If None, uses visual_feats.
            
        Returns:
            Refined multi-modal feature map H_out of shape [B, 128, H/4, W/4].
        """
        # Concatenate features along channel dimension [B, 256, H/4, W/4]
        x_t = torch.cat([visual_feats, depth_feats], dim=1)

        # Initialize hidden state with visual features (or zero/provided tensor)
        h_t = visual_feats if initial_state is None else initial_state

        # Iteratively refine across T steps
        for _ in range(self.num_steps):
            h_t = self._step(x_t, h_t)

        return h_t
