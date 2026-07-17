"""
Multi-Scale Shared Feature Extractor Wrapper (`TimmBackboneWrapper`)

Wraps lightweight timm vision backbones (`mobilenetv3_large_100`, `resnet18`) and
extracts intermediate pyramid features across strides 4, 8, 16, and 32.
Enables Gradient Checkpointing (`use_checkpointing=True`) to reduce activation VRAM by ~50%.
"""

import timm
import torch
import torch.nn as nn
from typing import List, Dict, Any, Optional


class TimmBackboneWrapper(nn.Module):
    """
    Shared visual/depth feature extractor backbone using `timm`.
    
    Output Shape Example for input [B, 3, 384, 1280] with `mobilenetv3_large_100`:
        - Stride 4  (F_1): [B, 24, 96, 320]
        - Stride 8  (F_2): [B, 40, 48, 160]
        - Stride 16 (F_3): [B, 112, 24, 80]
        - Stride 32 (F_4): [B, 160, 12, 40]
    """
    def __init__(self,
                 model_name: str = "mobilenetv3_large_100",
                 pretrained: bool = True,
                 out_indices: List[int] = [1, 2, 3, 4],
                 use_checkpointing: bool = True):
        """
        Args:
            model_name: Name of timm backbone architecture.
            pretrained: Whether to load ImageNet pre-trained weights.
            out_indices: Indices of feature stages to output (typically strides 4, 8, 16, 32).
            use_checkpointing: Enable gradient checkpointing for VRAM optimization on 4GB GPUs.
        """
        super().__init__()
        self.model_name = model_name
        self.out_indices = out_indices
        self.use_checkpointing = use_checkpointing

        # Create feature extractor using timm
        self.model = timm.create_model(
            model_name,
            pretrained=pretrained,
            features_only=True,
            out_indices=out_indices
        )
        
        # Extract exact channel dimensions for each requested pyramid level
        self._out_channels = self.model.feature_info.channels()

        # Enable gradient checkpointing if supported by timm or PyTorch module
        if self.use_checkpointing:
            self._enable_gradient_checkpointing()

    def _enable_gradient_checkpointing(self) -> None:
        """Enables activation memory checkpointing inside backbone modules."""
        if hasattr(self.model, "set_grad_checkpointing"):
            self.model.set_grad_checkpointing(True)
        else:
            # Fallback manual checkpoint config for standard timm stages
            for m in self.model.modules():
                if hasattr(m, "grad_checkpointing"):
                    m.grad_checkpointing = True

    @property
    def out_channels(self) -> List[int]:
        """Returns list of channel counts corresponding to each extracted pyramid stride."""
        return self._out_channels

    def forward(self, x: torch.Tensor) -> List[torch.Tensor]:
        """
        Args:
            x: Input RGB image tensor of shape [B, 3, H, W] normalized to ImageNet stats.
            
        Returns:
            List of feature map tensors [F_1, F_2, F_3, F_4] at strides [4, 8, 16, 32].
        """
        features = self.model(x)
        return features
