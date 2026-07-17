"""
VRAM & CUDA Memory Monitoring Utility
Optimized for NVIDIA GTX 1050 Ti (4GB VRAM) constraints.

Provides context managers, real-time VRAM tracking, peak profile logs,
and auto-batch-size recommendations to prevent Out-Of-Memory (OOM) crashes.
"""

import gc
import torch
import logging
from typing import Dict, Tuple, Optional

logger = logging.getLogger("MonoConvGRU3D.Memory")


def get_gpu_memory_info(device_id: int = 0) -> Dict[str, float]:
    """
    Returns current CUDA memory statistics in MegaBytes (MB).
    
    Args:
        device_id: CUDA device index (default 0).
        
    Returns:
        Dict with keys: total_mb, allocated_mb, reserved_mb, free_mb, peak_allocated_mb.
    """
    if not torch.cuda.is_available():
        return {
            "total_mb": 0.0,
            "allocated_mb": 0.0,
            "reserved_mb": 0.0,
            "free_mb": 0.0,
            "peak_allocated_mb": 0.0
        }
    
    props = torch.cuda.get_device_properties(device_id)
    total_mb = props.total_memory / (1024 ** 2)
    allocated_mb = torch.cuda.memory_allocated(device_id) / (1024 ** 2)
    reserved_mb = torch.cuda.memory_reserved(device_id) / (1024 ** 2)
    free_mb = total_mb - reserved_mb
    peak_allocated_mb = torch.cuda.max_memory_allocated(device_id) / (1024 ** 2)
    
    return {
        "total_mb": round(total_mb, 2),
        "allocated_mb": round(allocated_mb, 2),
        "reserved_mb": round(reserved_mb, 2),
        "free_mb": round(free_mb, 2),
        "peak_allocated_mb": round(peak_allocated_mb, 2)
    }


def print_vram_status(tag: str = "", device_id: int = 0) -> None:
    """
    Prints formatted real-time VRAM usage alongside 4GB GTX 1050 Ti headroom.
    """
    info = get_gpu_memory_info(device_id)
    if info["total_mb"] == 0.0:
        print(f"[{tag}] CUDA not available. Running on CPU.")
        return
    
    usage_pct = (info["allocated_mb"] / info["total_mb"]) * 100
    status_str = (
        f"[VRAM Status | {tag}] "
        f"Allocated: {info['allocated_mb']:.1f} MB | "
        f"Reserved: {info['reserved_mb']:.1f} MB | "
        f"Peak: {info['peak_allocated_mb']:.1f} MB | "
        f"Total: {info['total_mb']:.1f} MB ({usage_pct:.1f}% used)"
    )
    print(status_str)
    
    if info["allocated_mb"] > 3500:
        print("⚠️ [WARNING] VRAM allocation exceeds 3.5 GB! High risk of OOM on GTX 1050 Ti.")


def clear_gpu_memory() -> None:
    """
    Forces Python garbage collection and clears PyTorch CUDA memory cache.
    Call between validation epochs or after heavy operations.
    """
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


class VRAMTracker:
    """
    Context manager to track memory spikes across specific code blocks (e.g., forward/backward pass).
    
    Example:
        >>> with VRAMTracker("ConvGRU Forward Pass"):
        ...     out = convgru(features)
    """
    def __init__(self, tag: str = "Block", device_id: int = 0, warn_threshold_mb: float = 3500.0):
        self.tag = tag
        self.device_id = device_id
        self.warn_threshold_mb = warn_threshold_mb
        self.start_allocated_mb = 0.0
        self.end_allocated_mb = 0.0
        self.peak_allocated_mb = 0.0

    def __enter__(self):
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats(self.device_id)
            self.start_allocated_mb = torch.cuda.memory_allocated(self.device_id) / (1024 ** 2)
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        if torch.cuda.is_available():
            self.end_allocated_mb = torch.cuda.memory_allocated(self.device_id) / (1024 ** 2)
            self.peak_allocated_mb = torch.cuda.max_memory_allocated(self.device_id) / (1024 ** 2)
            delta_mb = self.end_allocated_mb - self.start_allocated_mb
            
            print(
                f"[VRAMTracker | {self.tag}] "
                f"Start: {self.start_allocated_mb:.1f} MB -> "
                f"End: {self.end_allocated_mb:.1f} MB (Delta: {delta_mb:+.1f} MB) | "
                f"Peak in block: {self.peak_allocated_mb:.1f} MB"
            )
            
            if self.peak_allocated_mb > self.warn_threshold_mb:
                print(
                    f"⚠️ [VRAM WARNING] Peak memory in '{self.tag}' reached {self.peak_allocated_mb:.1f} MB "
                    f"(>{self.warn_threshold_mb} MB threshold for 4GB VRAM)."
                )


def recommend_batch_size(current_batch_size: int, peak_allocated_mb: float, total_vram_mb: float = 4096.0) -> Tuple[int, str]:
    """
    Recommends adjusting micro-batch size based on measured peak VRAM during a test iteration.
    
    Args:
        current_batch_size: Current physical batch size B.
        peak_allocated_mb: Peak allocated memory in MB during forward+backward pass.
        total_vram_mb: Total GPU VRAM capacity in MB (default 4096.0 for GTX 1050 Ti).
        
    Returns:
        Tuple of (recommended_batch_size, explanation_message).
    """
    headroom_mb = total_vram_mb - peak_allocated_mb
    
    if peak_allocated_mb > (total_vram_mb * 0.92):  # > ~3750 MB
        new_bs = max(1, int(current_batch_size * 0.5))
        msg = f"Peak memory ({peak_allocated_mb:.1f} MB) is dangerously close to 4GB! Halving batch size from {current_batch_size} to {new_bs}."
        return new_bs, msg
    elif headroom_mb > 1800 and current_batch_size < 16:  # Lots of spare memory
        new_bs = current_batch_size + 2
        msg = f"Peak memory ({peak_allocated_mb:.1f} MB) leaves {headroom_mb:.1f} MB headroom. You can increase batch size from {current_batch_size} to {new_bs}."
        return new_bs, msg
    else:
        msg = f"Current batch size {current_batch_size} uses {peak_allocated_mb:.1f} MB (Optimal for 4GB VRAM)."
        return current_batch_size, msg
