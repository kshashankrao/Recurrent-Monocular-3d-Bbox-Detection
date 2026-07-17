"""
KITTI 3D Object Detection Dataset Loader

Reads image_2, calib, and label_2 files. Provides custom collate_fn to pad
variable object counts (up to max_objs=50) for batching across GPUs with 4GB VRAM.
"""

import os
import torch
import numpy as np
from torch.utils.data import Dataset
from typing import List, Dict, Any, Optional, Tuple


CLASS_MAP = {
    "Car": 0,
    "Pedestrian": 1,
    "Cyclist": 2
}


class KITTIDataset(Dataset):
    """
    KITTI Monocular 3D Object Detection Dataset.
    """
    def __init__(self,
                 root_dir: str,
                 split: str = "train",
                 transforms: Optional[Any] = None,
                 max_objs: int = 50):
        """
        Args:
            root_dir: Path containing 'image_2', 'calib', and 'label_2' folders.
            split: 'train', 'val', or 'all'. If split files exist, uses them; otherwise lists all.
            transforms: Callable transform (e.g., ResizeWithCalibration).
            max_objs: Maximum number of objects per image to pad/trunc for batching.
        """
        self.root_dir = root_dir
        self.split = split
        self.transforms = transforms
        self.max_objs = max_objs

        self.image_dir = os.path.join(root_dir, "image_2")
        self.calib_dir = os.path.join(root_dir, "calib")
        self.label_dir = os.path.join(root_dir, "label_2")

        self.sample_ids = self._load_sample_ids()

    def _load_sample_ids(self) -> List[str]:
        """Loads sample ID strings (e.g., '000000', '000001')."""
        if not os.path.exists(self.image_dir):
            return []

        # Find all .png images
        files = sorted(os.listdir(self.image_dir))
        ids = [os.path.splitext(f)[0] for f in files if f.endswith(".png") or f.endswith(".jpg")]
        return ids

    def __len__(self) -> int:
        return len(self.sample_ids)

    def _parse_calib(self, calib_path: str) -> torch.Tensor:
        """Parses KITTI calibration text file to extract 3x4 P2 projection matrix."""
        with open(calib_path, "r") as f:
            for line in f:
                if line.startswith("P2:") or line.startswith("P_rect_02:"):
                    parts = [float(x) for x in line.strip().split()[1:]]
                    P2 = torch.tensor(parts, dtype=torch.float32).reshape(3, 4)
                    return P2
        raise ValueError(f"Could not find P2 projection matrix in {calib_path}")

    def _parse_labels(self, label_path: str) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Parses KITTI label text file.
        
        Returns:
            boxes_2d: [N, 4] tensor of (xmin, ymin, xmax, ymax)
            boxes_3d: [N, 7] tensor of (X, Y, Z, h, w, l, ry)
            labels:   [N] long tensor of class indices (0: Car, 1: Pedestrian, 2: Cyclist)
            alphas:   [N] tensor of observation angles alpha
        """
        if not os.path.exists(label_path):
            return (torch.zeros((0, 4), dtype=torch.float32),
                    torch.zeros((0, 7), dtype=torch.float32),
                    torch.zeros((0,), dtype=torch.long),
                    torch.zeros((0,), dtype=torch.float32))

        boxes_2d_list, boxes_3d_list, labels_list, alphas_list = [], [], [], []

        with open(label_path, "r") as f:
            for line in f:
                parts = line.strip().split()
                if not parts:
                    continue
                cls_name = parts[0]
                if cls_name not in CLASS_MAP:
                    continue  # Ignore DontCare, Misc, Van, Truck unless added to CLASS_MAP

                alpha = float(parts[3])
                xmin, ymin, xmax, ymax = float(parts[4]), float(parts[5]), float(parts[6]), float(parts[7])
                h, w, l = float(parts[8]), float(parts[9]), float(parts[10])
                X, Y, Z = float(parts[11]), float(parts[12]), float(parts[13])
                ry = float(parts[14])

                boxes_2d_list.append([xmin, ymin, xmax, ymax])
                boxes_3d_list.append([X, Y, Z, h, w, l, ry])
                labels_list.append(CLASS_MAP[cls_name])
                alphas_list.append(alpha)

        if not boxes_2d_list:
            return (torch.zeros((0, 4), dtype=torch.float32),
                    torch.zeros((0, 7), dtype=torch.float32),
                    torch.zeros((0,), dtype=torch.long),
                    torch.zeros((0,), dtype=torch.float32))

        return (torch.tensor(boxes_2d_list, dtype=torch.float32),
                torch.tensor(boxes_3d_list, dtype=torch.float32),
                torch.tensor(labels_list, dtype=torch.long),
                torch.tensor(alphas_list, dtype=torch.float32))

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        sample_id = self.sample_ids[idx]

        img_path = os.path.join(self.image_dir, f"{sample_id}.png")
        if not os.path.exists(img_path):
            img_path = os.path.join(self.image_dir, f"{sample_id}.jpg")

        calib_path = os.path.join(self.calib_dir, f"{sample_id}.txt")
        label_path = os.path.join(self.label_dir, f"{sample_id}.txt")

        # Load image via OpenCV or PIL as [H, W, C] RGB numpy array
        import cv2
        img_bgr = cv2.imread(img_path)
        if img_bgr is None:
            # Fallback synthetic blank image if missing (or raise)
            img_rgb = np.zeros((375, 1242, 3), dtype=np.uint8)
        else:
            img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)

        calib_P2 = self._parse_calib(calib_path)
        boxes_2d, boxes_3d, labels, alphas = self._parse_labels(label_path)

        sample = {
            "image": img_rgb,           # numpy [H, W, 3] or tensor [3, H, W] after transforms
            "calib_P2": calib_P2,       # tensor [3, 4]
            "boxes_2d": boxes_2d,       # tensor [N, 4]
            "boxes_3d": boxes_3d,       # tensor [N, 7]
            "labels": labels,           # tensor [N]
            "alphas": alphas,           # tensor [N]
            "sample_id": sample_id
        }

        if self.transforms is not None:
            sample = self.transforms(sample)

        return sample

    @staticmethod
    def collate_fn(batch: List[Dict[str, Any]], max_objs: int = 50) -> Dict[str, torch.Tensor]:
        """
        Collates samples into batch tensors and pads variable object lists up to max_objs.
        
        Returns shape annotations:
            images:   [B, 3, H, W]
            calib_P2: [B, 3, 4]
            boxes_2d: [B, max_objs, 4]
            boxes_3d: [B, max_objs, 7]
            labels:   [B, max_objs]
            alphas:   [B, max_objs]
            mask:     [B, max_objs] binary mask (1 for real objects, 0 for padding)
            sample_ids: List[str] of length B
        """
        B = len(batch)
        images = torch.stack([b["image"] for b in batch], dim=0)          # [B, 3, H, W]
        calibs = torch.stack([b["calib_P2"] for b in batch], dim=0)       # [B, 3, 4]
        sample_ids = [b["sample_id"] for b in batch]

        boxes_2d_batch = torch.zeros((B, max_objs, 4), dtype=torch.float32)
        boxes_3d_batch = torch.zeros((B, max_objs, 7), dtype=torch.float32)
        labels_batch = torch.full((B, max_objs), -1, dtype=torch.long)
        alphas_batch = torch.zeros((B, max_objs), dtype=torch.float32)
        mask_batch = torch.zeros((B, max_objs), dtype=torch.float32)

        for i, b in enumerate(batch):
            num_objs = min(len(b["labels"]), max_objs)
            if num_objs > 0:
                boxes_2d_batch[i, :num_objs] = b["boxes_2d"][:num_objs]
                boxes_3d_batch[i, :num_objs] = b["boxes_3d"][:num_objs]
                labels_batch[i, :num_objs] = b["labels"][:num_objs]
                alphas_batch[i, :num_objs] = b["alphas"][:num_objs]
                mask_batch[i, :num_objs] = 1.0

        return {
            "images": images,
            "calib_P2": calibs,
            "boxes_2d": boxes_2d_batch,
            "boxes_3d": boxes_3d_batch,
            "labels": labels_batch,
            "alphas": alphas_batch,
            "mask": mask_batch,
            "sample_ids": sample_ids
        }
