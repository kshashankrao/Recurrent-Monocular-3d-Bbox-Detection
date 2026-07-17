"""
Geometry-Preserving Augmentations and Transforms for Monocular 3D Detection

Any resizing, cropping, or flipping applied to RGB images MUST adjust the camera
projection matrix P2 and 3D bounding box coordinates (X, ry, alpha) accordingly.
"""

import torch
import numpy as np
import torch.nn.functional as F
from typing import Dict, Any, Tuple
import torchvision.transforms.functional as TF


class ResizeWithCalibration:
    """
    Resizes an image to target resolution [H_target, W_target] and transforms the
    camera projection matrix P2 and 2D bounding boxes to preserve 3D geometry alignment.
    """
    def __init__(self, target_size: Tuple[int, int] = (384, 1280)):
        """
        Args:
            target_size: Tuple of (height, width) in pixels.
        """
        self.target_h, self.target_w = target_size

    def __call__(self, sample: Dict[str, Any]) -> Dict[str, Any]:
        image = sample["image"]  # torch.Tensor [C, H_old, W_old] or PIL / numpy [H_old, W_old, C]
        calib_P2 = sample["calib_P2"].clone()  # shape: [3, 4]
        boxes_2d = sample["boxes_2d"].clone() if "boxes_2d" in sample else None  # shape: [N, 4]

        if isinstance(image, torch.Tensor):
            _, old_h, old_w = image.shape
            # Interpolate tensor image [C, H, W] -> [1, C, H, W] -> [1, C, H_target, W_target] -> [C, H_target, W_target]
            image_resized = F.interpolate(
                image.unsqueeze(0), size=(self.target_h, self.target_w), mode="bilinear", align_corners=False
            ).squeeze(0)
        else:
            # If numpy image [H, W, C]
            old_h, old_w = image.shape[:2]
            import cv2
            image_resized = cv2.resize(image, (self.target_w, self.target_h), interpolation=cv2.INTER_LINEAR)

        # Scale factors
        scale_x = self.target_w / float(old_w)
        scale_y = self.target_h / float(old_h)

        # Scale projection matrix P2:
        # P2 row 0 corresponds to u (x-axis): scale fx, cx, tx
        calib_P2[0, :] *= scale_x
        # P2 row 1 corresponds to v (y-axis): scale fy, cy, ty
        calib_P2[1, :] *= scale_y

        # Scale 2D bounding boxes if present
        if boxes_2d is not None and len(boxes_2d) > 0:
            boxes_2d[:, [0, 2]] *= scale_x  # xmin, xmax
            boxes_2d[:, [1, 3]] *= scale_y  # ymin, ymax

        sample["image"] = image_resized
        sample["calib_P2"] = calib_P2
        if boxes_2d is not None:
            sample["boxes_2d"] = boxes_2d
            
        sample["original_size"] = (old_h, old_w)
        sample["resized_size"] = (self.target_h, self.target_w)
        return sample


class RandomHorizontalFlipWithGeometry:
    """
    Random horizontal flip (50% prob) that correctly mirrors:
      - 2D image coordinates and bounding boxes
      - Camera calibration principal point cx
      - 3D box X coordinates (left/right mirror)
      - 3D global rotation ry and observation angle alpha
    """
    def __init__(self, p: float = 0.5):
        self.p = p

    def __call__(self, sample: Dict[str, Any]) -> Dict[str, Any]:
        if np.random.rand() > self.p:
            return sample  # No flip

        image = sample["image"]
        calib_P2 = sample["calib_P2"].clone()
        boxes_2d = sample["boxes_2d"].clone() if "boxes_2d" in sample else None
        boxes_3d = sample["boxes_3d"].clone() if "boxes_3d" in sample else None  # [N, 7]: (X, Y, Z, h, w, l, ry)
        alphas = sample["alphas"].clone() if "alphas" in sample else None        # [N]

        if isinstance(image, torch.Tensor):
            _, h, w = image.shape
            image_flipped = torch.flip(image, dims=[2])  # Flip width dimension
        else:
            h, w = image.shape[:2]
            import cv2
            image_flipped = cv2.flip(image, 1)

        # 1. Flip calibration matrix P2 principal point:
        # new_cx = W - 1 - old_cx, and translation tx = -tx if any horizontal shear/offset
        # Specifically: P2_new[0, 2] = w - 1 - P2[0, 2]
        calib_P2[0, 2] = (w - 1) - calib_P2[0, 2]
        calib_P2[0, 3] = -calib_P2[0, 3]

        # 2. Flip 2D bounding boxes: xmin' = w - 1 - xmax, xmax' = w - 1 - xmin
        if boxes_2d is not None and len(boxes_2d) > 0:
            old_xmin = boxes_2d[:, 0].clone()
            old_xmax = boxes_2d[:, 2].clone()
            boxes_2d[:, 0] = (w - 1) - old_xmax
            boxes_2d[:, 2] = (w - 1) - old_xmin

        # 3. Flip 3D bounding boxes: X -> -X, ry -> (-pi - ry) or (pi - ry)
        if boxes_3d is not None and len(boxes_3d) > 0:
            boxes_3d[:, 0] = -boxes_3d[:, 0]  # Flip X
            
            # Flip yaw rotation ry around Y axis
            ry = boxes_3d[:, 6]
            ry_flipped = torch.where(ry >= 0, np.pi - ry, -np.pi - ry)
            boxes_3d[:, 6] = ry_flipped

        # 4. Flip observation angle alpha: alpha -> -alpha (or wrapped if at pi)
        if alphas is not None and len(alphas) > 0:
            alphas = -alphas

        sample["image"] = image_flipped
        sample["calib_P2"] = calib_P2
        if boxes_2d is not None:
            sample["boxes_2d"] = boxes_2d
        if boxes_3d is not None:
            sample["boxes_3d"] = boxes_3d
        if alphas is not None:
            sample["alphas"] = alphas

        sample["flipped"] = True
        return sample


class ToTensorNormalized:
    """
    Converts numpy image or uint8 tensor to float32 tensor normalized to ImageNet mean/std.
    """
    def __init__(self,
                 mean: Tuple[float, float, float] = (0.485, 0.456, 0.406),
                 std: Tuple[float, float, float] = (0.229, 0.224, 0.225)):
        self.mean = torch.tensor(mean, dtype=torch.float32).view(3, 1, 1)
        self.std = torch.tensor(std, dtype=torch.float32).view(3, 1, 1)

    def __call__(self, sample: Dict[str, Any]) -> Dict[str, Any]:
        image = sample["image"]
        if not isinstance(image, torch.Tensor):
            # Convert numpy [H, W, C] in range [0, 255] to tensor [C, H, W] in range [0.0, 1.0]
            image = torch.from_numpy(image.transpose(2, 0, 1)).float() / 255.0
        elif image.dtype == torch.uint8:
            image = image.float() / 255.0

        # Normalize with ImageNet mean and std
        image = (image - self.mean.to(image.device)) / self.std.to(image.device)
        sample["image"] = image
        return sample
