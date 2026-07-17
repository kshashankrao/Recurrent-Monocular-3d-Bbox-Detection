"""
3D Geometry and Camera Projection Operations
Optimized with PyTorch vectorized tensor math and explicit shape annotations.

Follows the standard KITTI camera coordinate frame conventions:
  +X: Right along image plane
  +Y: Down along image plane
  +Z: Forward (depth away from camera)
"""

import torch
from typing import Tuple
import torch.nn.functional as F


def project_to_image(points_3d: torch.Tensor, calib_P2: torch.Tensor) -> torch.Tensor:
    """
    Projects 3D points in camera coordinate frame (X, Y, Z) onto the 2D image plane (u, v)
    using the camera calibration matrix P2 (or intrinsic matrix K).
    
    Args:
        points_3d: Tensor of 3D points.
                   Shape: [B, N, 3] where B is batch size, N is number of points, 3 is (X, Y, Z).
        calib_P2:  Tensor of projection/calibration matrices.
                   Shape: [B, 3, 4] or [B, 3, 3].
                   
    Returns:
        points_2d: Tensor of 2D pixel coordinates (u, v) on the image plane.
                   Shape: [B, N, 2]
    """
    B, N, _ = points_3d.shape  # shape check: points_3d is [B, N, 3]
    
    # Convert 3D points to homogeneous coordinates [X, Y, Z, 1]
    # shape of ones: [B, N, 1]
    ones = torch.ones((B, N, 1), dtype=points_3d.dtype, device=points_3d.device)
    points_3d_homo = torch.cat([points_3d, ones], dim=-1)  # shape: [B, N, 4]
    
    # If calib_P2 is [B, 3, 3], pad it to [B, 3, 4] with zeros on the right
    if calib_P2.shape[-1] == 3:
        zeros = torch.zeros((B, 3, 1), dtype=calib_P2.dtype, device=calib_P2.device)
        calib_P2 = torch.cat([calib_P2, zeros], dim=-1)  # shape: [B, 3, 4]
        
    # Project: [B, N, 4] @ [B, 4, 3] -> [B, N, 3] (where [B, 4, 3] is calib_P2 transposed)
    # Result contains [u * Z, v * Z, Z]
    points_2d_homo = torch.matmul(points_3d_homo, calib_P2.transpose(1, 2))  # shape: [B, N, 3]
    
    # Avoid division by zero for points behind or exactly at the camera plane (Z <= 1e-5)
    depth = points_2d_homo[..., 2:3]  # shape: [B, N, 1]
    depth_clamped = torch.clamp(depth, min=1e-5)
    
    # Normalize by depth: u = (u * Z) / Z, v = (v * Z) / Z
    points_2d = points_2d_homo[..., 0:2] / depth_clamped  # shape: [B, N, 2]
    return points_2d


def unproject_to_3d(centers_2d: torch.Tensor, depths: torch.Tensor, calib_P2: torch.Tensor) -> torch.Tensor:
    """
    Inverse projection from 2D pixel coordinates (u, v) + predicted depth Z back to 3D camera space (X, Y, Z).
    
    Args:
        centers_2d: Tensor of 2D image center locations (u, v).
                    Shape: [B, N, 2]
        depths:     Tensor of predicted depths (Z).
                    Shape: [B, N, 1] or [B, N]
        calib_P2:   Tensor of projection/calibration matrices.
                    Shape: [B, 3, 4] or [B, 3, 3]
                    
    Returns:
        centers_3d: Tensor of unprojected 3D coordinates (X, Y, Z).
                    Shape: [B, N, 3]
    """
    if depths.dim() == 2:
        depths = depths.unsqueeze(-1)  # shape: [B, N, 1]
        
    # Extract focal lengths (f_x, f_y) and optical centers (c_x, c_y) from calibration matrix
    # calib_P2 shape: [B, 3, 4] or [B, 3, 3]
    f_x = calib_P2[:, 0, 0].unsqueeze(1).unsqueeze(2)  # shape: [B, 1, 1]
    f_y = calib_P2[:, 1, 1].unsqueeze(1).unsqueeze(2)  # shape: [B, 1, 1]
    c_x = calib_P2[:, 0, 2].unsqueeze(1).unsqueeze(2)  # shape: [B, 1, 1]
    c_y = calib_P2[:, 1, 2].unsqueeze(1).unsqueeze(2)  # shape: [B, 1, 1]
    
    u = centers_2d[..., 0:1]  # shape: [B, N, 1]
    v = centers_2d[..., 1:2]  # shape: [B, N, 1]
    
    # Unprojection formulas:
    # X = (u - c_x) * Z / f_x
    # Y = (v - c_y) * Z / f_y
    # Z = Z
    X = (u - c_x) * depths / f_x
    Y = (v - c_y) * depths / f_y
    Z = depths
    
    centers_3d = torch.cat([X, Y, Z], dim=-1)  # shape: [B, N, 3]
    return centers_3d


def compute_box_3d_corners(centers: torch.Tensor, dimensions: torch.Tensor, ry: torch.Tensor) -> torch.Tensor:
    """
    Computes the 8 corners of 3D bounding boxes in camera coordinate space given center, dimensions, and rotation.
    
    KITTI Convention:
        - Center (x, y, z) is the bottom-center of the object bounding box.
        - Dimensions (h, w, l) correspond to height (Y), width (X), length (Z).
        - ry is the rotation yaw around the camera Y-axis in radians [-pi, pi].
        
    Args:
        centers:    Tensor of 3D center coordinates (X, Y, Z).
                    Shape: [B, N, 3]
        dimensions: Tensor of 3D dimensions (h, w, l).
                    Shape: [B, N, 3]
        ry:         Tensor of yaw rotation angles in radians.
                    Shape: [B, N]
                    
    Returns:
        corners_3d: Tensor containing the 8 3D corners for each object.
                    Shape: [B, N, 8, 3]
    """
    B, N, _ = centers.shape
    
    h = dimensions[..., 0:1]  # height along Y
    w = dimensions[..., 1:2]  # width along X
    l = dimensions[..., 2:3]  # length along Z
    
    # Define the 8 corners in local object frame (before rotation & translation)
    # Since center is bottom-center in KITTI:
    #   X ranges in [-l/2, l/2] (length)
    #   Y ranges in [-h, 0]     (height extends upward into -Y because camera +Y is down)
    #   Z ranges in [-w/2, w/2] (width)
    # Note: In some formulations X is width (w) and Z is length (l). Here we strictly follow:
    #   x_corners: l/2, l/2, -l/2, -l/2, l/2, l/2, -l/2, -l/2
    #   y_corners: 0, 0, 0, 0, -h, -h, -h, -h
    #   z_corners: w/2, -w/2, -w/2, w/2, w/2, -w/2, -w/2, w/2
    x_corners = torch.cat([l/2, l/2, -l/2, -l/2, l/2, l/2, -l/2, -l/2], dim=-1)  # shape: [B, N, 8]
    y_corners = torch.cat([torch.zeros_like(h), torch.zeros_like(h), torch.zeros_like(h), torch.zeros_like(h),
                           -h, -h, -h, -h], dim=-1)                             # shape: [B, N, 8]
    z_corners = torch.cat([w/2, -w/2, -w/2, w/2, w/2, -w/2, -w/2, w/2], dim=-1)  # shape: [B, N, 8]
    
    # Stack local corners into shape: [B, N, 3, 8]
    local_corners = torch.stack([x_corners, y_corners, z_corners], dim=2)
    
    # Construct rotation matrix R_y around Y-axis for each object
    cos_ry = torch.cos(ry)  # shape: [B, N]
    sin_ry = torch.sin(ry)  # shape: [B, N]
    zeros = torch.zeros_like(ry)
    ones = torch.ones_like(ry)
    
    # R_y shape: [B, N, 3, 3]
    # R_y = [[cos_ry,  0, sin_ry],
    #        [0,       1, 0     ],
    #        [-sin_ry, 0, cos_ry]]
    row0 = torch.stack([cos_ry, zeros, sin_ry], dim=-1)
    row1 = torch.stack([zeros, ones, zeros], dim=-1)
    row2 = torch.stack([-sin_ry, zeros, cos_ry], dim=-1)
    R_y = torch.stack([row0, row1, row2], dim=2)  # shape: [B, N, 3, 3]
    
    # Rotate local corners: [B, N, 3, 3] @ [B, N, 3, 8] -> [B, N, 3, 8]
    rotated_corners = torch.matmul(R_y, local_corners)
    
    # Transpose to [B, N, 8, 3] and translate by center (X, Y, Z)
    corners_3d = rotated_corners.transpose(2, 3) + centers.unsqueeze(2)  # shape: [B, N, 8, 3]
    return corners_3d


def compute_alpha_from_ry(centers: torch.Tensor, ry: torch.Tensor) -> torch.Tensor:
    """
    https://greengnomie.wordpress.com/2025/02/28/3d-orientation/
    
    Computes observation angle alpha in [-pi, pi] from global yaw rotation ry and 3D center location.
    
    Equation:
        alpha = ry - arctan(X / Z)
        
    Args:
        centers: Tensor of 3D center coordinates (X, Y, Z). Shape: [B, N, 3]
        ry:      Tensor of global yaw angles. Shape: [B, N]
        
    Returns:
        alpha:   Tensor of observation angles. Shape: [B, N]
    """
    X = centers[..., 0]  # shape: [B, N]
    Z = centers[..., 2]  # shape: [B, N]
    
    alpha = ry - torch.atan2(X, Z)
    
    # Wrap alpha to [-pi, pi]
    alpha = (alpha + torch.pi) % (2 * torch.pi) - torch.pi
    return alpha


def compute_ry_from_alpha(centers: torch.Tensor, alpha: torch.Tensor) -> torch.Tensor:
    """
    https://greengnomie.wordpress.com/2025/02/28/3d-orientation/

    Computes global yaw rotation ry from observation angle alpha and 3D center location.
    
    Equation:
        ry = alpha + arctan(X / Z)
        
    Args:
        centers: Tensor of 3D center coordinates (X, Y, Z). Shape: [B, N, 3]
        alpha:   Tensor of observation angles. Shape: [B, N]
        
    Returns:
        ry:      Tensor of global yaw angles. Shape: [B, N]
    """
    X = centers[..., 0]
    Z = centers[..., 2]
    
    ry = alpha + torch.atan2(X, Z)
    
    # Wrap ry to [-pi, pi]
    ry = (ry + torch.pi) % (2 * torch.pi) - torch.pi
    return ry
