"""Lens-distortion correction.

Correction requires camera intrinsics. They are obtained from a checkerboard
calibration of the capture device (``calibrate_from_checkerboards``) and stored
per device; the pipeline applies ``undistort`` only when intrinsics for the
capture device are configured. No blind / estimated correction is applied.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import yaml


@dataclass
class CameraIntrinsics:
    camera_matrix: np.ndarray       # 3x3
    dist_coeffs: np.ndarray         # k1,k2,p1,p2[,k3]
    image_size: tuple[int, int]     # (w, h) the calibration was done at

    def scaled_to(self, w: int, h: int) -> "CameraIntrinsics":
        sx, sy = w / self.image_size[0], h / self.image_size[1]
        K = self.camera_matrix.copy()
        K[0, 0] *= sx; K[0, 2] *= sx; K[1, 1] *= sy; K[1, 2] *= sy
        return CameraIntrinsics(K, self.dist_coeffs.copy(), (w, h))

    def save(self, path: str | Path) -> None:
        with open(path, "w") as fh:
            yaml.safe_dump({"camera_matrix": self.camera_matrix.tolist(),
                            "dist_coeffs": self.dist_coeffs.ravel().tolist(),
                            "image_size": list(self.image_size)}, fh)

    @classmethod
    def load(cls, path: str | Path) -> "CameraIntrinsics":
        with open(path) as fh:
            d = yaml.safe_load(fh)
        return cls(np.array(d["camera_matrix"], np.float64), np.array(d["dist_coeffs"], np.float64),
                   tuple(d["image_size"]))


def undistort(img: np.ndarray, intr: CameraIntrinsics) -> np.ndarray:
    h, w = img.shape[:2]
    if (w, h) != tuple(intr.image_size):
        intr = intr.scaled_to(w, h)
    return cv2.undistort(img, intr.camera_matrix, intr.dist_coeffs)


def calibrate_from_checkerboards(images: list[np.ndarray], pattern: tuple[int, int],
                                 square_size: float = 1.0) -> tuple[CameraIntrinsics, float]:
    """Standard OpenCV calibration. Returns intrinsics and RMS reprojection error (px)."""
    objp = np.zeros((pattern[0] * pattern[1], 3), np.float32)
    objp[:, :2] = np.mgrid[0:pattern[0], 0:pattern[1]].T.reshape(-1, 2) * square_size
    obj_pts, img_pts, size = [], [], None
    for img in images:
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        size = gray.shape[::-1]
        ok, corners = cv2.findChessboardCorners(gray, pattern)
        if ok:
            corners = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1),
                                       (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 1e-3))
            obj_pts.append(objp); img_pts.append(corners)
    if len(obj_pts) < 3:
        raise ValueError(f"need >=3 boards with detected corners, got {len(obj_pts)}")
    rms, K, dist, _, _ = cv2.calibrateCamera(obj_pts, img_pts, size, None, None)
    return CameraIntrinsics(K, dist.ravel(), tuple(size)), float(rms)
