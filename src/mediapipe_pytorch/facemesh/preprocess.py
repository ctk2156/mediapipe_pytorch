from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import cv2
import numpy as np


@dataclass
class FaceRect:
    xmin: float
    ymin: float
    xmax: float
    ymax: float
    score: float
    keypoints: np.ndarray | None = None  # shape: (K, 2), normalized [0, 1]


@dataclass
class Roi:
    center: Tuple[float, float]
    size: float
    rotation: float
    projective_src_to_dst: np.ndarray
    projective_dst_to_src: np.ndarray
    input_size: int


@dataclass
class DetectorInputMeta:
    image_size_hw: tuple[int, int]
    # (left, top, right, bottom) paddings normalized to detector tensor space.
    pad_ltrb: tuple[float, float, float, float]
    input_size: int


ROI_ROTATION_CORRECTION = 0.954


def compute_face_roi(
    face_rect: FaceRect,
    image_shape: tuple[int, int, int],
    scale_x: float = 1.5,
    scale_y: float = 1.5,
    input_size: int = 192,
) -> Roi:
    h, w = image_shape[:2]

    xmin = face_rect.xmin * w
    xmax = face_rect.xmax * w
    ymin = face_rect.ymin * h
    ymax = face_rect.ymax * h

    cx = 0.5 * (xmin + xmax)
    cy = 0.5 * (ymin + ymax)
    bw = max(1.0, xmax - xmin)
    bh = max(1.0, ymax - ymin)
    box_size = max(bw * scale_x, bh * scale_y)

    rotation = 0.0
    if face_rect.keypoints is not None and len(face_rect.keypoints) >= 2:
        left_eye = face_rect.keypoints[0] * np.array([w, h], dtype=np.float32)
        right_eye = face_rect.keypoints[1] * np.array([w, h], dtype=np.float32)
        dx = float(right_eye[0] - left_eye[0])
        dy = float(right_eye[1] - left_eye[1])
        if abs(dx) + abs(dy) > 1e-6:
            rotation = np.arctan2(dy, dx) * ROI_ROTATION_CORRECTION

    src_pts = _roi_corners((cx, cy), box_size, rotation)
    dst_max = float(max(1, input_size - 1))
    dst_pts = np.array([[0.0, 0.0], [dst_max, 0.0], [0.0, dst_max]], dtype=np.float32)
    affine_src_to_dst = cv2.getAffineTransform(src_pts, dst_pts)
    projective_src_to_dst = np.eye(3, dtype=np.float32)
    projective_src_to_dst[:2, :] = affine_src_to_dst
    projective_dst_to_src = np.linalg.inv(projective_src_to_dst).astype(np.float32)

    return Roi(
        center=(cx, cy),
        size=float(box_size),
        rotation=float(rotation),
        projective_src_to_dst=projective_src_to_dst.astype(np.float32),
        projective_dst_to_src=projective_dst_to_src,
        input_size=int(input_size),
    )


def warp_face_roi(image_bgr: np.ndarray, roi: Roi) -> np.ndarray:
    return cv2.warpPerspective(
        image_bgr,
        roi.projective_src_to_dst,
        (roi.input_size, roi.input_size),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    )


def to_landmark_input(
    face_crop_bgr: np.ndarray,
    mean: tuple[float, float, float] | np.ndarray = (0.0, 0.0, 0.0),
    std: tuple[float, float, float] | np.ndarray = (255.0, 255.0, 255.0),
) -> np.ndarray:
    rgb = cv2.cvtColor(face_crop_bgr, cv2.COLOR_BGR2RGB)
    rgb_f = rgb.astype(np.float32)
    mean_arr = np.asarray(mean, dtype=np.float32).reshape(1, 1, 3)
    std_arr = np.asarray(std, dtype=np.float32).reshape(1, 1, 3)
    inp = (rgb_f - mean_arr) / np.maximum(std_arr, 1e-6)
    return inp[None, ...]


def to_detector_input(
    image_bgr: np.ndarray,
    input_size: int = 128,
    mean: tuple[float, float, float] | np.ndarray = (127.5, 127.5, 127.5),
    std: tuple[float, float, float] | np.ndarray = (127.5, 127.5, 127.5),
) -> tuple[np.ndarray, DetectorInputMeta]:
    h, w = image_bgr.shape[:2]
    rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    scale = float(input_size) / float(max(w, h))
    tx = 0.5 * (input_size - w * scale)
    ty = 0.5 * (input_size - h * scale)
    mat = np.array(
        [
            [scale, 0.0, tx],
            [0.0, scale, ty],
        ],
        dtype=np.float32,
    )
    warped = cv2.warpAffine(
        rgb,
        mat,
        (input_size, input_size),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(0, 0, 0),
    )
    warped_f = warped.astype(np.float32)
    mean_arr = np.asarray(mean, dtype=np.float32).reshape(1, 1, 3)
    std_arr = np.asarray(std, dtype=np.float32).reshape(1, 1, 3)
    inp = (warped_f - mean_arr) / np.maximum(std_arr, 1e-6)

    pad_left = float(tx / input_size)
    pad_top = float(ty / input_size)
    content_w = float(w * scale / input_size)
    content_h = float(h * scale / input_size)
    pad_right = float(max(0.0, 1.0 - pad_left - content_w))
    pad_bottom = float(max(0.0, 1.0 - pad_top - content_h))

    meta = DetectorInputMeta(
        image_size_hw=(h, w),
        pad_ltrb=(pad_left, pad_top, pad_right, pad_bottom),
        input_size=int(input_size),
    )
    return inp[None, ...], meta


def _roi_corners(center: tuple[float, float], size: float, rotation: float) -> np.ndarray:
    cx, cy = center
    half = 0.5 * size

    p0 = np.array([-half, -half], dtype=np.float32)
    p1 = np.array([half, -half], dtype=np.float32)
    p2 = np.array([-half, half], dtype=np.float32)

    c = np.cos(rotation)
    s = np.sin(rotation)
    r = np.array([[c, -s], [s, c]], dtype=np.float32)

    q0 = r @ p0 + np.array([cx, cy], dtype=np.float32)
    q1 = r @ p1 + np.array([cx, cy], dtype=np.float32)
    q2 = r @ p2 + np.array([cx, cy], dtype=np.float32)

    return np.stack([q0, q1, q2], axis=0).astype(np.float32)
