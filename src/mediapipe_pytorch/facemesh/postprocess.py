from __future__ import annotations

import cv2
import numpy as np

from .preprocess import Roi


def decode_landmarks_from_outputs(outputs: list[np.ndarray], prefer_478: bool = False) -> np.ndarray:
    flat_candidates: list[np.ndarray] = []

    for out in outputs:
        arr = np.asarray(out)
        if arr.size in (1404, 1434):
            flat_candidates.append(arr.reshape(-1))
            continue

        if arr.ndim >= 2:
            last = arr.reshape(arr.shape[0], -1)
            for row in last:
                if row.size in (1404, 1434):
                    flat_candidates.append(row)

    if not flat_candidates:
        raise RuntimeError("Unable to find landmark tensor of length 1404 or 1434 in model outputs")

    if prefer_478:
        flat_candidates.sort(key=lambda x: x.size, reverse=True)
    else:
        flat_candidates.sort(key=lambda x: abs(x.size - 1404))

    flat = flat_candidates[0]
    num_points = flat.size // 3
    return flat.reshape(num_points, 3).astype(np.float32)


def project_landmarks_to_image(landmarks: np.ndarray, roi: Roi) -> np.ndarray:
    if landmarks.shape[1] != 3:
        raise ValueError("landmarks should have shape [N, 3]")

    pts = landmarks.copy().astype(np.float32)
    # MediaPipe landmark ONNX may emit either normalized coordinates [0,1]
    # or ROI pixel coordinates [0,input_size]. Detect this from numeric range.
    is_normalized = float(np.max(np.abs(pts[:, :2]))) <= 2.0
    xy_scale = float(roi.input_size) if is_normalized else 1.0
    pts[:, 0] = pts[:, 0] * xy_scale
    pts[:, 1] = pts[:, 1] * xy_scale

    mapped = cv2.perspectiveTransform(pts[:, :2].reshape(-1, 1, 2), roi.projective_dst_to_src).reshape(-1, 2)

    out = np.zeros_like(pts)
    out[:, 0] = mapped[:, 0]
    out[:, 1] = mapped[:, 1]

    edge = np.array([[[0.0, 0.0]], [[float(roi.input_size), 0.0]]], dtype=np.float32)
    edge_mapped = cv2.perspectiveTransform(edge, roi.projective_dst_to_src).reshape(2, 2)
    px_per_dst = float(np.linalg.norm(edge_mapped[1] - edge_mapped[0]) / max(1e-6, float(roi.input_size)))
    z_base = pts[:, 2] * (float(roi.input_size) if is_normalized else 1.0)
    out[:, 2] = z_base * px_per_dst
    return out


def compute_pixel_error_metrics(pred_xy: np.ndarray, ref_xy: np.ndarray) -> dict[str, float]:
    if pred_xy.shape != ref_xy.shape:
        raise ValueError(f"shape mismatch: {pred_xy.shape} vs {ref_xy.shape}")

    d = np.linalg.norm(pred_xy - ref_xy, axis=1)
    return {
        "mean": float(np.mean(d)),
        "median": float(np.median(d)),
        "p95": float(np.percentile(d, 95)),
        "max": float(np.max(d)),
    }
