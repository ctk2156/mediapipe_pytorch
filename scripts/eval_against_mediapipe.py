#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import shutil
import sys
import zipfile
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from mediapipe_pytorch.facemesh import FaceMeshPipeline  # noqa: E402
from mediapipe_pytorch.facemesh.postprocess import compute_pixel_error_metrics  # noqa: E402
from mediapipe_pytorch.facemesh.preprocess import to_detector_input  # noqa: E402

# 468-point topology subsets for visualization.
FACE_OVAL = [10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365, 379, 378, 400, 377, 152, 148, 176, 149, 150, 136, 172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109]
LEFT_EYE = [33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246]
RIGHT_EYE = [263, 249, 390, 373, 374, 380, 381, 382, 362, 398, 384, 385, 386, 387, 388, 466]
LEFT_BROW = [70, 63, 105, 66, 107, 55, 65, 52, 53, 46]
RIGHT_BROW = [300, 293, 334, 296, 336, 285, 295, 282, 283, 276]
UPPER_LIP_OUTER = [61, 185, 40, 39, 37, 0, 267, 269, 270, 409, 291]
LOWER_LIP_OUTER = [61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291]
UPPER_LIP_INNER = [78, 191, 80, 81, 82, 13, 312, 311, 310, 415, 308]
LOWER_LIP_INNER = [78, 95, 88, 178, 87, 14, 317, 402, 318, 324, 308]
NOSE_BRIDGE = [168, 197, 195, 5, 4, 1, 19, 94, 2]
NOSE_LEFT = [168, 193, 122, 196, 3, 51, 45, 220, 115, 48]
NOSE_RIGHT = [168, 417, 351, 419, 456, 363, 275, 440, 344, 278]
NOSE_BOTTOM = [98, 97, 2, 326, 327]


@dataclass
class RowVisualData:
    label: str
    image_bgr: np.ndarray
    landmarks: np.ndarray
    bbox_xyxy: tuple[int, int, int, int]
    det_keypoints_xy: np.ndarray


@dataclass
class NativeBaselineResult:
    landmarks: np.ndarray
    label: str
    detector_bbox_xyxy: tuple[int, int, int, int] | None = None
    detector_keypoints_xy: np.ndarray | None = None


def run_native_mediapipe(image_bgr: np.ndarray, task_model: Path, min_conf: float) -> NativeBaselineResult:
    try:
        import mediapipe as mp
        from mediapipe.tasks import python as mp_python
        from mediapipe.tasks.python import vision
    except Exception as e:
        raise RuntimeError("mediapipe is required for native baseline. Please install it first.") from e

    if not task_model.exists():
        raise FileNotFoundError(
            f"Missing FaceLandmarker task model: {task_model}. "
            "Run scripts/download_mediapipe_models.py first."
        )
    detector_model = _ensure_face_detector_model_from_task(task_model)

    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=image_rgb)

    lm_options = vision.FaceLandmarkerOptions(
        base_options=mp_python.BaseOptions(
            model_asset_path=str(task_model),
            delegate=mp_python.BaseOptions.Delegate.CPU,
        ),
        running_mode=vision.RunningMode.IMAGE,
        num_faces=1,
        min_face_detection_confidence=min_conf,
        min_face_presence_confidence=min_conf,
        min_tracking_confidence=min_conf,
    )
    det_options = vision.FaceDetectorOptions(
        base_options=mp_python.BaseOptions(
            model_asset_path=str(detector_model),
            delegate=mp_python.BaseOptions.Delegate.CPU,
        ),
        running_mode=vision.RunningMode.IMAGE,
        min_detection_confidence=min_conf,
    )

    with vision.FaceLandmarker.create_from_options(lm_options) as landmarker:
        lm_result = landmarker.detect(mp_image)
    if not lm_result.face_landmarks:
        raise RuntimeError("Native MediaPipe FaceLandmarker found no face")

    h, w = image_bgr.shape[:2]
    lms = lm_result.face_landmarks[0]
    pts = np.zeros((len(lms), 3), dtype=np.float32)
    for i, lm in enumerate(lms):
        pts[i, 0] = lm.x * w
        pts[i, 1] = lm.y * h
        pts[i, 2] = lm.z * w

    det_bbox = None
    det_kps = None
    with vision.FaceDetector.create_from_options(det_options) as detector:
        det_result = detector.detect(mp_image)
    if det_result.detections:
        d = det_result.detections[0]
        bb = d.bounding_box
        x1 = int(np.clip(bb.origin_x, 0, w - 1))
        y1 = int(np.clip(bb.origin_y, 0, h - 1))
        x2 = int(np.clip(bb.origin_x + bb.width, 0, w - 1))
        y2 = int(np.clip(bb.origin_y + bb.height, 0, h - 1))
        det_bbox = (x1, y1, x2, y2)
        if d.keypoints:
            det_kps = np.asarray([[kp.x * w, kp.y * h] for kp in d.keypoints], dtype=np.float32)

    return NativeBaselineResult(
        landmarks=pts,
        label="Native (mediapipe latest task api)",
        detector_bbox_xyxy=det_bbox,
        detector_keypoints_xy=det_kps,
    )


def _ensure_face_detector_model_from_task(task_model: Path) -> Path:
    out_model = task_model.parent / "face_detector.from_face_landmarker.tflite"
    if out_model.exists() and out_model.stat().st_size > 0:
        return out_model

    with zipfile.ZipFile(task_model, "r") as zf:
        try:
            data = zf.read("face_detector.tflite")
        except KeyError as e:
            raise RuntimeError(f"face_detector.tflite not found in task bundle: {task_model}") from e
    out_model.write_bytes(data)
    return out_model


def _bbox_from_landmarks(landmarks_xy: np.ndarray, image_shape: tuple[int, int, int], margin: float = 0.05) -> tuple[int, int, int, int]:
    h, w = image_shape[:2]
    xmin = float(np.min(landmarks_xy[:, 0]))
    ymin = float(np.min(landmarks_xy[:, 1]))
    xmax = float(np.max(landmarks_xy[:, 0]))
    ymax = float(np.max(landmarks_xy[:, 1]))

    bw = xmax - xmin
    bh = ymax - ymin
    xmin -= bw * margin
    xmax += bw * margin
    ymin -= bh * margin
    ymax += bh * margin

    x1 = int(np.clip(round(xmin), 0, w - 1))
    y1 = int(np.clip(round(ymin), 0, h - 1))
    x2 = int(np.clip(round(xmax), 0, w - 1))
    y2 = int(np.clip(round(ymax), 0, h - 1))
    return x1, y1, x2, y2


def _detector_proxy_keypoints(landmarks: np.ndarray) -> np.ndarray:
    # Approximate detector keypoints from landmarks for native tasks API,
    # which does not expose detector keypoints directly.
    left_eye = np.mean(landmarks[[33, 133], :2], axis=0)
    right_eye = np.mean(landmarks[[263, 362], :2], axis=0)
    nose_tip = landmarks[1, :2]
    mouth_center = np.mean(landmarks[[13, 14], :2], axis=0)
    left_tragion = landmarks[234, :2]
    right_tragion = landmarks[454, :2]
    return np.stack([left_eye, right_eye, nose_tip, mouth_center, left_tragion, right_tragion], axis=0).astype(np.float32)


def _catmull_rom_spline(points_xy: np.ndarray, closed: bool, samples_per_segment: int = 20) -> np.ndarray:
    pts = points_xy.astype(np.float32)
    n = len(pts)
    if n < 2:
        return pts

    out: list[np.ndarray] = []
    if closed:
        p = np.vstack([pts[-1], pts, pts[0], pts[1]])
        start = 1
        segments = n
    else:
        p = np.vstack([pts[0], pts, pts[-1]])
        start = 1
        segments = n - 1

    for i in range(start, start + segments):
        p0, p1, p2, p3 = p[i - 1], p[i], p[i + 1], p[i + 2]
        ts = np.linspace(0.0, 1.0, samples_per_segment, endpoint=False, dtype=np.float32)
        t2 = ts * ts
        t3 = t2 * ts
        for t, tt2, tt3 in zip(ts, t2, t3):
            v = 0.5 * (
                (2.0 * p1)
                + (-p0 + p2) * t
                + (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3) * tt2
                + (-p0 + 3.0 * p1 - 3.0 * p2 + p3) * tt3
            )
            out.append(v)

    out.append(pts[0] if closed else pts[-1])
    return np.asarray(out, dtype=np.float32)


def _draw_smooth_polyline(img: np.ndarray, points_xy: np.ndarray, color: tuple[int, int, int], closed: bool, thickness: int = 2) -> None:
    if len(points_xy) < 2:
        return
    smooth = _catmull_rom_spline(points_xy, closed=closed, samples_per_segment=16)
    poly = np.round(smooth).astype(np.int32).reshape(-1, 1, 2)
    cv2.polylines(img, [poly], isClosed=closed, color=color, thickness=thickness, lineType=cv2.LINE_AA)


def _draw_feature_connections(image_bgr: np.ndarray, landmarks_468: np.ndarray) -> np.ndarray:
    out = image_bgr.copy()
    feature_specs = [
        (FACE_OVAL, (255, 120, 0), True),
        (LEFT_BROW, (255, 200, 0), False),
        (RIGHT_BROW, (255, 200, 0), False),
        (LEFT_EYE, (0, 255, 255), True),
        (RIGHT_EYE, (0, 255, 255), True),
        (UPPER_LIP_OUTER, (0, 220, 0), False),
        (LOWER_LIP_OUTER, (0, 220, 0), False),
        (UPPER_LIP_INNER, (80, 255, 80), False),
        (LOWER_LIP_INNER, (80, 255, 80), False),
        (NOSE_BRIDGE, (0, 140, 255), False),
        (NOSE_LEFT, (0, 140, 255), False),
        (NOSE_RIGHT, (0, 140, 255), False),
        (NOSE_BOTTOM, (0, 180, 255), False),
    ]

    n = landmarks_468.shape[0]
    for idxs, color, closed in feature_specs:
        valid = [i for i in idxs if i < n]
        if len(valid) < 2:
            continue
        pts = landmarks_468[valid, :2]
        _draw_smooth_polyline(out, pts, color=color, closed=closed, thickness=2)

    return out


def _draw_detector_panel(image_bgr: np.ndarray, bbox_xyxy: tuple[int, int, int, int], det_keypoints_xy: np.ndarray) -> np.ndarray:
    out = image_bgr.copy()
    x1, y1, x2, y2 = bbox_xyxy
    cv2.rectangle(out, (x1, y1), (x2, y2), (0, 220, 0), 2, lineType=cv2.LINE_AA)
    for i, (x, y) in enumerate(det_keypoints_xy):
        p = (int(round(x)), int(round(y)))
        cv2.circle(out, p, 3, (0, 0, 255), -1, lineType=cv2.LINE_AA)
        cv2.circle(out, p, 6, (255, 255, 255), 1, lineType=cv2.LINE_AA)
        cv2.putText(out, str(i), (p[0] + 4, p[1] - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
    return out


def _draw_all_landmarks(image_bgr: np.ndarray, landmarks: np.ndarray) -> np.ndarray:
    out = image_bgr.copy()
    for x, y, _ in landmarks:
        cv2.circle(out, (int(round(x)), int(round(y))), 1, (0, 255, 0), -1, lineType=cv2.LINE_AA)
    return out


def _compose_1x3(row_data: RowVisualData) -> np.ndarray:
    lm_468 = row_data.landmarks[:468]
    left = _draw_detector_panel(row_data.image_bgr.copy(), row_data.bbox_xyxy, row_data.det_keypoints_xy)
    middle = _draw_all_landmarks(row_data.image_bgr.copy(), row_data.landmarks)
    right = _draw_feature_connections(row_data.image_bgr.copy(), lm_468)

    for panel, title in zip([left, middle, right], ["Detector Box + KPs", "All Landmarks", "Smoothed Facial Curves"]):
        cv2.putText(panel, f"{row_data.label} | {title}", (18, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.putText(panel, f"{row_data.label} | {title}", (18, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (20, 20, 20), 1, cv2.LINE_AA)

    return cv2.hconcat([left, middle, right])


def _build_row_data_native(image_bgr: np.ndarray, native: NativeBaselineResult) -> RowVisualData:
    landmarks = native.landmarks
    bbox = native.detector_bbox_xyxy if native.detector_bbox_xyxy is not None else _bbox_from_landmarks(landmarks[:, :2], image_bgr.shape, margin=0.03)
    kps = native.detector_keypoints_xy if native.detector_keypoints_xy is not None else _detector_proxy_keypoints(landmarks)
    return RowVisualData(
        label=native.label,
        image_bgr=image_bgr,
        landmarks=landmarks,
        bbox_xyxy=bbox,
        det_keypoints_xy=kps,
    )


def _build_row_data_ported(image_bgr: np.ndarray, pipeline: FaceMeshPipeline, ported_result) -> RowVisualData:
    h, w = image_bgr.shape[:2]
    lm = ported_result.landmarks_478 if ported_result.landmarks_478 is not None else ported_result.landmarks_468

    fxmin = float(ported_result.face_rect.get("xmin", 0.0))
    fymin = float(ported_result.face_rect.get("ymin", 0.0))
    fxmax = float(ported_result.face_rect.get("xmax", 1.0))
    fymax = float(ported_result.face_rect.get("ymax", 1.0))
    bbox = (
        int(np.clip(round(fxmin * w), 0, w - 1)),
        int(np.clip(round(fymin * h), 0, h - 1)),
        int(np.clip(round(fxmax * w), 0, w - 1)),
        int(np.clip(round(fymax * h), 0, h - 1)),
    )

    det_kps = None
    det_inp, det_meta = to_detector_input(
        image_bgr,
        input_size=pipeline.models.detector_input_size,
        mean=pipeline.models.detector_mean,
        std=pipeline.models.detector_std,
    )
    det = pipeline.models.infer_face_detector(
        det_inp,
        score_thresh=pipeline.min_detection_confidence,
        detector_meta=det_meta,
    )
    if det is None or det.keypoints is None:
        raise RuntimeError("Ported detector failed to provide 6 keypoints for visualization.")
    det_kps = det.keypoints.astype(np.float32).copy()
    det_kps[:, 0] *= w
    det_kps[:, 1] *= h

    return RowVisualData(
        label="Ported",
        image_bgr=image_bgr,
        landmarks=lm,
        bbox_xyxy=bbox,
        det_keypoints_xy=det_kps,
    )


def _evaluate_single(
    image_path: Path,
    pipeline: FaceMeshPipeline,
    task_model: Path,
    out_dir: Path,
    mean_thresh: float,
    p95_thresh: float,
    native_min_conf: float,
) -> dict:
    image = cv2.imread(str(image_path))
    if image is None:
        raise FileNotFoundError(f"Failed to read image: {image_path}")

    native = run_native_mediapipe(image, task_model=task_model, min_conf=native_min_conf)
    native_landmarks = native.landmarks
    ported_result = pipeline.run(image)
    if ported_result is None:
        raise RuntimeError(f"Ported FaceMesh found no face: {image_path}")

    ported_478 = ported_result.landmarks_478
    ported_468 = ported_result.landmarks_468
    native_468 = native_landmarks[:468]

    n468 = min(len(native_468), len(ported_468))
    metrics_468 = compute_pixel_error_metrics(ported_468[:n468, :2], native_468[:n468, :2])

    metrics_478 = None
    if ported_478 is not None and len(ported_478) >= 478 and len(native_landmarks) >= 478:
        metrics_478 = compute_pixel_error_metrics(ported_478[:478, :2], native_landmarks[:478, :2])

    gating = metrics_478 if metrics_478 is not None else metrics_468
    passed = gating["mean"] <= mean_thresh and gating["p95"] <= p95_thresh

    native_row = _build_row_data_native(image, native)
    ported_row = _build_row_data_ported(image, pipeline, ported_result)
    comp_native = _compose_1x3(native_row)
    comp_ported = _compose_1x3(ported_row)
    comp_2x3 = cv2.vconcat([comp_native, comp_ported])

    stem = image_path.stem
    comp_path = out_dir / f"{stem}_comparison_2x3.png"
    cv2.imwrite(str(comp_path), comp_2x3)

    payload = {
        "image": str(image_path),
        "thresholds": {"mean": mean_thresh, "p95": p95_thresh},
        "metrics_468": metrics_468,
        "metrics_478": metrics_478,
        "gating_metrics": gating,
        "pass": passed,
        "output_comparison": str(comp_path),
    }

    (out_dir / f"{stem}_metrics.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--images", nargs="+", type=Path, default=[Path("girl.jpg"), Path("girl_profile.jpg")])
    parser.add_argument("--model-dir", type=Path, default=Path("artifacts/models/task"))
    parser.add_argument("--task-model", type=Path, default=Path("artifacts/models/task/face_landmarker.task"))
    parser.add_argument("--out", type=Path, default=Path("outputs"))
    parser.add_argument("--check-threshold", action="store_true")
    parser.add_argument("--mean-thresh", type=float, default=1.5)
    parser.add_argument("--p95-thresh", type=float, default=3.0)
    parser.add_argument("--native-min-conf", type=float, default=0.2)
    parser.add_argument("--no-clean", action="store_true", help="Do not clear the output directory before run.")
    return parser.parse_args()


def main() -> None:
    args = _parse_args()

    if args.out.exists() and not args.no_clean:
        shutil.rmtree(args.out)
    args.out.mkdir(parents=True, exist_ok=True)

    pipeline = FaceMeshPipeline(model_dir=str(args.model_dir), refine_landmarks=True)

    all_metrics = []
    for image_path in args.images:
        metrics = _evaluate_single(
            image_path=image_path,
            pipeline=pipeline,
            task_model=args.task_model,
            out_dir=args.out,
            mean_thresh=args.mean_thresh,
            p95_thresh=args.p95_thresh,
            native_min_conf=args.native_min_conf,
        )
        all_metrics.append(metrics)

    summary = {
        "images": [str(p) for p in args.images],
        "thresholds": {"mean": args.mean_thresh, "p95": args.p95_thresh},
        "results": all_metrics,
        "all_pass": all(m["pass"] for m in all_metrics),
    }
    (args.out / "metrics_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))

    if args.check_threshold and not summary["all_pass"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
