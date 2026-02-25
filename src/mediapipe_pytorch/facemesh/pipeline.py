from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from .models import FaceMeshModels
from .postprocess import decode_landmarks_from_outputs, project_landmarks_to_image
from .preprocess import compute_face_roi, to_detector_input, to_landmark_input, warp_face_roi


@dataclass
class FaceMeshResult:
    landmarks_468: np.ndarray
    landmarks_478: np.ndarray | None
    face_rect: dict[str, float]
    roi: dict[str, Any]
    confidence: float


class FaceMeshPipeline:
    def __init__(
        self,
        model_dir: str,
        refine_landmarks: bool = True,
        max_num_faces: int = 1,
        static_image_mode: bool = True,
        min_detection_confidence: float = 0.5,
        min_tracking_confidence: float = 0.5,
    ):
        if max_num_faces != 1:
            raise ValueError("Step-1 implementation supports max_num_faces=1 only")
        if not static_image_mode:
            raise ValueError("Step-1 implementation supports static_image_mode=True only")

        self.models = FaceMeshModels(model_dir=model_dir)
        self.refine_landmarks = refine_landmarks
        self.max_num_faces = max_num_faces
        self.static_image_mode = static_image_mode
        self.min_detection_confidence = min_detection_confidence
        self.min_tracking_confidence = min_tracking_confidence

    def run(self, image_bgr: np.ndarray) -> FaceMeshResult | None:
        if image_bgr is None or image_bgr.ndim != 3:
            raise ValueError("image_bgr must be a valid BGR image")

        det_inp, det_meta = to_detector_input(
            image_bgr,
            input_size=self.models.detector_input_size,
            mean=self.models.detector_mean,
            std=self.models.detector_std,
        )
        face_rect = self.models.infer_face_detector(
            det_inp,
            score_thresh=self.min_detection_confidence,
            detector_meta=det_meta,
        )
        if face_rect is None:
            return None

        roi = compute_face_roi(
            face_rect,
            image_bgr.shape,
            scale_x=1.5,
            scale_y=1.5,
            input_size=self.models.landmark_input_size,
        )
        crop = warp_face_roi(image_bgr, roi)
        landmark_inp = to_landmark_input(
            crop,
            mean=self.models.landmark_mean,
            std=self.models.landmark_std,
        )
        out_primary = self.models.infer_landmark_468(landmark_inp)
        lm_primary_roi = decode_landmarks_from_outputs(out_primary, prefer_478=self.refine_landmarks)

        if lm_primary_roi.shape[0] < 468:
            raise RuntimeError(f"Landmark model returned too few points: {lm_primary_roi.shape[0]}")
        lm_468_roi = lm_primary_roi[:468]
        lm_468_img = project_landmarks_to_image(lm_468_roi, roi)

        lm_478_img = None
        if self.refine_landmarks and lm_primary_roi.shape[0] >= 478:
            lm_478_img = project_landmarks_to_image(lm_primary_roi[:478], roi)
        elif self.refine_landmarks:
            out_478 = self.models.infer_landmark_478(landmark_inp)
            if out_478 is None:
                raise RuntimeError(
                    "refine_landmarks=True but 478-point model path is unavailable. "
                    "Disable refine or provide a valid 478-point model."
                )
            lm_478_roi = decode_landmarks_from_outputs(out_478, prefer_478=True)[:478]
            lm_478_img = project_landmarks_to_image(lm_478_roi, roi)

        return FaceMeshResult(
            landmarks_468=lm_468_img.astype(np.float32),
            landmarks_478=lm_478_img.astype(np.float32) if lm_478_img is not None else None,
            face_rect={
                "xmin": face_rect.xmin,
                "ymin": face_rect.ymin,
                "xmax": face_rect.xmax,
                "ymax": face_rect.ymax,
            },
            roi={
                "center": [float(roi.center[0]), float(roi.center[1])],
                "size": float(roi.size),
                "rotation": float(roi.rotation),
                "input_size": int(roi.input_size),
            },
            confidence=float(face_rect.score),
        )
