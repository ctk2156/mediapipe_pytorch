from __future__ import annotations

import numpy as np

import mediapipe_pytorch.facemesh.pipeline as pipe_mod
from mediapipe_pytorch.facemesh.pipeline import FaceMeshPipeline
from mediapipe_pytorch.facemesh.preprocess import FaceRect, Roi


class _FakeModels:
    detector_input_size = 128
    landmark_input_size = 192
    detector_mean = np.array([127.5, 127.5, 127.5], dtype=np.float32)
    detector_std = np.array([127.5, 127.5, 127.5], dtype=np.float32)
    landmark_mean = np.array([0.0, 0.0, 0.0], dtype=np.float32)
    landmark_std = np.array([255.0, 255.0, 255.0], dtype=np.float32)

    def infer_face_detector(self, detector_input: np.ndarray, score_thresh: float = 0.5, detector_meta=None):
        return FaceRect(xmin=0.2, ymin=0.2, xmax=0.8, ymax=0.8, score=0.9, keypoints=None)

    def infer_landmark_468(self, landmark_input: np.ndarray):
        return [np.zeros((1, 1404), dtype=np.float32)]

    def infer_landmark_478(self, landmark_input: np.ndarray):
        return [np.zeros((1, 1434), dtype=np.float32)]


def test_pipeline_shapes_and_dtype(monkeypatch) -> None:
    roi = Roi(
        center=(100.0, 100.0),
        size=120.0,
        rotation=0.0,
        projective_src_to_dst=np.eye(3, dtype=np.float32),
        projective_dst_to_src=np.eye(3, dtype=np.float32),
        input_size=192,
    )

    monkeypatch.setattr(
        pipe_mod,
        "to_detector_input",
        lambda image, input_size=128, mean=None, std=None: (np.zeros((1, 128, 128, 3), np.float32), None),
    )
    monkeypatch.setattr(
        pipe_mod,
        "compute_face_roi",
        lambda face_rect, shape, scale_x=1.5, scale_y=1.5, input_size=192: roi,
    )
    monkeypatch.setattr(pipe_mod, "warp_face_roi", lambda image, r: np.zeros((192, 192, 3), np.uint8))
    monkeypatch.setattr(pipe_mod, "to_landmark_input", lambda crop, mean=None, std=None: np.zeros((1, 192, 192, 3), np.float32))

    p = FaceMeshPipeline.__new__(FaceMeshPipeline)
    p.models = _FakeModels()
    p.refine_landmarks = True
    p.max_num_faces = 1
    p.static_image_mode = True
    p.min_detection_confidence = 0.5
    p.min_tracking_confidence = 0.5

    out = p.run(np.zeros((200, 200, 3), dtype=np.uint8))
    assert out is not None
    assert out.landmarks_468.shape == (468, 3)
    assert out.landmarks_468.dtype == np.float32
    assert out.landmarks_478 is not None
    assert out.landmarks_478.shape == (478, 3)


def test_pipeline_returns_none_when_no_detection(monkeypatch) -> None:
    class _NoDetectModels:
        detector_input_size = 128
        landmark_input_size = 192
        detector_mean = np.array([127.5, 127.5, 127.5], dtype=np.float32)
        detector_std = np.array([127.5, 127.5, 127.5], dtype=np.float32)
        landmark_mean = np.array([0.0, 0.0, 0.0], dtype=np.float32)
        landmark_std = np.array([255.0, 255.0, 255.0], dtype=np.float32)

        def infer_face_detector(self, detector_input: np.ndarray, score_thresh: float = 0.5, detector_meta=None):
            return None

    monkeypatch.setattr(
        pipe_mod,
        "to_detector_input",
        lambda image, input_size=128, mean=None, std=None: (np.zeros((1, 128, 128, 3), np.float32), None),
    )
    p = FaceMeshPipeline.__new__(FaceMeshPipeline)
    p.models = _NoDetectModels()
    p.refine_landmarks = True
    p.max_num_faces = 1
    p.static_image_mode = True
    p.min_detection_confidence = 0.5
    p.min_tracking_confidence = 0.5

    out = p.run(np.zeros((200, 200, 3), dtype=np.uint8))
    assert out is None
