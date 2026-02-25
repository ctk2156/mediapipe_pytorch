from __future__ import annotations

import numpy as np

from mediapipe_pytorch.facemesh.postprocess import compute_pixel_error_metrics


def test_compute_pixel_error_metrics() -> None:
    ref = np.array([[0.0, 0.0], [3.0, 4.0], [10.0, 10.0]], dtype=np.float32)
    pred = np.array([[0.0, 0.0], [0.0, 0.0], [13.0, 14.0]], dtype=np.float32)

    m = compute_pixel_error_metrics(pred, ref)
    # distances: [0,5,5]
    assert abs(m["mean"] - (10.0 / 3.0)) < 1e-6
    assert abs(m["median"] - 5.0) < 1e-6
    assert abs(m["max"] - 5.0) < 1e-6
    assert 4.9 <= m["p95"] <= 5.0
