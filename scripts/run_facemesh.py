#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from mediapipe_pytorch.facemesh import FaceMeshPipeline  # noqa: E402


def draw_landmarks(image_bgr: np.ndarray, landmarks: np.ndarray, color: tuple[int, int, int]) -> np.ndarray:
    out = image_bgr.copy()
    for x, y, _ in landmarks:
        cv2.circle(out, (int(round(x)), int(round(y))), 1, color, -1, lineType=cv2.LINE_AA)
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", type=Path, default=Path("girl.jpg"))
    parser.add_argument("--model-dir", type=Path, default=Path("artifacts/models/task"))
    parser.add_argument("--refine", type=str, default="true")
    parser.add_argument("--out", type=Path, default=Path("artifacts/run"))
    args = parser.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)

    refine = args.refine.lower() in {"1", "true", "yes", "y"}
    image = cv2.imread(str(args.image))
    if image is None:
        raise FileNotFoundError(f"Failed to read image: {args.image}")

    pipeline = FaceMeshPipeline(model_dir=str(args.model_dir), refine_landmarks=refine)
    result = pipeline.run(image)
    if result is None:
        print("No face detected.")
        return

    overlay = draw_landmarks(image, result.landmarks_478 if (refine and result.landmarks_478 is not None) else result.landmarks_468, (0, 255, 0))
    cv2.imwrite(str(args.out / "overlay.png"), overlay)

    payload = {
        "landmarks_468": result.landmarks_468.tolist(),
        "landmarks_478": result.landmarks_478.tolist() if result.landmarks_478 is not None else None,
        "face_rect": result.face_rect,
        "roi": result.roi,
        "confidence": result.confidence,
    }
    (args.out / "result.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Saved: {args.out / 'overlay.png'}")
    print(f"Saved: {args.out / 'result.json'}")


if __name__ == "__main__":
    main()
