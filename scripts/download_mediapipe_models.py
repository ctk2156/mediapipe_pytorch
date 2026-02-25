#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import urllib.request
from pathlib import Path

TFLITE_MODEL_URLS = {
    "face_detection_short_range.tflite": [
        "https://storage.googleapis.com/mediapipe-assets/face_detection_short_range.tflite",
        "https://github.com/google-ai-edge/mediapipe/raw/master/mediapipe/modules/face_detection/face_detection_short_range.tflite",
    ],
    "face_landmark.tflite": [
        "https://storage.googleapis.com/mediapipe-assets/face_landmark.tflite",
        "https://github.com/google-ai-edge/mediapipe/raw/master/mediapipe/modules/face_landmark/face_landmark.tflite",
    ],
    "face_landmark_with_attention.tflite": [
        "https://storage.googleapis.com/mediapipe-assets/face_landmark_with_attention.tflite",
        "https://github.com/google-ai-edge/mediapipe/raw/master/mediapipe/modules/face_landmark/face_landmark_with_attention.tflite",
    ],
}

TASK_MODEL_URLS = {
    "face_landmarker.task": [
        "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/latest/face_landmarker.task",
        "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task",
    ],
}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def download_one(name: str, urls: list[str], out_dir: Path) -> Path:
    out_path = out_dir / name
    if out_path.exists() and out_path.stat().st_size > 0:
        print(f"[skip] {name} exists: {out_path}")
        return out_path

    last_err = None
    for url in urls:
        try:
            print(f"[download] {name} <- {url}")
            urllib.request.urlretrieve(url, out_path)
            if out_path.exists() and out_path.stat().st_size > 0:
                print(f"[ok] {name}: {out_path} sha256={sha256(out_path)[:16]}...")
                return out_path
        except Exception as e:
            last_err = e
            print(f"[warn] failed from {url}: {e}")

    raise RuntimeError(f"Failed to download {name}: {last_err}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path("artifacts/models/tflite"))
    parser.add_argument("--task-out", type=Path, default=Path("artifacts/models/task"))
    args = parser.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    args.task_out.mkdir(parents=True, exist_ok=True)

    for name, urls in TFLITE_MODEL_URLS.items():
        download_one(name, urls, args.out)
    for name, urls in TASK_MODEL_URLS.items():
        download_one(name, urls, args.task_out)

    print("All models downloaded.")


if __name__ == "__main__":
    main()
