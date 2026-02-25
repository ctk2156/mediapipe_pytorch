#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import onnxruntime as ort

MODEL_MAP = {
    "face_detection_short_range.tflite": "face_detection_short_range.onnx",
    "face_landmark.tflite": "face_landmark.onnx",
    "face_landmark_with_attention.tflite": "face_landmark_with_attention.onnx",
}


def _run(cmd: list[str], timeout_s: int = 900) -> None:
    print("[cmd]", " ".join(cmd))
    p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=timeout_s)
    print(p.stdout)
    if p.returncode != 0:
        raise RuntimeError(f"Command failed: {' '.join(cmd)}")


def convert_tflite_to_onnx(tflite_path: Path, onnx_path: Path) -> None:
    # First choice: tflite2onnx (lightweight and avoids TensorFlow runtime lockups).
    tflite2onnx_cmd = ["tflite2onnx", str(tflite_path), str(onnx_path)]
    try:
        _run(tflite2onnx_cmd, timeout_s=600)
        return
    except Exception as e:
        print(f"[warn] tflite2onnx conversion failed: {e}")

    # Fallback: tf2onnx CLI.
    tf2onnx_cmd = [
        sys.executable,
        "-m",
        "tf2onnx.convert",
        "--tflite",
        str(tflite_path),
        "--output",
        str(onnx_path),
        "--opset",
        "13",
    ]
    try:
        _run(tf2onnx_cmd, timeout_s=600)
        return
    except Exception as e:
        raise RuntimeError(
            "Unable to convert TFLite->ONNX. Install one of: `pip install tf2onnx` or `pip install tflite2onnx`."
        ) from e


def onnx_meta(path: Path) -> dict:
    try:
        sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        return {
            "path": str(path),
            "loadable_in_onnxruntime": True,
            "inputs": [{"name": i.name, "shape": i.shape, "type": i.type} for i in sess.get_inputs()],
            "outputs": [{"name": o.name, "shape": o.shape, "type": o.type} for o in sess.get_outputs()],
        }
    except Exception as e:
        return {
            "path": str(path),
            "loadable_in_onnxruntime": False,
            "error": str(e),
        }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tflite-dir", type=Path, default=Path("artifacts/models/tflite"))
    parser.add_argument("--onnx-dir", type=Path, default=Path("artifacts/models/onnx"))
    parser.add_argument("--meta", type=Path, default=Path("artifacts/models/model_meta.json"))
    parser.add_argument("--force", action="store_true", help="Force reconversion even if ONNX file already exists.")
    args = parser.parse_args()

    args.onnx_dir.mkdir(parents=True, exist_ok=True)
    args.meta.parent.mkdir(parents=True, exist_ok=True)

    metas = {}
    for tflite_name, onnx_name in MODEL_MAP.items():
        tflite_path = args.tflite_dir / tflite_name
        if not tflite_path.exists():
            raise FileNotFoundError(f"Missing input model: {tflite_path}")

        onnx_path = args.onnx_dir / onnx_name
        if onnx_path.exists() and not args.force:
            print(f"[skip] {onnx_path} already exists")
        else:
            convert_tflite_to_onnx(tflite_path, onnx_path)
        metas[onnx_name] = onnx_meta(onnx_path)

    args.meta.write_text(json.dumps(metas, indent=2), encoding="utf-8")
    print(f"[ok] wrote metadata: {args.meta}")


if __name__ == "__main__":
    main()
