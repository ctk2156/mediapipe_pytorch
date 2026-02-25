# mediapipe_pytorch

Step-1 implementation ports MediaPipe FaceMesh logic into this repo and aligns against native **latest task API** (`mediapipe.tasks.vision.FaceLandmarker`).

## Layout

- `src/mediapipe_pytorch/facemesh/`: pipeline, model wrapper, preprocess/postprocess
- `scripts/download_mediapipe_models.py`: download official TFLite models
- `scripts/convert_tflite_to_onnx.py`: convert TFLite to ONNX and save model metadata (optional legacy path)
- `scripts/run_facemesh.py`: run the ported facemesh pipeline
- `scripts/eval_against_mediapipe.py`: compare with native MediaPipe and compute pixel errors
- `tests/`: unit tests for shape/metrics

## Environment (Conda)

```bash
conda env create -f environment.yml
conda activate mediapipe-pytorch
```

## Prepare models

```bash
python3 scripts/download_mediapipe_models.py \
  --out artifacts/models/tflite \
  --task-out artifacts/models/task
```

Notes:

- Default runtime path uses `artifacts/models/task/face_landmarker.task` (detector + 478 landmark model) through TFLite runtime.
- ONNX path is kept as an auxiliary conversion/debug path.

## Run ported FaceMesh

```bash
python3 scripts/run_facemesh.py --image girl.jpg --refine true --out artifacts/run
```

Outputs:

- `artifacts/run/overlay.png`
- `artifacts/run/result.json`

## Evaluate against native MediaPipe

```bash
python3 scripts/eval_against_mediapipe.py \
  --images girl.jpg girl_profile.jpg \
  --out outputs
```

Outputs:

- `outputs/girl_comparison_2x3.png`
- `outputs/girl_profile_comparison_2x3.png`
- `outputs/girl_metrics.json`
- `outputs/girl_profile_metrics.json`
- `outputs/metrics_summary.json`

Visualization layout for each image:

- 2x3 canvas
- top row: native (latest mediapipe)
- bottom row: ported
- each row left-to-right: detector box+keypoints, all landmarks, smoothed facial feature curves

Threshold gate:

- `mean <= 1.5`
- `p95 <= 3.0`

Current `outputs/metrics_summary.json` on `girl.jpg` + `girl_profile.jpg`:

- `girl.jpg`: mean `1.318`, p95 `2.182`
- `girl_profile.jpg`: mean `0.971`, p95 `1.883`
- `all_pass: true`

Important:

- In restricted/headless environments on macOS, latest mediapipe task API may fail to initialize OpenGL (`kGpuService` / `NSOpenGLPixelFormat`).
- In that case, run the evaluation command in an unrestricted local shell session.

## One-command test script

```bash
bash scripts/test_facemesh.sh
```

This script will:

1. download/verify models
2. clear previous `outputs/`
3. run threshold-gated native-vs-ported evaluation on `girl.jpg` and `girl_profile.jpg`
4. run unit tests

You can override interpreter path with `PYTHON_BIN=/abs/path/python`.

## Implementation doc

- See [docs/facemesh_implementation.md](docs/facemesh_implementation.md) for full detection/ROI/landmark/postprocess/eval details.

## Unit tests

```bash
PYTHONPATH=src pytest -q
```
