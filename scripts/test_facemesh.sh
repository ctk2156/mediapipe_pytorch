#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT_DIR}"

PYTHON_BIN="${PYTHON_BIN:-python3}"
OUT_DIR="${OUT_DIR:-outputs}"
MODEL_TFLITE_DIR="${MODEL_TFLITE_DIR:-artifacts/models/tflite}"
MODEL_TASK_DIR="${MODEL_TASK_DIR:-artifacts/models/task}"
MPLCONFIGDIR="${MPLCONFIGDIR:-/tmp/mplconfig_mediapipe_pytorch}"
XDG_CACHE_HOME="${XDG_CACHE_HOME:-/tmp/xdg_cache_mediapipe_pytorch}"
MAX_EVAL_RETRIES="${MAX_EVAL_RETRIES:-3}"

mkdir -p "${MPLCONFIGDIR}" "${XDG_CACHE_HOME}"

echo "[1/4] download models (skip if already exists)"
"${PYTHON_BIN}" scripts/download_mediapipe_models.py --out "${MODEL_TFLITE_DIR}" --task-out "${MODEL_TASK_DIR}"

echo "[2/4] clean previous outputs"
rm -rf "${OUT_DIR}"

echo "[3/4] run native-vs-ported evaluation on girl.jpg and girl_profile.jpg"
eval_ok=0
for ((attempt=1; attempt<=MAX_EVAL_RETRIES; attempt++)); do
  echo "[eval] attempt ${attempt}/${MAX_EVAL_RETRIES}"
  if MPLCONFIGDIR="${MPLCONFIGDIR}" XDG_CACHE_HOME="${XDG_CACHE_HOME}" "${PYTHON_BIN}" scripts/eval_against_mediapipe.py \
    --images girl.jpg girl_profile.jpg \
    --model-dir "${MODEL_TASK_DIR}" \
    --task-model "${MODEL_TASK_DIR}/face_landmarker.task" \
    --out "${OUT_DIR}" \
    --check-threshold; then
    eval_ok=1
    break
  fi
  sleep 1
done

if [[ "${eval_ok}" -ne 1 ]]; then
  echo "[error] evaluation failed after ${MAX_EVAL_RETRIES} attempts"
  exit 1
fi

echo "[4/4] run unit tests"
PYTHONPATH=src "${PYTHON_BIN}" -m pytest -q

echo "Done. See ${OUT_DIR}/metrics_summary.json"
