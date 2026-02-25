from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import zipfile

import numpy as np

from .preprocess import DetectorInputMeta, FaceRect

try:
    import onnxruntime as ort
except Exception:  # pragma: no cover - exercised only in task-only environment.
    ort = None


def _create_tflite_interpreter(model_path: Path):
    try:
        from ai_edge_litert.interpreter import Interpreter
    except Exception:
        try:
            from tensorflow.lite import Interpreter  # type: ignore[attr-defined]
        except Exception:
            from tensorflow.lite.python.interpreter import Interpreter  # type: ignore
    return Interpreter(model_path=str(model_path))


@dataclass
class ModelPaths:
    detector_onnx: Path | None
    landmark_onnx: Path | None
    landmark_attention_onnx: Path | None
    task_bundle: Path | None


class FaceMeshModels:
    def __init__(self, model_dir: str):
        self.model_dir = Path(model_dir)
        self.paths = self._discover_model_paths(self.model_dir)

        self.backend = "task_tflite" if self.paths.task_bundle is not None else "onnx"

        # Normalization params are read from model metadata where available.
        self.detector_mean = np.array([127.5, 127.5, 127.5], dtype=np.float32)
        self.detector_std = np.array([127.5, 127.5, 127.5], dtype=np.float32)
        self.landmark_mean = np.array([0.0, 0.0, 0.0], dtype=np.float32)
        self.landmark_std = np.array([255.0, 255.0, 255.0], dtype=np.float32)

        self.detector_input_size = 128
        self.landmark_input_size = 192

        self.detector_session = None
        self.landmark_session = None
        self.landmark_attention_session = None

        self.detector_interpreter = None
        self.landmark_interpreter = None
        self.detector_input_index = None
        self.landmark_input_index = None

        if self.backend == "task_tflite":
            self._init_task_backend()
        else:
            self._init_onnx_backend()

    def infer_face_detector(
        self,
        detector_input: np.ndarray,
        score_thresh: float = 0.5,
        detector_meta: DetectorInputMeta | None = None,
    ) -> FaceRect | None:
        if self.backend == "task_tflite":
            if self.detector_interpreter is None or self.detector_input_index is None:
                return None
            self.detector_interpreter.set_tensor(self.detector_input_index, detector_input.astype(np.float32))
            self.detector_interpreter.invoke()
            outs = [
                self.detector_interpreter.get_tensor(od["index"])
                for od in self.detector_interpreter.get_output_details()
            ]
        else:
            if self.detector_session is None:
                return None
            input_name = self.detector_session.get_inputs()[0].name
            model_input = _adapt_to_session_layout(detector_input, self.detector_session.get_inputs()[0].shape)
            outs = self.detector_session.run(None, {input_name: model_input})

        raw_boxes, raw_scores = _pick_detector_tensors(outs)
        if raw_boxes is None or raw_scores is None:
            return None

        best = _decode_best_face_detection(raw_boxes, raw_scores, score_thresh=score_thresh)
        if best is None:
            return None

        decoded = best["box"].reshape(1, -1)
        decoded_projected = _project_from_letterbox(decoded, detector_meta) if detector_meta is not None else decoded

        xmin, ymin, xmax, ymax = decoded_projected[0, :4]
        xmin = float(xmin)
        ymin = float(ymin)
        xmax = float(xmax)
        ymax = float(ymax)

        keypoints = None
        if decoded_projected.shape[1] >= 16:
            kp = decoded_projected[0, 4:16].reshape(6, 2)
            keypoints = kp.astype(np.float32)

        return FaceRect(
            xmin=xmin,
            ymin=ymin,
            xmax=xmax,
            ymax=ymax,
            score=float(best["score"]),
            keypoints=keypoints,
        )

    def infer_landmark_468(self, landmark_input: np.ndarray) -> list[np.ndarray]:
        if self.backend == "task_tflite":
            if self.landmark_interpreter is None or self.landmark_input_index is None:
                raise RuntimeError("Landmark task interpreter is not initialized")
            self.landmark_interpreter.set_tensor(self.landmark_input_index, landmark_input.astype(np.float32))
            self.landmark_interpreter.invoke()
            return [
                self.landmark_interpreter.get_tensor(od["index"])
                for od in self.landmark_interpreter.get_output_details()
            ]

        if self.landmark_session is None:
            raise RuntimeError("Landmark ONNX session is not initialized")
        input_name = self.landmark_session.get_inputs()[0].name
        return self.landmark_session.run(None, {input_name: landmark_input})

    def infer_landmark_478(self, landmark_input: np.ndarray) -> list[np.ndarray] | None:
        if self.backend == "task_tflite":
            # Latest task model outputs 478 points directly.
            return self.infer_landmark_468(landmark_input)

        if self.landmark_attention_session is None:
            return None
        input_name = self.landmark_attention_session.get_inputs()[0].name
        return self.landmark_attention_session.run(None, {input_name: landmark_input})

    def _init_task_backend(self) -> None:
        assert self.paths.task_bundle is not None
        task_bundle = self.paths.task_bundle
        extract_dir = task_bundle.parent / "_extracted_task_models"
        extract_dir.mkdir(parents=True, exist_ok=True)

        detector_tflite = extract_dir / "face_detector.tflite"
        landmark_tflite = extract_dir / "face_landmarks_detector.tflite"
        _extract_task_asset(task_bundle, "face_detector.tflite", detector_tflite)
        _extract_task_asset(task_bundle, "face_landmarks_detector.tflite", landmark_tflite)

        # Latest task models use these normalization configs:
        # - face_detector.tflite: (x - 127.5) / 127.5
        # - face_landmarks_detector.tflite: x / 255.0
        self.detector_mean = np.array([127.5, 127.5, 127.5], dtype=np.float32)
        self.detector_std = np.array([127.5, 127.5, 127.5], dtype=np.float32)
        self.landmark_mean = np.array([0.0, 0.0, 0.0], dtype=np.float32)
        self.landmark_std = np.array([255.0, 255.0, 255.0], dtype=np.float32)

        self.detector_interpreter = _create_tflite_interpreter(detector_tflite)
        self.detector_interpreter.allocate_tensors()
        d_in = self.detector_interpreter.get_input_details()[0]
        self.detector_input_index = int(d_in["index"])
        d_shape = d_in["shape"]
        self.detector_input_size = int(d_shape[1])

        self.landmark_interpreter = _create_tflite_interpreter(landmark_tflite)
        self.landmark_interpreter.allocate_tensors()
        l_in = self.landmark_interpreter.get_input_details()[0]
        self.landmark_input_index = int(l_in["index"])
        l_shape = l_in["shape"]
        self.landmark_input_size = int(l_shape[1])

    def _init_onnx_backend(self) -> None:
        if ort is None:
            raise RuntimeError("onnxruntime is required for ONNX backend")

        self.detector_mean = np.array([127.5, 127.5, 127.5], dtype=np.float32)
        self.detector_std = np.array([127.5, 127.5, 127.5], dtype=np.float32)
        self.landmark_mean = np.array([0.0, 0.0, 0.0], dtype=np.float32)
        self.landmark_std = np.array([255.0, 255.0, 255.0], dtype=np.float32)

        self.detector_input_size = 128
        self.landmark_input_size = 192

        self.detector_session = self._try_make_session(self.paths.detector_onnx, required=False)
        self.landmark_session = self._try_make_session(self.paths.landmark_onnx, required=True)
        self.landmark_attention_session = self._try_make_session(self.paths.landmark_attention_onnx, required=False)

    @staticmethod
    def _try_make_session(path: Path | None, required: bool):
        if path is None:
            if required:
                raise FileNotFoundError("Required model path is missing")
            return None
        if not path.exists():
            if required:
                raise FileNotFoundError(f"Model not found: {path}")
            return None
        try:
            return ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        except Exception:
            if required:
                raise
            return None

    @staticmethod
    def _discover_model_paths(model_dir: Path) -> ModelPaths:
        task_bundle = None

        if model_dir.is_file() and model_dir.suffix == ".task":
            task_bundle = model_dir
        elif model_dir.is_dir():
            task_candidates = [
                model_dir / "face_landmarker.task",
                model_dir.parent / "task" / "face_landmarker.task",
            ]
            task_bundle = _first_existing(task_candidates)

        detector = _first_existing(
            [
                model_dir / "face_detector.onnx",
                model_dir / "face_detection_short_range.onnx",
                model_dir / "face_detector_short_range.onnx",
                model_dir / "face_detection.onnx",
            ]
        )
        landmark = _first_existing(
            [
                model_dir / "face_landmarks_detector.onnx",
                model_dir / "face_landmark.onnx",
                model_dir / "face_landmark_v2.onnx",
            ]
        )
        landmark_attention = _first_existing(
            [
                model_dir / "face_landmark_with_attention.onnx",
                model_dir / "face_landmark_attention.onnx",
            ]
        )

        if task_bundle is None and landmark is None:
            raise FileNotFoundError(
                f"Could not find FaceMesh model in {model_dir}. "
                "Expected either `face_landmarker.task` or ONNX landmark model."
            )

        return ModelPaths(
            detector_onnx=detector,
            landmark_onnx=landmark,
            landmark_attention_onnx=landmark_attention,
            task_bundle=task_bundle,
        )


def _extract_task_asset(task_bundle: Path, member_name: str, out_path: Path) -> None:
    if out_path.exists() and out_path.stat().st_size > 0:
        return
    with zipfile.ZipFile(task_bundle, "r") as zf:
        data = zf.read(member_name)
    out_path.write_bytes(data)


def _read_input_normalization_from_tflite(
    tflite_path: Path,
    default_mean: tuple[float, float, float],
    default_std: tuple[float, float, float],
) -> tuple[np.ndarray, np.ndarray]:
    try:
        from mediapipe.tasks.metadata import metadata_schema_py_generated as metadata_schema
        from mediapipe.tasks.metadata import schema_py_generated as tflite_schema
    except Exception:
        return np.asarray(default_mean, dtype=np.float32), np.asarray(default_std, dtype=np.float32)

    try:
        model_bytes = tflite_path.read_bytes()
        model = tflite_schema.Model.GetRootAsModel(model_bytes, 0)
        for i in range(model.MetadataLength()):
            md = model.Metadata(i)
            if md.Name() is None or md.Name().decode("utf-8") != "TFLITE_METADATA":
                continue

            buffer_idx = md.Buffer()
            metadata_buf = model.Buffers(buffer_idx).DataAsNumpy()
            if metadata_buf is None:
                continue

            model_metadata = metadata_schema.ModelMetadata.GetRootAsModelMetadata(metadata_buf.tobytes(), 0)
            if model_metadata.SubgraphMetadataLength() == 0:
                continue
            subgraph_md = model_metadata.SubgraphMetadata(0)
            if subgraph_md.InputTensorMetadataLength() == 0:
                continue

            tensor_md = subgraph_md.InputTensorMetadata(0)
            for j in range(tensor_md.ProcessUnitsLength()):
                pu = tensor_md.ProcessUnits(j)
                if pu.OptionsType() != metadata_schema.ProcessUnitOptions.NormalizationOptions:
                    continue
                options_table = pu.Options()
                norm_options = metadata_schema.NormalizationOptions()
                norm_options.Init(options_table.Bytes, options_table.Pos)

                mean_values = [norm_options.Mean(k) for k in range(norm_options.MeanLength())]
                std_values = [norm_options.Std(k) for k in range(norm_options.StdLength())]
                if not mean_values or not std_values or len(mean_values) != len(std_values):
                    continue
                if len(mean_values) == 1:
                    mean_values = mean_values * 3
                    std_values = std_values * 3
                elif len(mean_values) != 3:
                    continue
                return (
                    np.asarray(mean_values, dtype=np.float32),
                    np.asarray(std_values, dtype=np.float32),
                )
    except Exception:
        pass

    return np.asarray(default_mean, dtype=np.float32), np.asarray(default_std, dtype=np.float32)


def _first_existing(paths: list[Path]) -> Path | None:
    for p in paths:
        if p.exists():
            return p
    return None


def _pick_detector_tensors(outputs: list[np.ndarray]) -> tuple[np.ndarray | None, np.ndarray | None]:
    boxes = None
    scores = None
    for out in outputs:
        arr = np.asarray(out)
        if arr.ndim < 2:
            continue
        last = arr.shape[-1]
        second = arr.shape[-2] if arr.ndim >= 2 else 0
        if last >= 4 and second >= 100:
            if boxes is None or arr.size > boxes.size:
                boxes = arr
        if last <= 4 and second >= 100:
            if scores is None or arr.size > scores.size:
                scores = arr

    if len(outputs) >= 2 and (boxes is None or scores is None):
        sorted_out = sorted(outputs, key=lambda x: np.asarray(x).size, reverse=True)
        if boxes is None:
            boxes = sorted_out[0]
        if scores is None:
            scores = sorted_out[-1]

    return boxes, scores


def _decode_best_face_detection(
    raw_boxes: np.ndarray,
    raw_scores: np.ndarray,
    score_thresh: float,
    nms_thresh: float = 0.5,
) -> dict[str, np.ndarray | float] | None:
    boxes = np.asarray(raw_boxes)
    scores = np.asarray(raw_scores)

    if boxes.ndim == 3:
        boxes = boxes[0]
    if scores.ndim == 3:
        scores = scores[0]
    if scores.ndim == 2 and scores.shape[1] > 1:
        scores = scores[:, 1]
    else:
        scores = scores.reshape(-1)

    scores = _stable_sigmoid(np.clip(scores, -100.0, 100.0))

    anchors = _blazeface_anchors_128(num_anchors=boxes.shape[0])
    decoded = _decode_blazeface_boxes(boxes, anchors)

    keep = np.where(scores >= score_thresh)[0]
    if keep.size == 0:
        return None

    merged = _weighted_nms(decoded[keep], scores[keep], iou_thresh=nms_thresh)
    if not merged:
        return None

    best = merged[0]
    return {"box": best["box"], "score": float(best["score"])}


def _weighted_nms(
    boxes: np.ndarray,
    scores: np.ndarray,
    iou_thresh: float,
) -> list[dict[str, np.ndarray | float]]:
    if boxes.size == 0:
        return []

    order = list(np.argsort(-scores).astype(int))
    out: list[dict[str, np.ndarray | float]] = []

    while order:
        current = order[0]
        current_score = float(scores[current])
        current_box = boxes[current, :4]

        candidates: list[int] = []
        remained: list[int] = []
        for idx in order:
            if _iou_xyxy(current_box, boxes[idx, :4]) > iou_thresh:
                candidates.append(idx)
            else:
                remained.append(idx)

        weighted = boxes[current].copy()
        if candidates:
            weights = scores[candidates].astype(np.float32)
            total = float(np.sum(weights))
            if total > 1e-8:
                coords = boxes[candidates]
                w_xmin = float(np.sum(coords[:, 0] * weights) / total)
                w_ymin = float(np.sum(coords[:, 1] * weights) / total)
                w_xmax = float(np.sum(coords[:, 2] * weights) / total)
                w_ymax = float(np.sum(coords[:, 3] * weights) / total)
                weighted[0] = w_xmin
                weighted[1] = w_ymin
                weighted[2] = w_xmax
                weighted[3] = w_ymax

                if weighted.shape[0] >= 16:
                    for k in range(6):
                        x_idx = 4 + 2 * k
                        y_idx = x_idx + 1
                        weighted[x_idx] = float(np.sum(coords[:, x_idx] * weights) / total)
                        weighted[y_idx] = float(np.sum(coords[:, y_idx] * weights) / total)

        out.append({"box": weighted, "score": current_score})

        if len(remained) == len(order):
            break
        order = remained

    return out


def _iou_xyxy(a: np.ndarray, b: np.ndarray) -> float:
    ax1, ay1, ax2, ay2 = float(a[0]), float(a[1]), float(a[2]), float(a[3])
    bx1, by1, bx2, by2 = float(b[0]), float(b[1]), float(b[2]), float(b[3])

    inter_x1 = max(ax1, bx1)
    inter_y1 = max(ay1, by1)
    inter_x2 = min(ax2, bx2)
    inter_y2 = min(ay2, by2)

    inter_w = max(0.0, inter_x2 - inter_x1)
    inter_h = max(0.0, inter_y2 - inter_y1)
    inter = inter_w * inter_h

    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter
    if union <= 0.0:
        return 0.0
    return inter / union


def _blazeface_anchors_128(num_anchors: int) -> np.ndarray:
    # Reproduce MediaPipe SsdAnchorsCalculator ordering used by BlazeFace.
    input_size = 128
    num_layers = 4
    min_scale = 0.1484375
    max_scale = 0.75
    strides = [8, 16, 16, 16]
    aspect_ratios = [1.0]
    interpolated_scale_aspect_ratio = 1.0
    anchor_offset_x = 0.5
    anchor_offset_y = 0.5
    fixed_anchor_size = True

    def _calculate_scale(layer_id: int) -> float:
        if num_layers == 1:
            return 0.5 * (min_scale + max_scale)
        return min_scale + (max_scale - min_scale) * layer_id / (num_layers - 1.0)

    anchors: list[list[float]] = []
    layer_id = 0
    while layer_id < num_layers:
        anchor_heights: list[float] = []
        anchor_widths: list[float] = []
        scales: list[float] = []
        ars: list[float] = []

        last_same_stride_layer = layer_id
        while last_same_stride_layer < num_layers and strides[last_same_stride_layer] == strides[layer_id]:
            scale = _calculate_scale(last_same_stride_layer)
            for ar in aspect_ratios:
                ars.append(ar)
                scales.append(scale)
            if interpolated_scale_aspect_ratio > 0.0:
                if last_same_stride_layer == num_layers - 1:
                    scale_next = 1.0
                else:
                    scale_next = _calculate_scale(last_same_stride_layer + 1)
                scales.append(np.sqrt(scale * scale_next))
                ars.append(interpolated_scale_aspect_ratio)
            last_same_stride_layer += 1

        for ar, scale in zip(ars, scales):
            ratio_sqrt = np.sqrt(ar)
            anchor_heights.append(scale / ratio_sqrt)
            anchor_widths.append(scale * ratio_sqrt)

        stride = strides[layer_id]
        fm_h = int(np.ceil(input_size / stride))
        fm_w = int(np.ceil(input_size / stride))

        for y in range(fm_h):
            y_center = (y + anchor_offset_y) / fm_h
            for x in range(fm_w):
                x_center = (x + anchor_offset_x) / fm_w
                for k in range(len(anchor_heights)):
                    if fixed_anchor_size:
                        anchors.append([x_center, y_center, 1.0, 1.0])
                    else:
                        anchors.append([x_center, y_center, anchor_widths[k], anchor_heights[k]])

        layer_id = last_same_stride_layer

    anchors = np.asarray(anchors, dtype=np.float32)
    if anchors.shape[0] >= num_anchors:
        return anchors[:num_anchors]

    pad = np.repeat(anchors[-1:], num_anchors - anchors.shape[0], axis=0)
    return np.concatenate([anchors, pad], axis=0)


def _decode_blazeface_boxes(raw_boxes: np.ndarray, anchors: np.ndarray) -> np.ndarray:
    # Equivalent to TensorsToDetections with reverse_output_order=true (XYWH).
    x_scale = 128.0
    y_scale = 128.0
    h_scale = 128.0
    w_scale = 128.0

    x_center = raw_boxes[:, 0] / x_scale * anchors[:, 2] + anchors[:, 0]
    y_center = raw_boxes[:, 1] / y_scale * anchors[:, 3] + anchors[:, 1]
    w = raw_boxes[:, 2] / w_scale * anchors[:, 2]
    h = raw_boxes[:, 3] / h_scale * anchors[:, 3]

    xmin = x_center - w * 0.5
    ymin = y_center - h * 0.5
    xmax = x_center + w * 0.5
    ymax = y_center + h * 0.5

    out = np.zeros_like(raw_boxes, dtype=np.float32)
    out[:, 0] = xmin
    out[:, 1] = ymin
    out[:, 2] = xmax
    out[:, 3] = ymax

    if raw_boxes.shape[1] >= 16:
        for k in range(6):
            kp_x = raw_boxes[:, 4 + 2 * k] / x_scale * anchors[:, 2] + anchors[:, 0]
            kp_y = raw_boxes[:, 5 + 2 * k] / y_scale * anchors[:, 3] + anchors[:, 1]
            out[:, 4 + 2 * k] = kp_x
            out[:, 5 + 2 * k] = kp_y

    return out


def _project_from_letterbox(decoded: np.ndarray, meta: DetectorInputMeta) -> np.ndarray:
    out = decoded.copy()
    pad_left, pad_top, pad_right, pad_bottom = meta.pad_ltrb
    scale_x = max(1e-8, 1.0 - pad_left - pad_right)
    scale_y = max(1e-8, 1.0 - pad_top - pad_bottom)

    out[:, 0] = (out[:, 0] - pad_left) / scale_x
    out[:, 2] = (out[:, 2] - pad_left) / scale_x
    out[:, 1] = (out[:, 1] - pad_top) / scale_y
    out[:, 3] = (out[:, 3] - pad_top) / scale_y

    if out.shape[1] >= 16:
        for k in range(6):
            x_idx = 4 + 2 * k
            y_idx = x_idx + 1
            out[:, x_idx] = (out[:, x_idx] - pad_left) / scale_x
            out[:, y_idx] = (out[:, y_idx] - pad_top) / scale_y

    return out


def _stable_sigmoid(x: np.ndarray) -> np.ndarray:
    x = x.astype(np.float32, copy=False)
    out = np.empty_like(x)
    pos = x >= 0
    out[pos] = 1.0 / (1.0 + np.exp(-x[pos]))
    exp_x = np.exp(x[~pos])
    out[~pos] = exp_x / (1.0 + exp_x)
    return out


def _adapt_to_session_layout(arr: np.ndarray, expected_shape: list | tuple) -> np.ndarray:
    if arr.ndim != 4:
        return arr

    # Convert between NHWC and NCHW if needed.
    if len(expected_shape) == 4:
        exp_c_first = expected_shape[1] == 3
        exp_c_last = expected_shape[3] == 3
        is_c_first = arr.shape[1] == 3
        is_c_last = arr.shape[3] == 3

        if exp_c_first and is_c_last:
            return np.transpose(arr, (0, 3, 1, 2))
        if exp_c_last and is_c_first:
            return np.transpose(arr, (0, 2, 3, 1))
    return arr
