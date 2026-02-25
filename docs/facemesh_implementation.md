# FaceMesh Implementation Details

本文档对应 `src/mediapipe_pytorch/facemesh/` 的 Step-1 实现，目标是复现 MediaPipe FaceMesh（单人脸）核心逻辑，并与 **latest task API** (`mediapipe.tasks.vision.FaceLandmarker`) 做像素级对齐。

## 1. 总体架构

入口类：`FaceMeshPipeline`（`pipeline.py`）

执行顺序：

1. 人脸检测（BlazeFace short-range）
2. 由检测结果计算旋转 ROI（center/scale/rotation）
3. ROI 裁剪到 landmark 输入尺寸
4. landmark 推理（468）
5. 可选 refine 推理（478，attention）
6. ROI 坐标逆变换回原图像素坐标
7. 输出结构化结果 `FaceMeshResult`

核心模块职责：

- `models.py`：模型加载与推理封装（当前以 TFLite runtime 为主，保留 ONNX 辅助转换路径）
- `preprocess.py`：图像归一化、resize/letterbox、ROI 仿射裁剪
- `postprocess.py`：检测框解码、NMS、ROI 参数计算、landmark 反投影、误差统计
- `pipeline.py`：串联调用与结果对象组织

## 2. 模型与输入输出

模型下载脚本：`scripts/download_mediapipe_models.py`

默认下载：

- `face_detection_short_range.tflite`
- `face_landmark.tflite`
- `face_landmark_with_attention.tflite`
- `face_landmarker.task`（native baseline 评测也使用）

`models.py` 统一提供：

- `infer_face_detector(...)`
- `infer_landmark_468(...)`
- `infer_landmark_478(...)`

其中 detector 输出经过解码后统一为：

- 归一化 `face_rect`（`xmin/ymin/xmax/ymax`）
- 6 个关键点（左眼、右眼、鼻尖、嘴中心、左右耳前点）
- 检测置信度

## 3. ROI 计算与裁剪

流程对齐 MediaPipe FaceMesh 前处理规则：

1. 从检测框和关键点估计人脸朝向角。
2. 以检测中心为基础，按固定 scale 因子扩张得到方形 ROI。
3. 以角度对 ROI 做旋转对齐（使人脸在 landmark 输入空间方向稳定）。
4. 使用仿射变换从原图采样到 landmark 输入张量。

输出会保留 ROI 参数（中心、尺度、旋转角），供后处理逆变换使用。

## 4. Landmark 后处理

landmark 模型在 ROI 坐标系输出 `(x, y, z)`。

后处理包括：

1. 将 `(x, y)` 从 ROI 像素空间映射回原图像素空间（逆仿射）。
2. `z` 按与 `x` 相同尺度近似恢复到图像尺度。
3. 统一组装 `np.ndarray[N, 3]`：
   - 468 分支：`N=468`
   - refine 分支：`N=478`

最终输出：

- `landmarks_468: np.ndarray[468, 3]`
- `landmarks_478: np.ndarray[478, 3] | None`
- `face_rect`、`roi`、`confidence`

## 5. Native 对照评测

评测脚本：`scripts/eval_against_mediapipe.py`

严格使用 latest task API：

- native：`mediapipe.tasks.vision.FaceLandmarker`
- ported：`FaceMeshPipeline`

输入：

- `girl.jpg`
- `girl_profile.jpg`

评估指标（像素 L2）：

- `mean`
- `median`
- `p95`
- `max`

验收阈值：

- `mean <= 1.5`
- `p95 <= 3.0`

输出到 `outputs/`：

- 每张图一份 2x3 对比图（上 native，下 ported）
- 每张图一份 metrics JSON
- 汇总 `metrics_summary.json`

## 6. 可视化细节

每行 1x3：

1. 检测框 + 检测器关键点
2. 全部 landmark 散点
3. 五官与轮廓连线（眼睛、上下唇、鼻梁+鼻翼、眉毛、脸轮廓）

第三列采用 Catmull-Rom spline 生成平滑曲线，再用 OpenCV 抗锯齿折线绘制，减少折线锯齿感。

## 7. ONNX 路径说明

脚本：`scripts/convert_tflite_to_onnx.py`

用途：

- 导出 ONNX 以便调试中间张量与排查算子兼容问题
- 记录模型输入输出元信息（`artifacts/models/model_meta.json`）

当前主推理链路仍以 TFLite runtime 为准，以保证与 MediaPipe 原生行为一致性（尤其在 attention 模型算子兼容层面）。

## 8. 已知边界

- Step-1 固定 `max_num_faces=1`，不处理多人脸。
- 仅静态图像模式；视频时序平滑与跟踪不在本阶段范围。
- 在受限 macOS headless 环境下，native task API 可能遇到 OpenGL 初始化问题，建议在本机完整图形环境运行评测脚本。
