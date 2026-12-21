from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

from .tracker import iou
from .types import Detection

# COCO class ids this project cares about. COCO has no helmet class, so a
# base YOLO11 model can find riders and motorcycles but cannot judge
# helmets. That judgement needs a second, helmet-trained model feeding
# helmet/no_helmet detections into the same pipeline.
COCO_LABELS = {0: "person", 2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}


class OnnxYoloDetector:
    """YOLO11 detection through ONNX Runtime on CPU.

    Running the exported ONNX model avoids the full torch stack, which
    matters on small machines. Preprocessing is a plain letterbox, output
    decoding and NMS are implemented here so the whole path is readable.
    """

    def __init__(
        self,
        model_path: str | Path,
        confidence: float = 0.35,
        iou_threshold: float = 0.45,
        labels: dict[int, str] | None = None,
    ) -> None:
        import onnxruntime as ort

        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        options.inter_op_num_threads = 1
        self.session = ort.InferenceSession(
            str(model_path), sess_options=options, providers=["CPUExecutionProvider"]
        )
        self.input_name = self.session.get_inputs()[0].name
        shape = self.session.get_inputs()[0].shape
        # Static exports carry [1, 3, H, W]. Dynamic axes fall back to 640.
        self.input_h = shape[2] if isinstance(shape[2], int) else 640
        self.input_w = shape[3] if isinstance(shape[3], int) else 640
        self.confidence = confidence
        self.iou_threshold = iou_threshold
        self.labels = labels or COCO_LABELS

    def _letterbox(self, image: Image.Image) -> tuple[np.ndarray, float, int, int]:
        width, height = image.size
        scale = min(self.input_w / width, self.input_h / height)
        new_w, new_h = round(width * scale), round(height * scale)
        resized = image.resize((new_w, new_h), Image.BILINEAR)
        canvas = Image.new("RGB", (self.input_w, self.input_h), (114, 114, 114))
        pad_x = (self.input_w - new_w) // 2
        pad_y = (self.input_h - new_h) // 2
        canvas.paste(resized, (pad_x, pad_y))
        array = np.asarray(canvas, dtype=np.float32) / 255.0
        array = array.transpose(2, 0, 1)[None, ...]
        return np.ascontiguousarray(array), scale, pad_x, pad_y

    def detect(self, image: Image.Image) -> list[Detection]:
        tensor, scale, pad_x, pad_y = self._letterbox(image.convert("RGB"))
        output = self.session.run(None, {self.input_name: tensor})[0]
        # YOLO11 detection head: [1, 4 + num_classes, num_boxes]
        predictions = output[0].T
        boxes_xywh = predictions[:, :4]
        class_scores = predictions[:, 4:]
        class_ids = class_scores.argmax(axis=1)
        confidences = class_scores.max(axis=1)

        candidates: list[Detection] = []
        width, height = image.size
        for (cx, cy, w, h), class_id, conf in zip(
            boxes_xywh, class_ids, confidences
        ):
            if conf < self.confidence or int(class_id) not in self.labels:
                continue
            x1 = (cx - w / 2 - pad_x) / scale
            y1 = (cy - h / 2 - pad_y) / scale
            x2 = (cx + w / 2 - pad_x) / scale
            y2 = (cy + h / 2 - pad_y) / scale
            candidates.append(
                Detection(
                    label=self.labels[int(class_id)],
                    confidence=float(conf),
                    bbox=(
                        float(max(0.0, min(x1, width))),
                        float(max(0.0, min(y1, height))),
                        float(max(0.0, min(x2, width))),
                        float(max(0.0, min(y2, height))),
                    ),
                )
            )
        return self._nms(candidates)

    def detect_tiled(
        self, image: Image.Image, grid: tuple[int, int] = (3, 2), overlap: float = 0.25
    ) -> list[Detection]:
        """Run detection on overlapping tiles and merge the results.

        Riders in traffic footage are small. Shrinking a whole 1280x720
        frame into the model input loses most of them, while tiles keep
        each rider large enough to see. On the sample clip this finds
        several times more riders per frame, at several times the cost,
        which is why the pipeline runs it every few frames instead of
        every frame. See scripts/benchmark.py for measured numbers.
        """
        width, height = image.size
        cols, rows = grid
        tile_w = width / cols
        tile_h = height / rows
        pad_x = tile_w * overlap / 2
        pad_y = tile_h * overlap / 2
        merged: list[Detection] = []
        for row in range(rows):
            for col in range(cols):
                x0 = max(0, int(col * tile_w - pad_x))
                y0 = max(0, int(row * tile_h - pad_y))
                x1 = min(width, int((col + 1) * tile_w + pad_x))
                y1 = min(height, int((row + 1) * tile_h + pad_y))
                tile = image.crop((x0, y0, x1, y1))
                for det in self.detect(tile):
                    bx1, by1, bx2, by2 = det.bbox
                    merged.append(
                        Detection(
                            label=det.label,
                            confidence=det.confidence,
                            bbox=(bx1 + x0, by1 + y0, bx2 + x0, by2 + y0),
                            helmet=det.helmet,
                        )
                    )
        return self._nms(merged)

    def _nms(self, detections: list[Detection]) -> list[Detection]:
        kept: list[Detection] = []
        for det in sorted(detections, key=lambda d: d.confidence, reverse=True):
            if any(
                det.label == other.label
                and iou(det.bbox, other.bbox) > self.iou_threshold
                for other in kept
            ):
                continue
            kept.append(det)
        return kept
