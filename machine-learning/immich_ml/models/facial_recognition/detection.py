import numpy as np
from numpy.typing import NDArray
from PIL import Image

from immich_ml.config import settings
from immich_ml.models.base import InferenceModel
from immich_ml.models.transforms import decode_pil, letterbox, normalize
from immich_ml.schemas import FaceDetectionOutput, ModelTask, ModelType

from ._ops import DET_SIZE, decode_scrfd, nms
from ._rotation import (
    ROTATION_ANGLES,
    RotationMergeResult,
    detections_to_original,
    merge_rotated_detections,
    rotate_image,
)


class FaceDetector(InferenceModel):
    depends = []
    identity = (ModelType.DETECTION, ModelTask.FACIAL_RECOGNITION)

    def _detect(self, image: NDArray[np.uint8] | Image.Image, min_score: float) -> FaceDetectionOutput:
        canvas, scale = letterbox(image, DET_SIZE)
        blob = normalize(canvas.astype(np.float32), mean=127.5, std=128).transpose(2, 0, 1)[None]

        input_name = self.session.get_inputs()[0].name
        heads = self.session.run(None, {input_name: blob})
        scores, boxes, kps = decode_scrfd(heads, DET_SIZE)

        candidates = scores >= min_score
        scores, boxes, kps = scores[candidates], boxes[candidates] / scale, kps[candidates] / scale
        keep = nms(boxes, scores)
        return {
            "boxes": boxes[keep].round(),
            "scores": scores[keep],
            "landmarks": kps[keep].reshape(-1, 5, 2),
        }

    def _predict_rotations(self, image: NDArray[np.uint8], min_score: float) -> RotationMergeResult:
        height, width = image.shape[:2]
        results = [
            detections_to_original(
                self._detect(rotate_image(image, angle), min_score),
                angle,
                width=width,
                height=height,
            )
            for angle in ROTATION_ANGLES
        ]
        return merge_rotated_detections(results)

    def _predict(self, inputs: NDArray[np.uint8] | bytes, minScore: float) -> FaceDetectionOutput:
        image = np.asarray(decode_pil(inputs), dtype=np.uint8)
        if not settings.face_rotations:
            return self._detect(image, minScore)
        return self._predict_rotations(image, minScore).faces
