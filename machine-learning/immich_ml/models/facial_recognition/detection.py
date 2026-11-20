import numpy as np
from immich_model.constants import FACE_DETECTION_SIZE as DET_SIZE
from numpy.typing import NDArray
from PIL import Image

from immich_ml.config import settings
from immich_ml.models.base import InferenceModel
from immich_ml.models.transforms import decode_pil, letterbox, normalize, widen
from immich_ml.schemas import FaceDetectionOptions, FaceDetectionOutput, ModelSource, ModelTask, ModelType, Shape
from immich_ml.sessions.policy import ShapePolicy

from ._ops import decode_scrfd, nms
from ._rotation import (
    ROTATION_ANGLES,
    RotationMergeResult,
    detections_to_original,
    merge_rotated_detections,
    rotate_image,
)


class FaceDetector(InferenceModel[FaceDetectionOptions]):
    depends = []
    identity = (ModelType.DETECTION, ModelTask.FACIAL_RECOGNITION)
    sources = (ModelSource.INSIGHTFACE,)
    shape_policy = ShapePolicy(dims=(Shape(batch=1, height=DET_SIZE, width=DET_SIZE),))

    def _detect(self, image: NDArray[np.uint8] | Image.Image, min_score: float) -> FaceDetectionOutput:
        session = self.session.for_shape(self.shape_policy.dims[0])
        canvas, scale = letterbox(image, DET_SIZE)
        blob: NDArray[np.float32] | NDArray[np.uint8] = (
            canvas[None]
            if session.normalizes_input
            else normalize(canvas.astype(np.float32), 127.5, 128).transpose(2, 0, 1)[None]
        )

        heads = [widen(head) for head in session.run(None, {session.get_inputs()[0].name: blob})]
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

    def _predict(
        self, inputs: NDArray[np.uint8] | Image.Image | bytes, options: FaceDetectionOptions
    ) -> FaceDetectionOutput:
        image = decode_pil(inputs)
        if not settings.face_rotations:
            return self._detect(image, options.min_score)
        return self._predict_rotations(np.asarray(image, dtype=np.uint8), options.min_score).faces
