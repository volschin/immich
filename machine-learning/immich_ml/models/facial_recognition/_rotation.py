from typing import Literal, cast

import numpy as np
from numpy.typing import NDArray

RotationAngle = Literal[0, 90, 180, 270]
ROTATION_ANGLES: tuple[RotationAngle, ...] = (0, 90, 180, 270)


def rotate_image(image: NDArray[np.uint8], angle: RotationAngle) -> NDArray[np.uint8]:
    return np.ascontiguousarray(np.rot90(image, k=angle // 90))


def points_to_original(
    points: NDArray[np.float32], angle: RotationAngle, *, width: int, height: int
) -> NDArray[np.float32]:
    if not np.isfinite(points).all():
        raise ValueError("Rotated face coordinates must be finite")
    x, y = points[..., 0], points[..., 1]
    result = np.empty_like(points, dtype=np.float32)
    if angle == 0:
        result[...] = points
    elif angle == 90:
        result[..., 0], result[..., 1] = width - 1 - y, x
    elif angle == 180:
        result[..., 0], result[..., 1] = width - 1 - x, height - 1 - y
    else:
        result[..., 0], result[..., 1] = y, height - 1 - x
    return result


def boxes_to_original(
    boxes: NDArray[np.float32], angle: RotationAngle, *, width: int, height: int
) -> NDArray[np.float32]:
    if not np.isfinite(boxes).all():
        raise ValueError("Rotated face coordinates must be finite")
    if boxes.shape[0] == 0:
        return boxes.copy()
    left, top, right, bottom = boxes.T
    if angle == 0:
        mapped = (left, top, right, bottom)
    elif angle == 90:
        mapped = (width - bottom, left, width - top, right)
    elif angle == 180:
        mapped = (width - right, height - bottom, width - left, height - top)
    else:
        mapped = (top, height - right, bottom, height - left)
    return np.column_stack(mapped).astype(np.float32)


def residual_eye_roll(landmarks: NDArray[np.float32]) -> NDArray[np.float32]:
    if not np.isfinite(landmarks).all():
        raise ValueError("Rotated face coordinates must be finite")
    delta = landmarks[:, 1] - landmarks[:, 0]
    return cast(
        NDArray[np.float32],
        np.abs(np.degrees(np.arctan2(delta[:, 1], delta[:, 0]))).astype(np.float32),
    )
