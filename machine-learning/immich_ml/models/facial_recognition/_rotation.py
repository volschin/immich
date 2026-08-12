from dataclasses import dataclass
from typing import Literal, cast

import numpy as np
from numpy.typing import NDArray

from immich_ml.schemas import FaceDetectionOutput

from ._ops import nms

RotationAngle = Literal[0, 90, 180, 270]
ROTATION_ANGLES: tuple[RotationAngle, ...] = (0, 90, 180, 270)


@dataclass(frozen=True)
class OrientedDetections:
    angle: RotationAngle
    boxes: NDArray[np.float32]
    scores: NDArray[np.float32]
    landmarks: NDArray[np.float32]
    residual_rolls: NDArray[np.float32]


@dataclass(frozen=True)
class RotationMergeStats:
    selected_angles: tuple[RotationAngle, ...]
    safe_matches: int
    ambiguous_suppressed: int
    independent_faces: int


@dataclass(frozen=True)
class RotationMergeResult:
    faces: FaceDetectionOutput
    stats: RotationMergeStats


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


def _validate_detection_arrays(
    *,
    boxes: NDArray[np.float32],
    scores: NDArray[np.float32],
    landmarks: NDArray[np.float32],
    residual_rolls: NDArray[np.float32] | None = None,
) -> None:
    if (
        boxes.dtype != np.float32
        or scores.dtype != np.float32
        or landmarks.dtype != np.float32
        or (residual_rolls is not None and residual_rolls.dtype != np.float32)
    ):
        raise ValueError("Face detection arrays must use float32")

    if scores.ndim != 1:
        raise ValueError("Mismatched face detection arrays")
    count = scores.shape[0]
    if (
        boxes.shape != (count, 4)
        or landmarks.shape != (count, 5, 2)
        or (residual_rolls is not None and residual_rolls.shape != (count,))
    ):
        raise ValueError("Mismatched face detection arrays")

    if not (
        np.isfinite(boxes).all()
        and np.isfinite(scores).all()
        and np.isfinite(landmarks).all()
        and (residual_rolls is None or np.isfinite(residual_rolls).all())
    ):
        raise ValueError("Face detection arrays must be finite")


def validate_detections(result: OrientedDetections) -> None:
    _validate_detection_arrays(
        boxes=result.boxes,
        scores=result.scores,
        landmarks=result.landmarks,
        residual_rolls=result.residual_rolls,
    )


def detections_to_original(
    faces: FaceDetectionOutput, angle: RotationAngle, *, width: int, height: int
) -> OrientedDetections:
    _validate_detection_arrays(boxes=faces["boxes"], scores=faces["scores"], landmarks=faces["landmarks"])

    result = OrientedDetections(
        angle=angle,
        boxes=boxes_to_original(faces["boxes"], angle, width=width, height=height),
        scores=faces["scores"].copy(),
        landmarks=points_to_original(faces["landmarks"], angle, width=width, height=height),
        residual_rolls=residual_eye_roll(faces["landmarks"]),
    )
    validate_detections(result)
    return result


def box_iou(left: NDArray[np.float32], right: NDArray[np.float32]) -> float:
    x1, y1 = max(float(left[0]), float(right[0])), max(float(left[1]), float(right[1]))
    x2, y2 = min(float(left[2]), float(right[2])), min(float(left[3]), float(right[3]))
    intersection = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    left_area = max(0.0, float(left[2] - left[0])) * max(0.0, float(left[3] - left[1]))
    right_area = max(0.0, float(right[2] - right[0])) * max(0.0, float(right[3] - right[1]))
    union = left_area + right_area - intersection
    return intersection / union if union > 0.0 else 0.0


def center(box: NDArray[np.float32]) -> tuple[float, float]:
    return (float(box[0] + box[2]) / 2.0, float(box[1] + box[3]) / 2.0)


def contains(box: NDArray[np.float32], point: tuple[float, float]) -> bool:
    return float(box[0]) <= point[0] <= float(box[2]) and float(box[1]) <= point[1] <= float(box[3])


def boxes_overlap(left: NDArray[np.float32], right: NDArray[np.float32]) -> bool:
    return max(float(left[0]), float(right[0])) < min(float(left[2]), float(right[2])) and max(
        float(left[1]), float(right[1])
    ) < min(float(left[3]), float(right[3]))


def plausibly_same_face(left: NDArray[np.float32], right: NDArray[np.float32]) -> bool:
    return box_iou(left, right) > 0.4 or (
        boxes_overlap(left, right) and (contains(left, center(right)) or contains(right, center(left)))
    )


def merge_rotated_detections(results: list[OrientedDetections]) -> RotationMergeResult:
    for result in results:
        validate_detections(result)

    baselines = [result for result in results if result.angle == 0]
    if len(baselines) != 1:
        raise ValueError("Rotation results require a 0-degree baseline")
    baseline = baselines[0]

    groups: dict[int, list[tuple[OrientedDetections, int]]] = {
        index: [(baseline, index)] for index in range(len(baseline.scores))
    }
    pairs: list[tuple[float, float, int, int, int, int]] = []
    for result_index, result in enumerate(results):
        if result.angle == 0:
            continue
        for candidate_index in range(len(result.scores)):
            for baseline_index in range(len(baseline.scores)):
                baseline_box = baseline.boxes[baseline_index]
                candidate_box = result.boxes[candidate_index]
                overlap = box_iou(baseline_box, candidate_box)
                if plausibly_same_face(baseline_box, candidate_box):
                    pairs.append(
                        (
                            -overlap,
                            -float(result.scores[candidate_index]),
                            ROTATION_ANGLES.index(result.angle),
                            baseline_index,
                            result_index,
                            candidate_index,
                        )
                    )

    assigned: set[tuple[int, int]] = set()
    for _, _, _, baseline_index, result_index, candidate_index in sorted(pairs):
        key = (result_index, candidate_index)
        if key in assigned:
            continue
        groups[baseline_index].append((results[result_index], candidate_index))
        assigned.add(key)

    output_boxes: list[NDArray[np.float32]] = []
    output_scores: list[np.float32] = []
    output_landmarks: list[NDArray[np.float32]] = []
    selected_angles: list[RotationAngle] = []
    for baseline_index, group in groups.items():
        candidates = group[1:] if len(group) > 1 else group
        selected, selected_index = max(
            candidates,
            key=lambda item: (
                float(item[0].scores[item[1]]),
                -abs(float(item[0].residual_rolls[item[1]])),
                -ROTATION_ANGLES.index(item[0].angle),
            ),
        )
        output_boxes.append(selected.boxes[selected_index].copy())
        output_scores.append(selected.scores[selected_index])
        output_landmarks.append(selected.landmarks[selected_index].copy())
        selected_angles.append(selected.angle)

    independent: list[tuple[OrientedDetections, int]] = []
    for result_index, result in enumerate(results):
        if result.angle == 0:
            continue
        for candidate_index in range(len(result.scores)):
            if (result_index, candidate_index) in assigned:
                continue
            independent.append((result, candidate_index))

    independent.sort(
        key=lambda item: (
            -float(item[0].scores[item[1]]),
            ROTATION_ANGLES.index(item[0].angle),
            item[1],
        )
    )
    if independent:
        independent_boxes = np.stack([result.boxes[index] for result, index in independent]).astype(
            np.float32, copy=False
        )
        independent_scores = np.asarray([result.scores[index] for result, index in independent], dtype=np.float32)
        for keep_index in nms(independent_boxes, independent_scores):
            result, candidate_index = independent[int(keep_index)]
            output_boxes.append(result.boxes[candidate_index].copy())
            output_scores.append(result.scores[candidate_index])
            output_landmarks.append(result.landmarks[candidate_index].copy())
            selected_angles.append(result.angle)

    if output_boxes:
        faces: FaceDetectionOutput = {
            "boxes": np.stack(output_boxes).astype(np.float32, copy=False),
            "scores": np.asarray(output_scores, dtype=np.float32),
            "landmarks": np.stack(output_landmarks).astype(np.float32, copy=False),
        }
    else:
        faces = {
            "boxes": np.empty((0, 4), dtype=np.float32),
            "scores": np.empty((0,), dtype=np.float32),
            "landmarks": np.empty((0, 5, 2), dtype=np.float32),
        }

    return RotationMergeResult(
        faces=faces,
        stats=RotationMergeStats(
            selected_angles=tuple(selected_angles),
            safe_matches=len(assigned),
            ambiguous_suppressed=0,
            independent_faces=len(output_boxes) - len(baseline.scores),
        ),
    )
