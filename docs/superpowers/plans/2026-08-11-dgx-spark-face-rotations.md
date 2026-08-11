# DGX Spark Face Rotations Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add an opt-in 0/90/180/270-degree SCRFD ensemble to only the DGX Spark ML image while preserving every 0-degree bounding box and selecting the best safely associated landmarks for `antelopev2` recognition.

**Architecture:** Keep the existing detector and recognition contracts unchanged. Isolate orthogonal image and coordinate transforms plus the conservative merge policy in one internal rotation module; `FaceDetector` remains responsible for ONNX inference and calls that module only when `MACHINE_LEARNING_FACE_ROTATIONS=true`. A separate protected-corpus CLI compares baseline and candidate without touching an Immich database, and production remains out of scope until that evidence passes and receives separate authorization.

**Tech Stack:** Python 3.11/3.14, NumPy, Pillow, OpenCV, ONNX Runtime CUDA, Pydantic Settings, pytest, Ruff, mypy, Docker

## Global Constraints

- The implementation target is `machine-learning/Dockerfile.dgx-spark`; official standard images, the Immich server, web UI, API, database schema, and job controller must remain unchanged.
- `MACHINE_LEARNING_FACE_ROTATIONS` is a boolean, defaults to `false`, and only the DGX Spark Dockerfile sets it to `true`.
- The four inference orientations are exactly 0, 90, 180, and 270 degrees. Do not add arbitrary runtime angle configuration.
- Detection and recognition remain `antelopev2` with the live `minScore`, `maxDistance`, model artifacts, ONNX Runtime, and provider held fixed during comparison.
- The 0-degree path must retain its current output and exactly one session call when rotation is disabled.
- In rotation mode, every 0-degree bounding box must remain value-identical in the final result.
- A rotated candidate may donate score and landmarks only at IoU greater than `0.5`; uncertain mutual-center matches keep only the 0-degree detection.
- Each rotated candidate may belong to at most one 0-degree box; one 0-degree box may collect candidates from multiple orientations.
- A failure in any of the four inference or geometry stages fails the whole request; there is no silent 0-degree fallback.
- Existing NMS threshold, request schema, response schema, landmark order, recognition alignment, embedding shape, and score threshold remain unchanged.
- Private corpus images and raw per-file outputs must stay outside the repository. Only hashes, aggregate metrics, immutable identities, and the gate result are repository-safe.
- A successful implementation or protected-corpus run does not authorize Portainer changes, a live canary, a Face Detection Refresh, a database restore, or a PR/merge.
- Do not modify `machine-learning/uv.lock` or `machine-learning/uv.dgx-spark.lock`; the feature requires no new dependency.

## File Structure

- Modify `machine-learning/immich_ml/config.py`: add the default-off `face_rotations` setting.
- Create `machine-learning/immich_ml/models/facial_recognition/_rotation.py`: own orthogonal rotations, inverse coordinate transforms, eye-roll quality, conservative association, merge statistics, and cross-angle deduplication.
- Modify `machine-learning/immich_ml/models/facial_recognition/detection.py`: keep single-orientation SCRFD inference local and orchestrate four passes only when enabled.
- Create `machine-learning/test_face_rotations.py`: contain focused settings, geometry, merge, and detector-integration tests instead of expanding the already large `test_main.py`.
- Create `machine-learning/qualify_face_rotations.py`: run the frozen baseline/candidate comparison on a protected single-face and negative corpus without database access.
- Modify `machine-learning/Dockerfile.dgx-spark`: enable the feature only in the DGX Spark production environment.
- Verify unchanged `machine-learning/Dockerfile`: prove the standard image does not set the feature.

---

### Task 1: Default-off setting and DGX-only activation

**Files:**
- Modify: `machine-learning/immich_ml/config.py:45-80`
- Modify: `machine-learning/Dockerfile.dgx-spark:169-180`
- Create: `machine-learning/test_face_rotations.py`
- Verify unchanged: `machine-learning/Dockerfile`

**Interfaces:**
- Consumes: the existing `SettingsConfigDict(env_prefix="MACHINE_LEARNING_")` contract.
- Produces: `Settings.face_rotations: bool`; environment name `MACHINE_LEARNING_FACE_ROTATIONS`.

- [ ] **Step 1: Write failing settings tests**

Create `machine-learning/test_face_rotations.py`:

```python
from pytest import MonkeyPatch

from immich_ml.config import Settings


class TestFaceRotationSettings:
    def test_defaults_to_disabled(self, monkeypatch: MonkeyPatch) -> None:
        monkeypatch.delenv("MACHINE_LEARNING_FACE_ROTATIONS", raising=False)

        assert Settings().face_rotations is False

    def test_reads_enabled_environment_value(self, monkeypatch: MonkeyPatch) -> None:
        monkeypatch.setenv("MACHINE_LEARNING_FACE_ROTATIONS", "true")

        assert Settings().face_rotations is True

    def test_reads_disabled_environment_override(self, monkeypatch: MonkeyPatch) -> None:
        monkeypatch.setenv("MACHINE_LEARNING_FACE_ROTATIONS", "false")

        assert Settings().face_rotations is False
```

- [ ] **Step 2: Run the settings tests and verify the red state**

Run from `machine-learning/`:

```bash
uv run pytest test_face_rotations.py::TestFaceRotationSettings -v
```

Expected: all three tests fail with `AttributeError` because `Settings.face_rotations` does not exist.

- [ ] **Step 3: Add the minimal setting**

Add beside the existing model settings in `machine-learning/immich_ml/config.py`:

```python
class Settings(BaseSettings):
    max_batch_size: MaxBatchSize | None = None
    face_rotations: bool = False
    ocr_model_override: Literal["PP-OCRv6_medium"] | None = None
```

Do not add aliases, an angle list, model-specific behavior, or a server setting.

- [ ] **Step 4: Run the settings tests and verify the green state**

Run:

```bash
uv run pytest test_face_rotations.py::TestFaceRotationSettings -v
```

Expected: `3 passed`.

- [ ] **Step 5: Prove the activation is absent before editing the image**

Run from the repository root:

```bash
if rg -n 'MACHINE_LEARNING_FACE_ROTATIONS' machine-learning/Dockerfile.dgx-spark machine-learning/Dockerfile; then
  exit 1
fi
```

Expected: exit 0 with no matches.

- [ ] **Step 6: Enable rotations in the DGX Spark production stage**

Extend only the existing production `ENV` block in `machine-learning/Dockerfile.dgx-spark`:

```dockerfile
ENV TRANSFORMERS_CACHE=/cache \
    HF_HOME=/cache/hf-cache \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PATH="/opt/venv/bin:$PATH" \
    PYTHONPATH=/usr/src \
    DEVICE=cuda \
    VIRTUAL_ENV=/opt/venv \
    MACHINE_LEARNING_CACHE_FOLDER=/cache \
    MACHINE_LEARNING_OCR_MODEL_OVERRIDE=PP-OCRv6_medium \
    MACHINE_LEARNING_FACE_ROTATIONS=true
```

Do not add the variable to Compose, `.env`, the standard Dockerfile, or a server container.

- [ ] **Step 7: Verify target isolation**

Run from the repository root:

```bash
test "$(rg -l 'MACHINE_LEARNING_FACE_ROTATIONS=true' machine-learning/Dockerfile*)" = "machine-learning/Dockerfile.dgx-spark"
if rg -n 'MACHINE_LEARNING_FACE_ROTATIONS' machine-learning/Dockerfile; then
  exit 1
fi
```

Expected: exit 0; only `machine-learning/Dockerfile.dgx-spark` matches.

- [ ] **Step 8: Commit Task 1**

```bash
git add machine-learning/immich_ml/config.py machine-learning/Dockerfile.dgx-spark machine-learning/test_face_rotations.py
git commit -m "feat(ml): configure DGX face rotations"
```

---

### Task 2: Orthogonal image and coordinate geometry

**Files:**
- Create: `machine-learning/immich_ml/models/facial_recognition/_rotation.py`
- Modify: `machine-learning/test_face_rotations.py`

**Interfaces:**
- Produces: `RotationAngle`, `ROTATION_ANGLES`, `rotate_image`, `points_to_original`, `boxes_to_original`, and `residual_eye_roll`.
- Consumed by: Tasks 3-5.

- [ ] **Step 1: Write failing pure-geometry tests**

Append to `machine-learning/test_face_rotations.py`:

```python
import numpy as np
import pytest

from immich_ml.models.facial_recognition._rotation import (
    RotationAngle,
    boxes_to_original,
    points_to_original,
    residual_eye_roll,
    rotate_image,
)


class TestFaceRotationGeometry:
    @pytest.mark.parametrize(
        ("angle", "rotated", "expected"),
        [
            (0, [10.0, 20.0], [10.0, 20.0]),
            (90, [20.0, 109.0], [10.0, 20.0]),
            (180, [109.0, 59.0], [10.0, 20.0]),
            (270, [59.0, 10.0], [10.0, 20.0]),
        ],
    )
    def test_maps_points_to_original(
        self, angle: RotationAngle, rotated: list[float], expected: list[float]
    ) -> None:
        points = np.array([rotated], dtype=np.float32)

        result = points_to_original(points, angle, width=120, height=80)

        assert np.array_equal(result, np.array([expected], dtype=np.float32))

    def test_maps_box_corners_to_original(self) -> None:
        rotated = np.array([[20.0, 70.0, 40.0, 110.0]], dtype=np.float32)

        result = boxes_to_original(rotated, 90, width=120, height=80)

        assert np.array_equal(result, np.array([[10.0, 20.0, 50.0, 40.0]], dtype=np.float32))

    @pytest.mark.parametrize(("width", "height"), [(120, 80), (80, 120)])
    @pytest.mark.parametrize("angle", [0, 90, 180, 270])
    def test_inverse_points_match_actual_image_rotation(
        self, width: int, height: int, angle: RotationAngle
    ) -> None:
        image = np.zeros((height, width, 3), dtype=np.uint8)
        image[7, 11, 0] = 255
        rotated = rotate_image(image, angle)
        rows, columns = np.nonzero(rotated[..., 0])
        rotated_point = np.array([[columns.item(), rows.item()]], dtype=np.float32)

        result = points_to_original(rotated_point, angle, width=width, height=height)

        assert np.array_equal(result, np.array([[11.0, 7.0]], dtype=np.float32))

    @pytest.mark.parametrize("angle", [0, 90, 180, 270])
    def test_preserves_order_of_five_landmarks(self, angle: RotationAngle) -> None:
        original = [(11, 7), (31, 8), (21, 19), (14, 30), (29, 31)]
        image = np.zeros((80, 120, 3), dtype=np.uint8)
        for marker, (x, y) in enumerate(original, start=1):
            image[y, x, 0] = marker
        rotated = rotate_image(image, angle)
        rotated_points = []
        for marker in range(1, 6):
            rows, columns = np.nonzero(rotated[..., 0] == marker)
            rotated_points.append([columns.item(), rows.item()])

        result = points_to_original(
            np.asarray(rotated_points, dtype=np.float32), angle, width=120, height=80
        )

        assert np.array_equal(result, np.asarray(original, dtype=np.float32))

    @pytest.mark.parametrize("angle", [0, 90, 180, 270])
    def test_rotates_without_interpolation(self, angle: RotationAngle) -> None:
        image = np.arange(2 * 3 * 3, dtype=np.uint8).reshape(2, 3, 3)

        result = rotate_image(image, angle)

        assert result.flags.c_contiguous
        assert np.array_equal(np.sort(result.reshape(-1)), np.sort(image.reshape(-1)))

    def test_rejects_non_finite_transformed_points(self) -> None:
        with pytest.raises(ValueError, match="finite"):
            points_to_original(np.array([[np.nan, 2.0]], dtype=np.float32), 90, width=120, height=80)

    def test_measures_eye_line_roll(self) -> None:
        landmarks = np.array([[[10.0, 10.0], [20.0, 20.0], [15.0, 17.0], [12.0, 25.0], [18.0, 25.0]]])

        assert residual_eye_roll(landmarks).tolist() == pytest.approx([45.0])
```

- [ ] **Step 2: Run the geometry tests and verify collection fails**

Run:

```bash
uv run pytest test_face_rotations.py::TestFaceRotationGeometry -v
```

Expected: collection fails with `ModuleNotFoundError` for `_rotation`.

- [ ] **Step 3: Add the orthogonal image and point transforms**

Create `machine-learning/immich_ml/models/facial_recognition/_rotation.py` with these concrete interfaces:

```python
from typing import Literal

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
    delta = landmarks[:, 1] - landmarks[:, 0]
    return np.abs(np.degrees(np.arctan2(delta[:, 1], delta[:, 0]))).astype(np.float32)
```

Landmarks use pixel-center coordinates and therefore the inverse formulas contain `width - 1` / `height - 1`. Bounding boxes use continuous edge coordinates and therefore deliberately use `width` / `height` without `- 1`. Do not collapse both conventions into one helper and do not add arbitrary-angle image rotation to production code.

- [ ] **Step 4: Run the geometry tests and correct only formula defects**

Run:

```bash
uv run pytest test_face_rotations.py::TestFaceRotationGeometry -v
```

Expected: all parameter cases pass. If an expected coordinate is wrong, verify it manually against the continuous box-edge convention before changing either code or fixture.

- [ ] **Step 5: Run focused static checks**

Run:

```bash
uv run ruff format --check immich_ml/models/facial_recognition/_rotation.py test_face_rotations.py
uv run ruff check immich_ml/models/facial_recognition/_rotation.py test_face_rotations.py
uv run mypy --strict immich_ml/models/facial_recognition/_rotation.py
```

Expected: all commands exit 0. If only formatting differs, run `uv run ruff format` on the two named files and repeat all three commands.

- [ ] **Step 6: Commit Task 2**

```bash
git add machine-learning/immich_ml/models/facial_recognition/_rotation.py machine-learning/test_face_rotations.py
git commit -m "feat(ml): add orthogonal face geometry"
```

---

### Task 3: Conservative cross-orientation merge

**Files:**
- Modify: `machine-learning/immich_ml/models/facial_recognition/_rotation.py`
- Modify: `machine-learning/test_face_rotations.py`

**Interfaces:**
- Consumes: `FaceDetectionOutput` and existing `_ops.nms` with its default `0.4` threshold.
- Produces: `OrientedDetections`, `RotationMergeStats`, `RotationMergeResult`, `detections_to_original`, and `merge_rotated_detections`.
- Consumed by: Tasks 4-5.

**Grouping contract:** This is an anchored n:1 grouping, not 1:1 pairing. For one physical face, `A@90`, `A@180`, and `A@270` may all join `A@0`; each rotated row may join at most one baseline row. If one rotated row safely overlaps two baseline rows, assign it only to the highest-IoU baseline. Both baseline boxes remain in output, and the non-selected baseline keeps its own score and landmarks. If no 0-degree row exists for a physical face, its 90/180/270-degree rows enter the independent pool and cross-angle NMS selects one result.

- [ ] **Step 1: Write failing merge fixtures and tests**

Add imports and a small constructor to `machine-learning/test_face_rotations.py`:

```python
from immich_ml.models.facial_recognition._rotation import (
    OrientedDetections,
    merge_rotated_detections,
)


def oriented(
    angle: RotationAngle,
    boxes: list[list[float]],
    scores: list[float],
    marker: float,
    rolls: list[float] | None = None,
) -> OrientedDetections:
    count = len(boxes)
    landmarks = np.full((count, 5, 2), marker, dtype=np.float32)
    return OrientedDetections(
        angle=angle,
        boxes=np.asarray(boxes, dtype=np.float32).reshape(count, 4),
        scores=np.asarray(scores, dtype=np.float32),
        landmarks=landmarks,
        residual_rolls=np.asarray(rolls if rolls is not None else [0.0] * count, dtype=np.float32),
    )
```

Add these focused tests:

```python
class TestFaceRotationMerge:
    def test_safe_match_keeps_baseline_box_and_best_landmarks(self) -> None:
        result = merge_rotated_detections(
            [
                oriented(0, [[10, 10, 50, 50]], [0.80], marker=0),
                oriented(90, [[12, 12, 52, 52]], [0.95], marker=90),
            ]
        )

        assert result.faces["boxes"].tolist() == [[10, 10, 50, 50]]
        assert result.faces["scores"].tolist() == pytest.approx([0.95])
        assert np.all(result.faces["landmarks"] == 90)
        assert result.stats.selected_angles == (90,)
        assert result.stats.safe_matches == 1

    def test_one_baseline_collects_multiple_orientations(self) -> None:
        result = merge_rotated_detections(
            [
                oriented(0, [[10, 10, 50, 50]], [0.80], marker=0),
                oriented(90, [[11, 11, 51, 51]], [0.85], marker=90),
                oriented(180, [[12, 12, 52, 52]], [0.90], marker=180),
            ]
        )

        assert result.faces["boxes"].tolist() == [[10, 10, 50, 50]]
        assert np.all(result.faces["landmarks"] == 180)
        assert result.stats.safe_matches == 2

    def test_equal_score_prefers_lower_residual_roll(self) -> None:
        result = merge_rotated_detections(
            [
                oriented(0, [[10, 10, 50, 50]], [0.90], marker=0, rolls=[20]),
                oriented(90, [[11, 11, 51, 51]], [0.90], marker=90, rolls=[5]),
            ]
        )

        assert np.all(result.faces["landmarks"] == 90)

    def test_ambiguous_mutual_centers_keep_only_baseline(self) -> None:
        result = merge_rotated_detections(
            [
                oriented(0, [[0, 0, 100, 100]], [0.80], marker=0),
                oriented(90, [[30, 30, 130, 130]], [0.95], marker=90),
            ]
        )

        assert result.faces["boxes"].tolist() == [[0, 0, 100, 100]]
        assert np.all(result.faces["landmarks"] == 0)
        assert result.stats.ambiguous_suppressed == 1

    def test_independent_rotated_face_is_added(self) -> None:
        result = merge_rotated_detections(
            [
                oriented(0, [[0, 0, 40, 40]], [0.80], marker=0),
                oriented(90, [[100, 100, 150, 150]], [0.95], marker=90),
            ]
        )

        assert result.faces["boxes"].tolist() == [[0, 0, 40, 40], [100, 100, 150, 150]]
        assert result.stats.independent_faces == 1

    def test_cross_angle_nms_keeps_highest_independent_score(self) -> None:
        result = merge_rotated_detections(
            [
                oriented(0, [], [], marker=0),
                oriented(90, [[100, 100, 150, 150]], [0.85], marker=90),
                oriented(180, [[102, 102, 152, 152]], [0.95], marker=180),
            ]
        )

        assert result.faces["boxes"].tolist() == [[102, 102, 152, 152]]
        assert np.all(result.faces["landmarks"] == 180)

    def test_candidate_can_match_only_one_of_two_baselines(self) -> None:
        result = merge_rotated_detections(
            [
                oriented(0, [[0, 0, 30, 30], [0, 0, 30, 80]], [0.80, 0.79], marker=0),
                oriented(90, [[0, 0, 30, 50]], [0.95], marker=90),
            ]
        )

        assert result.stats.safe_matches == 1
        assert np.all(result.faces["landmarks"][0] == 0)
        assert np.all(result.faces["landmarks"][1] == 90)
```

- [ ] **Step 2: Run merge tests and verify the red state**

Run:

```bash
uv run pytest test_face_rotations.py::TestFaceRotationMerge -v
```

Expected: collection fails because the result and merge types do not exist.

- [ ] **Step 3: Add explicit result and statistics types**

Add to `_rotation.py`:

```python
from dataclasses import dataclass

from immich_ml.schemas import FaceDetectionOutput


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


def detections_to_original(
    faces: FaceDetectionOutput, angle: RotationAngle, *, width: int, height: int
) -> OrientedDetections:
    return OrientedDetections(
        angle=angle,
        boxes=boxes_to_original(faces["boxes"], angle, width=width, height=height),
        scores=faces["scores"].copy(),
        landmarks=points_to_original(faces["landmarks"], angle, width=width, height=height),
        residual_rolls=residual_eye_roll(faces["landmarks"]),
    )
```

Validate array counts and shapes at the start of `detections_to_original`; raise `ValueError` when boxes, scores, landmarks, or roll counts disagree.

- [ ] **Step 4: Implement the conservative association in the declared order**

Implement `merge_rotated_detections(results: list[OrientedDetections]) -> RotationMergeResult` with this exact flow:

```python
def merge_rotated_detections(results: list[OrientedDetections]) -> RotationMergeResult:
    baseline = next(result for result in results if result.angle == 0)
    groups: dict[int, list[tuple[OrientedDetections, int]]] = {
        index: [(baseline, index)] for index in range(len(baseline.scores))
    }
    pairs: list[tuple[float, float, int, int, int, int]] = []
    for result_index, result in enumerate(results):
        if result.angle == 0:
            continue
        for candidate_index in range(len(result.scores)):
            for baseline_index in range(len(baseline.scores)):
                overlap = box_iou(baseline.boxes[baseline_index], result.boxes[candidate_index])
                if overlap > 0.5:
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
```

Add small private helpers with typed signatures:

```python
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


def mutually_contains_centers(left: NDArray[np.float32], right: NDArray[np.float32]) -> bool:
    return contains(left, center(right)) and contains(right, center(left))
```

For each baseline group, select `max(group, key=(score, -abs(residual_roll), -angle_order))`, copy its score and landmarks, and always copy the baseline box. For each unassigned candidate:

1. suppress it as ambiguous when any baseline box mutually contains centers with it;
2. otherwise add it to the independent pool;
3. sort the independent pool by descending score, then fixed angle order and face index;
4. run the existing `nms` once over that pool using its unchanged default threshold;
5. append retained independent box, score, and landmarks after all baseline rows.

Return empty arrays with exact shapes `(0, 4)`, `(0,)`, and `(0, 5, 2)` when no faces exist. Return all arrays as `float32`. Populate `selected_angles` in final face order and count every safe assignment, ambiguous suppression, and retained independent face.

- [ ] **Step 5: Run merge tests and verify the green state**

Run:

```bash
uv run pytest test_face_rotations.py::TestFaceRotationMerge -v
```

Expected: all merge tests pass, including the many-orientations-to-one-baseline case and the two-nearby-baselines case.

- [ ] **Step 6: Add validation cases for malformed arrays and missing baseline**

Add:

```python
def test_requires_exactly_one_baseline(self) -> None:
    with pytest.raises(ValueError, match="require a 0-degree baseline"):
        merge_rotated_detections([oriented(90, [[0, 0, 20, 20]], [0.9], marker=90)])

def test_rejects_mismatched_detection_rows(self) -> None:
    malformed = OrientedDetections(
        angle=0,
        boxes=np.zeros((1, 4), dtype=np.float32),
        scores=np.zeros((0,), dtype=np.float32),
        landmarks=np.zeros((1, 5, 2), dtype=np.float32),
        residual_rolls=np.zeros((1,), dtype=np.float32),
    )

    with pytest.raises(ValueError, match="Mismatched face detection arrays"):
        merge_rotated_detections([malformed])
```

At the start of the merge, require exactly one angle-0 result and validate every result with:

```python
def validate_detections(result: OrientedDetections) -> None:
    count = len(result.scores)
    if (
        result.boxes.shape != (count, 4)
        or result.landmarks.shape != (count, 5, 2)
        or result.residual_rolls.shape != (count,)
    ):
        raise ValueError("Mismatched face detection arrays")
```

Raise `ValueError("Rotation results require a 0-degree baseline")` unless the list contains exactly one baseline. Do not add recovery or array coercion.

- [ ] **Step 7: Run Task 3 tests and static checks**

Run:

```bash
uv run pytest test_face_rotations.py::TestFaceRotationGeometry test_face_rotations.py::TestFaceRotationMerge -v
uv run ruff format --check immich_ml/models/facial_recognition/_rotation.py test_face_rotations.py
uv run ruff check immich_ml/models/facial_recognition/_rotation.py test_face_rotations.py
uv run mypy --strict immich_ml/models/facial_recognition/_rotation.py
```

Expected: every command exits 0.

- [ ] **Step 8: Commit Task 3**

```bash
git add machine-learning/immich_ml/models/facial_recognition/_rotation.py machine-learning/test_face_rotations.py
git commit -m "feat(ml): merge rotated face detections"
```

---

### Task 4: Four-pass detector integration and hard failure

**Files:**
- Modify: `machine-learning/immich_ml/models/facial_recognition/detection.py:1-31`
- Modify: `machine-learning/test_face_rotations.py`

**Interfaces:**
- Consumes: `settings.face_rotations`, `ROTATION_ANGLES`, `rotate_image`, `detections_to_original`, and `merge_rotated_detections`.
- Produces: `FaceDetector._detect(image, min_score) -> FaceDetectionOutput` and `FaceDetector._predict_rotations(image, min_score) -> RotationMergeResult`; the public `predict` response remains `FaceDetectionOutput`.

- [ ] **Step 1: Add an empty SCRFD-session fixture**

Append to `test_face_rotations.py`:

```python
from types import SimpleNamespace
from unittest import mock

from PIL import Image
from pytest_mock import MockerFixture

from immich_ml.config import settings
from immich_ml.models.facial_recognition.detection import FaceDetector


def empty_scrfd_heads() -> list[np.ndarray]:
    counts = [(640 // stride) ** 2 * 2 for stride in (8, 16, 32)]
    return [
        np.zeros((count, channels), dtype=np.float32)
        for channels in (1, 4, 10)
        for count in counts
    ]


def detector_with_session(mocker: MockerFixture) -> tuple[FaceDetector, mock.Mock]:
    mocker.patch.object(FaceDetector, "load")
    detector = FaceDetector("antelopev2", cache_dir="test_cache")
    session = mock.Mock()
    session.get_inputs.return_value = [SimpleNamespace(name="input.1")]
    session.run.return_value = empty_scrfd_heads()
    detector.session = session
    return detector, session
```

- [ ] **Step 2: Write failing integration tests**

Add:

```python
class TestFaceRotationDetector:
    def test_disabled_path_runs_session_once(self, mocker: MockerFixture) -> None:
        mocker.patch.object(settings, "face_rotations", False)
        detector, session = detector_with_session(mocker)

        result = detector.predict(Image.new("RGB", (320, 240)), minScore=0.7)

        assert session.run.call_count == 1
        assert result["boxes"].shape == (0, 4)

    def test_enabled_path_runs_all_four_orientations(self, mocker: MockerFixture) -> None:
        mocker.patch.object(settings, "face_rotations", True)
        detector, session = detector_with_session(mocker)

        result = detector.predict(Image.new("RGB", (320, 240)), minScore=0.7)

        assert session.run.call_count == 4
        assert result["boxes"].shape == (0, 4)

    def test_enabled_path_decodes_input_once(self, mocker: MockerFixture) -> None:
        mocker.patch.object(settings, "face_rotations", True)
        decode = mocker.patch(
            "immich_ml.models.facial_recognition.detection.decode_pil",
            return_value=Image.new("RGB", (320, 240)),
        )
        detector, _ = detector_with_session(mocker)

        detector.predict(b"image", minScore=0.7)

        decode.assert_called_once_with(b"image")

    def test_rotated_inference_error_has_no_baseline_fallback(self, mocker: MockerFixture) -> None:
        mocker.patch.object(settings, "face_rotations", True)
        detector, session = detector_with_session(mocker)
        session.run.side_effect = [empty_scrfd_heads(), empty_scrfd_heads(), RuntimeError("rotation failed")]

        with pytest.raises(RuntimeError, match="rotation failed"):
            detector.predict(Image.new("RGB", (320, 240)), minScore=0.7)

        assert session.run.call_count == 3
```

- [ ] **Step 3: Run integration tests and verify the red state**

Run:

```bash
uv run pytest test_face_rotations.py::TestFaceRotationDetector -v
```

Expected: the disabled test may pass from existing behavior; enabled tests fail because only one inference is performed and `_predict_rotations` does not exist.

- [ ] **Step 4: Extract the existing one-orientation detector without changing it**

Refactor `FaceDetector` so the current body becomes:

```python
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
```

Use Python parameter name `min_score` only internally; the public `_predict(..., minScore: float)` remains compatible with the server request.

- [ ] **Step 5: Orchestrate the four rotations behind the setting**

Add:

```python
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
```

Import `Image` for the `_detect` annotation, `settings`, and the declared rotation interfaces. Do not catch exceptions around the list comprehension.

- [ ] **Step 6: Run integration tests and existing face tests**

Run:

```bash
uv run pytest test_face_rotations.py::TestFaceRotationDetector test_main.py::TestFaceRecognition -v
```

Expected: all selected tests pass. Existing detection scaling, NMS, recognition alignment, empty-face return, and batching tests remain green.

- [ ] **Step 7: Run all rotation tests and static checks**

Run:

```bash
uv run pytest test_face_rotations.py -v
uv run ruff format --check immich_ml/models/facial_recognition test_face_rotations.py
uv run ruff check immich_ml/models/facial_recognition test_face_rotations.py
uv run mypy --strict immich_ml/models/facial_recognition
```

Expected: every command exits 0.

- [ ] **Step 8: Commit Task 4**

```bash
git add machine-learning/immich_ml/models/facial_recognition/detection.py \
  machine-learning/immich_ml/models/facial_recognition/_rotation.py \
  machine-learning/test_face_rotations.py
git commit -m "feat(ml): detect faces across rotations"
```

---

### Task 5: Protected database-free qualification CLI

**Files:**
- Create: `machine-learning/qualify_face_rotations.py`
- Modify: `machine-learning/test_face_rotations.py`

**Interfaces:**
- Consumes: `FaceDetector`, `FaceRecognizer`, `settings.face_rotations`, `RotationMergeStats`, a protected `positive/` and `negative/` directory, `minScore`, and `maxDistance`.
- Produces: an aggregate JSON result with artifact hashes, per-angle metrics, performance, merge statistics, gate decisions, and terminal status; no image path or raw embedding is emitted.

- [ ] **Step 1: Write failing metric and privacy tests**

Add to `test_face_rotations.py`:

```python
from pathlib import Path

from qualify_face_rotations import (
    corpus_files,
    cosine_distance,
    cuda_gate,
    require_protected_directory,
    summarize_gates,
    validate_public_result,
)


class TestFaceRotationQualification:
    def test_cosine_distance(self) -> None:
        assert cosine_distance(np.array([1.0, 0.0]), np.array([1.0, 0.0])) == pytest.approx(0.0)
        assert cosine_distance(np.array([1.0, 0.0]), np.array([0.0, 1.0])) == pytest.approx(1.0)

    def test_rejects_group_readable_corpus(self, tmp_path: Path) -> None:
        tmp_path.chmod(0o750)

        with pytest.raises(PermissionError, match="0700"):
            require_protected_directory(tmp_path)

    def test_accepts_only_complete_gate_set(self) -> None:
        gates = {
            "baseline_reproduced": True,
            "baseline_boxes_preserved": True,
            "recall_non_regression": True,
            "recall_improved": True,
            "negative_false_positives_non_regression": True,
            "embedding_non_regression": True,
            "candidate_only_embeddings_within_max_distance": True,
            "runtime_stable": True,
            "cuda_used": True,
        }

        assert summarize_gates(gates) == "eligible"
        gates["recall_non_regression"] = False
        assert summarize_gates(gates) == "ineligible"
```

- [ ] **Step 2: Run qualification tests and verify collection fails**

Run:

```bash
uv run pytest test_face_rotations.py::TestFaceRotationQualification -v
```

Expected: collection fails with `ModuleNotFoundError: No module named 'qualify_face_rotations'`.

- [ ] **Step 3: Create the CLI foundation and fail-closed gate result**

Create `machine-learning/qualify_face_rotations.py` with these concrete foundations:

```python
from __future__ import annotations

import argparse
import hashlib
import os
import stat
import subprocess
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator, Literal

import numpy as np
import orjson
from PIL import Image

from immich_ml.config import settings
from immich_ml.models.facial_recognition.detection import FaceDetector
from immich_ml.models.facial_recognition._rotation import RotationMergeResult
from immich_ml.models.facial_recognition.recognition import FaceRecognizer
from immich_ml.schemas import FaceDetectionOutput

CORPUS_ANGLES = (0, 30, 45, 60, 90, 135, 180, 270)
NEGATIVE_ANGLES = (0, 90, 180, 270)
EXPECTED_PROVIDER = "CUDAExecutionProvider"


def cosine_distance(left: np.ndarray, right: np.ndarray) -> float:
    denominator = float(np.linalg.norm(left) * np.linalg.norm(right))
    if denominator == 0:
        raise ValueError("Embedding norm must be non-zero")
    return 1.0 - float(np.dot(left, right) / denominator)


def require_protected_directory(path: Path) -> None:
    if not path.is_dir() or stat.S_IMODE(path.stat().st_mode) != 0o700:
        raise PermissionError(f"Protected corpus directory must exist with mode 0700: {path}")


def summarize_gates(gates: dict[str, bool]) -> Literal["eligible", "ineligible"]:
    required = {
        "baseline_reproduced",
        "baseline_boxes_preserved",
        "recall_non_regression",
        "recall_improved",
        "negative_false_positives_non_regression",
        "embedding_non_regression",
        "candidate_only_embeddings_within_max_distance",
        "runtime_stable",
        "cuda_used",
    }
    if set(gates) != required:
        raise ValueError("Qualification gate set is incomplete")
    return "eligible" if all(gates.values()) else "ineligible"


@contextmanager
def configured_face_rotations(enabled: bool) -> Iterator[None]:
    original = settings.face_rotations
    settings.face_rotations = enabled
    try:
        yield
    finally:
        settings.face_rotations = original


def paired_detections(
    detector: FaceDetector, image: np.ndarray, min_score: float
) -> tuple[FaceDetectionOutput, RotationMergeResult]:
    with configured_face_rotations(False):
        baseline = detector.predict(image, minScore=min_score)
    with configured_face_rotations(True):
        candidate = detector._predict_rotations(image, min_score)
    return baseline, candidate


def cuda_process_memory_mib() -> int | None:
    completed = subprocess.run(
        [
            "nvidia-smi",
            "--query-compute-apps=pid,used_gpu_memory",
            "--format=csv,noheader,nounits",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    current_pid = str(os.getpid())
    for line in completed.stdout.splitlines():
        pid, memory = (field.strip() for field in line.split(",", maxsplit=1))
        if pid == current_pid:
            return int(memory)
    return None


def cuda_gate(provider_sets: list[list[str]], memory_mib: int | None) -> bool:
    return bool(
        memory_mib is not None
        and memory_mib > 0
        and len(provider_sets) == 2
        and all(providers and providers[0] == EXPECTED_PROVIDER for providers in provider_sets)
    )


def validate_public_result(value: object) -> None:
    forbidden = {"path", "filename", "embedding", "boundingBox", "pixels"}
    pending = [value]
    while pending:
        current = pending.pop()
        if isinstance(current, dict):
            keys = {str(key) for key in current}
            blocked = keys & forbidden
            if blocked:
                raise ValueError(f"Sensitive result keys are forbidden: {sorted(blocked)}")
            pending.extend(current.values())
        elif isinstance(current, list):
            pending.extend(current)
```

The `cuda_used` gate is true only if both loaded ORT sessions report `CUDAExecutionProvider` as their first effective provider and `cuda_process_memory_mib()` observes the qualification process with positive GPU memory after the measured inference loop. Provider availability by itself must never satisfy the gate.

- [ ] **Step 4: Add frozen input discovery and image hashing**

Implement:

```python
def corpus_files(root: Path, folder: str, expected: int) -> list[Path]:
    files = sorted(path for path in (root / folder).iterdir() if path.suffix.lower() in {".jpg", ".jpeg", ".png"})
    if len(files) != expected:
        raise ValueError(f"Expected exactly {expected} {folder} images, found {len(files)}")
    return files


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def rotated_image(image: Image.Image, angle: int) -> Image.Image:
    return image.convert("RGB").rotate(
        angle,
        resample=Image.Resampling.BICUBIC,
        expand=True,
        fillcolor=(0, 0, 0),
    )
```

Require exactly 10 images under `positive/` and 10 under `negative/`. Reject an upright positive source unless baseline returns exactly one face; this keeps ground truth unambiguous without committing annotations.

Die Provenienzprüfung bleibt verhältnismäßig: Vor und nach der Messung werden die Mitgliedschaft und der Inhalt des gewöhnlich verwendeten Korpus sowie die normalerweise geladenen Modelldateien verglichen. Nicht erforderlich sind adversariale Same-User-Swap-/Restore-Garantien, Symlink-/Inode-Garantien, Garantien gegen Concurrent Writer oder benutzerdefinierte byte-backed-Session-Garantien.

- [ ] **Step 5: Implement the unchanged-runtime A/B loop**

Create one `FaceDetector(args.model)` and one `FaceRecognizer(args.model)`, load them once, and freeze the model hashes before measurement. For every positive source:

1. set `settings.face_rotations=False` and obtain the single upright reference embedding;
2. generate each `CORPUS_ANGLES` image in memory;
3. call `paired_detections` so baseline and candidate receive the same decoded `uint8` array in that order;
4. retain the candidate's `RotationMergeStats`;
5. pass each result through the unchanged `FaceRecognizer`;
6. select the output with minimum cosine distance to the upright reference;
7. record detection count, recovered identity at `distance <= maxDistance`, nearest distance, elapsed detector/total time, and only aggregate merge statistics.

For negatives, record only detection counts and timings for baseline and candidate. Restore the original `settings.face_rotations` value in `finally`.

Nach Abschluss der vollständigen Messschleife werden die Providerlisten beider geladenen ONNX-Runtime-Sessions erneut gelesen. Der erwartete Provider ist intern fest als `EXPECTED_PROVIDER = "CUDAExecutionProvider"` definiert und nicht per CLI konfigurierbar. `cuda_used` ist nur dann `true`, wenn beide Listen diesen Provider an erster Stelle enthalten und der aktuelle Qualifikationsprozess positive GPU-Speicherbelegung hatte. Die normale Immich-ORT-CPU-Fallback-Kette wird nicht deaktiviert oder durch einen künstlichen CUDA-Zwang ersetzt; ein finaler CPU-only-Providerzustand ist ein gültiger, aber `ineligible`-Lauf.

The result object must contain:

```python
result = {
    "schema": "immich-face-rotations-v1",
    "retrieved_at_utc": timestamp,
    "model": args.model,
    "min_score": args.min_score,
    "max_distance": args.max_distance,
    "positive_count": 10,
    "negative_count": 10,
    "file_sha256": sorted(file_hashes),
    "artifact_sha256": {"detection": detection_hash, "recognition": recognition_hash},
    "provider": providers,
    "angles": per_angle_aggregates,
    "negative_false_positives": negative_aggregates,
    "merge": merge_aggregates,
    "performance": performance_aggregates,
    "gates": gates,
    "status": summarize_gates(gates),
}
```

Do not include filenames, directory paths, pixels, crops, bounding boxes, raw scores, raw embeddings, or per-image metrics in the JSON.

- [ ] **Step 6: Add an exact CLI contract and atomic output**

Use arguments:

```python
parser.add_argument("--corpus", type=Path, required=True)
parser.add_argument("--output", type=Path, required=True)
parser.add_argument("--model", default="antelopev2")
parser.add_argument("--min-score", type=float, required=True)
parser.add_argument("--max-distance", type=float, required=True)
```

Require the corpus directory and output parent to be mode `0700`. Validate and write the result atomically with:

```python
validate_public_result(result)
payload = orjson.dumps(result, option=orjson.OPT_INDENT_2 | orjson.OPT_SORT_KEYS)
temporary = args.output.with_suffix(args.output.suffix + ".tmp")
try:
    temporary.write_bytes(payload)
    temporary.chmod(0o600)
    os.replace(temporary, args.output)
finally:
    temporary.unlink(missing_ok=True)
args.output.chmod(0o600)
raise SystemExit(0 if result["status"] == "eligible" else 1)
```

Exit `0` only for `eligible`; exit `1` for `ineligible`; raise on invalid provenance, corpus, or measurement.

- [ ] **Step 7: Add deterministic tests for pairing, restoration, gates, and redaction**

Add a fake that bypasses model loading and records the exact array object passed to both modes:

```python
from typing import cast

from immich_ml.models.facial_recognition.detection import FaceDetector
from immich_ml.models.facial_recognition._rotation import (
    RotationMergeResult,
    RotationMergeStats,
)
from immich_ml.schemas import FaceDetectionOutput
from qualify_face_rotations import configured_face_rotations, paired_detections


def empty_faces() -> FaceDetectionOutput:
    return {
        "boxes": np.empty((0, 4), dtype=np.float32),
        "scores": np.empty((0,), dtype=np.float32),
        "landmarks": np.empty((0, 5, 2), dtype=np.float32),
    }


class RecordingDetector:
    def __init__(self, *, fail_candidate: bool = False) -> None:
        self.fail_candidate = fail_candidate
        self.calls: list[tuple[bool, np.ndarray]] = []

    def predict(self, image: np.ndarray, *, minScore: float) -> FaceDetectionOutput:
        self.calls.append((settings.face_rotations, image))
        return empty_faces()

    def _predict_rotations(self, image: np.ndarray, min_score: float) -> RotationMergeResult:
        self.calls.append((settings.face_rotations, image))
        if self.fail_candidate:
            raise RuntimeError("candidate failed")
        return RotationMergeResult(
            faces=empty_faces(),
            stats=RotationMergeStats((), 0, 0, 0),
        )


def test_paired_detections_reuses_exact_input_in_fixed_order() -> None:
    detector = RecordingDetector()
    image = np.zeros((16, 16, 3), dtype=np.uint8)

    paired_detections(cast(FaceDetector, detector), image, 0.7)

    assert [enabled for enabled, _ in detector.calls] == [False, True]
    assert detector.calls[0][1] is image
    assert detector.calls[1][1] is image


def test_paired_detections_restores_setting_after_failure(monkeypatch: MonkeyPatch) -> None:
    monkeypatch.setattr(settings, "face_rotations", False)
    detector = RecordingDetector(fail_candidate=True)

    with pytest.raises(RuntimeError, match="candidate failed"):
        paired_detections(
            cast(FaceDetector, detector), np.zeros((16, 16, 3), dtype=np.uint8), 0.7
        )

    assert settings.face_rotations is False
```

Add direct assertions for these remaining cases:

```python
def test_corpus_files_rejects_wrong_count(tmp_path: Path) -> None:
    positive = tmp_path / "positive"
    positive.mkdir()
    for index in range(9):
        Image.new("RGB", (16, 16)).save(positive / f"{index}.png")

    with pytest.raises(ValueError, match="Expected exactly 10 positive images, found 9"):
        corpus_files(tmp_path, "positive", 10)


def test_cosine_distance_rejects_zero_norm() -> None:
    with pytest.raises(ValueError, match="non-zero"):
        cosine_distance(np.zeros(2), np.ones(2))


@pytest.mark.parametrize("sensitive", ["path", "filename", "embedding", "boundingBox", "pixels"])
def test_public_result_rejects_sensitive_keys(sensitive: str) -> None:
    with pytest.raises(ValueError, match="Sensitive result keys"):
        validate_public_result({"safe": [{sensitive: "private"}]})


@pytest.mark.parametrize("memory", [None, 0])
def test_cuda_gate_requires_positive_current_process_allocation(memory: int | None) -> None:
    assert cuda_gate([["CUDAExecutionProvider"]], memory) is False


def test_cuda_gate_requires_cuda_provider_first_for_both_models() -> None:
    assert (
        cuda_gate(
            [["CUDAExecutionProvider", "CPUExecutionProvider"], ["CPUExecutionProvider"]],
            1024,
        )
        is False
    )


def test_cuda_gate_never_accepts_cpu_first_with_positive_memory() -> None:
    assert cuda_gate([["CPUExecutionProvider"], ["CPUExecutionProvider"]], 1024) is False


def test_gate_set_rejects_missing_or_additional_key() -> None:
    complete = {
        "baseline_reproduced": True,
        "baseline_boxes_preserved": True,
        "recall_non_regression": True,
        "recall_improved": True,
        "negative_false_positives_non_regression": True,
        "embedding_non_regression": True,
        "candidate_only_embeddings_within_max_distance": True,
        "runtime_stable": True,
        "cuda_used": True,
    }
    for malformed in ({key: value for key, value in complete.items() if key != "cuda_used"}, complete | {"x": True}):
        with pytest.raises(ValueError, match="incomplete"):
            summarize_gates(malformed)
```

Create any image fixtures as generated 16×16 RGB files under pytest's temporary directory with mode `0700`; do not download a model or use private corpus data in unit tests.

- [ ] **Step 8: Run Task 5 tests and static checks**

Run:

```bash
uv run pytest test_face_rotations.py::TestFaceRotationQualification -v
uv run ruff format --check qualify_face_rotations.py test_face_rotations.py
uv run ruff check qualify_face_rotations.py test_face_rotations.py
uv run mypy --strict qualify_face_rotations.py
```

Expected: every command exits 0.

- [ ] **Step 9: Commit Task 5**

```bash
git add machine-learning/qualify_face_rotations.py machine-learning/test_face_rotations.py
git commit -m "test(ml): add face rotation qualification"
```

---

### Task 6: Full local verification and sealed DGX candidate

**Files:**
- Verify: all files changed in Tasks 1-5
- Verify unchanged: `machine-learning/uv.lock`, `machine-learning/uv.dgx-spark.lock`, `machine-learning/Dockerfile`, `server/`, `web/`
- Produce outside repository: protected corpus result and immutable local image identity

**Interfaces:**
- Consumes: committed implementation, target Dockerfile, protected corpus, and the live configuration values copied manually into the qualification invocation.
- Produces: fresh automated-test evidence, a content-addressed candidate image, and an `eligible` or `ineligible` protected-corpus result. It produces no production mutation.

- [ ] **Step 1: Verify the intended source delta**

Run from the repository root:

```bash
git diff --check
git status --short
git diff --name-only origin/main...HEAD
diff -u \
  <(printf '%s\n' \
    docs/superpowers/plans/2026-08-11-dgx-spark-face-rotations.md \
    docs/superpowers/research/2026-08-11-rotationsrobuste-gesichtserkennung.md \
    docs/superpowers/specs/2026-08-11-dgx-spark-face-rotations-design.md \
    machine-learning/Dockerfile.dgx-spark \
    machine-learning/immich_ml/config.py \
    machine-learning/immich_ml/models/facial_recognition/_rotation.py \
    machine-learning/immich_ml/models/facial_recognition/detection.py \
    machine-learning/qualify_face_rotations.py \
    machine-learning/test_face_rotations.py) \
  <(git diff --name-only origin/main...HEAD | LC_ALL=C sort)
git diff --exit-code origin/main...HEAD -- machine-learning/uv.lock machine-learning/uv.dgx-spark.lock machine-learning/Dockerfile server web
```

Expected: exactly the preapproved research report, spec/plan, and files declared by Tasks 1-5 differ; the exact allowlist comparison and both lockfiles, the standard Dockerfile, server, and web checks exit 0.

- [ ] **Step 2: Run focused red-green regression evidence one final time**

Run from `machine-learning/`:

```bash
uv run pytest test_face_rotations.py test_main.py::TestFaceRecognition -v
```

Expected: all selected tests pass with zero failures.

- [ ] **Step 3: Run the repository-owned ML gate**

Run from `machine-learning/`:

```bash
mise run ci-unit
```

Expected: locked CPU install, Ruff formatting, Ruff lint, strict mypy, and the complete pytest suite all exit 0. The upstream repository CI status is informational only and is not a substitute for this local gate.

- [ ] **Step 4: Verify Dockerfile isolation again**

Run from the repository root:

```bash
test "$(rg -l 'MACHINE_LEARNING_FACE_ROTATIONS=true' machine-learning/Dockerfile*)" = "machine-learning/Dockerfile.dgx-spark"
if rg -n 'MACHINE_LEARNING_FACE_ROTATIONS' machine-learning/Dockerfile; then
  exit 1
fi
```

Expected: exit 0.

- [ ] **Step 5: Build the candidate without using a mutable final identity**

Run only on a host capable of building the ARM64 DGX Spark CUDA image:

```bash
candidate_revision=$(git rev-parse --verify HEAD)
candidate_image="immich-ml-dgx-spark:face-rotations-${candidate_revision:0:12}"
docker build --file machine-learning/Dockerfile.dgx-spark --tag "$candidate_image" machine-learning
docker image inspect "$candidate_image" --format '{{.Id}} {{.RepoDigests}}'
```

Expected: build exit 0 and an immutable image ID is recorded. If the current host cannot build the target platform, stop with candidate status unverified; do not replace this evidence with a standard-image build.

- [ ] **Step 6: Verify candidate configuration and runtime dependencies**

Run:

```bash
docker image inspect "$candidate_image" |
  jq -e '.[0].Config.Env | index("MACHINE_LEARNING_FACE_ROTATIONS=true") != null'
docker run --rm --entrypoint python "$candidate_image" -c \
  'from immich_ml.config import Settings; assert Settings().face_rotations is True'
```

Expected: both commands exit 0. Record the image ID, architecture, environment delta, Python version, ONNX Runtime version, provider list, and the two `antelopev2` model hashes before reuse.

- [ ] **Step 7: Run the protected corpus without touching Immich**

Require the operator to set one explicit protected path and copy exactly 10 suitable single-face sources plus 10 negative images into it. Then run inside the candidate environment or an equivalent container mount:

```bash
face_corpus_dir="${IMMICH_FACE_ROTATION_CORPUS:?set IMMICH_FACE_ROTATION_CORPUS to the protected 0700 corpus}"
test "$(stat -c '%a' "$face_corpus_dir")" = "700"
gpu_activity_log="$face_corpus_dir/nvidia-smi-activity.csv"
: >"$gpu_activity_log"
chmod 600 "$gpu_activity_log"
nvidia-smi \
  --query-gpu=timestamp,utilization.gpu,memory.used \
  --format=csv,noheader,nounits \
  --loop=1 >"$gpu_activity_log" &
gpu_monitor_pid=$!
cleanup_gpu_monitor() {
  kill "$gpu_monitor_pid" 2>/dev/null || true
  wait "$gpu_monitor_pid" 2>/dev/null || true
}
trap cleanup_gpu_monitor EXIT
if uv run python qualify_face_rotations.py \
    --corpus "$face_corpus_dir" \
    --output "$face_corpus_dir/result.json" \
    --model antelopev2 \
    --min-score 0.7 \
    --max-distance 0.5; then
  qualification_status=0
else
  qualification_status=$?
fi
cleanup_gpu_monitor
trap - EXIT
test "$qualification_status" -eq 0
awk -F, '$2 + 0 > 0 { active=1 } END { exit !active }' "$gpu_activity_log"
jq -e '.schema == "immich-face-rotations-v1" and .status == "eligible" and ([.gates[]] | all)' \
  "$face_corpus_dir/result.json"
```

Before execution, replace `0.7` and `0.5` only with the freshly read live Immich `minScore` and `maxDistance` if they differ; record the exact values. The internal current-PID allocation check and the external nonzero-utilization sample are both required CUDA evidence. Expected: qualification, activity check, and `jq` exit 0. An `ineligible` result stops the candidate; do not tune thresholds or retry a subset after seeing results.

- [ ] **Step 8: Seal final evidence and stop before production**

Record outside the repository or in a separately approved aggregate evidence file:

- source commit,
- image ID and any repository digest,
- target architecture,
- Dockerfile environment delta,
- model artifact hashes,
- runtime and CUDA provider identity,
- protected result SHA-256,
- every hard gate decision,
- projected 68.000-asset duration and memory metrics, and
- terminal candidate status.

Do not contact Portainer, deploy the image, upload canary photos, start Refresh, restore the database, open a PR, or merge as part of this plan. Those actions require the separately authorized live-canary and adoption sequence from the design spec.

---

## Plan Completion Gate

The implementation plan is complete only when Tasks 1-6 have independently passing evidence and the protected result is terminally `eligible` or `ineligible`. Near-budget, unavailable target hardware, or a missing protected corpus is not success; report the exact remaining gate without weakening it.

After an `eligible` result, prepare a separate operational plan from the live state for:

1. the database dump and integrity check,
2. immutable DGX image deployment,
3. controlled new-upload canary,
4. explicit user review,
5. separately authorized Face Detection **Refresh**, and
6. observation, pause, disable, and recovery steps.

That later plan must re-read current Portainer stack identity, current image/configuration, queue state, model hashes, face/person counts, and backup state. This implementation plan is not a reusable production runbook.
