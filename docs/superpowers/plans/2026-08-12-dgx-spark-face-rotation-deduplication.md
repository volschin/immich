# DGX-Spark Face Rotation Deduplication Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Return exactly one rotated detection when the DGX-Spark rotation ensemble recognizes the same real face at 0 degrees and at a non-zero orientation.

**Architecture:** Keep inference, coordinate conversion, and public response types unchanged. Extend only the internal baseline-to-rotation association rule, then select a non-zero member for every matched group and return that member's complete geometry, score, and landmarks; unmatched baseline and rotated detections retain their current paths.

**Tech Stack:** Python 3.11, NumPy, OpenCV NMS, pytest, Ruff, Mypy, mise

## Global Constraints

- Change only the internal rotated-face merge used when `MACHINE_LEARNING_FACE_ROTATIONS=true`.
- Do not change the four inference runs, image transforms, coordinate transforms, recognition, API/server contracts, standard images, dependencies, or lockfiles.
- Treat boxes as the same plausible face when IoU is greater than `0.4`, or when the boxes overlap and at least one box center lies inside the other box.
- When a group contains a non-zero orientation, return no 0-degree member; choose among non-zero members by score, then lower absolute residual eye roll, then fixed angle order.
- Return the selected non-zero member's box, score, and landmarks together.
- Keep standalone 0-degree detections and spatially independent rotated detections.
- Preserve existing validation and fail-closed behavior.
- Do not build, deploy, refresh face detection, reset facial recognition, or mutate production data.
- Preserve the user's unrelated `machine-learning/README.md` worktree change and do not stage it.

## File Structure

- Modify `machine-learning/test_face_rotations.py`: encode the duplicate regression and the approved winner semantics in focused merge tests.
- Modify `machine-learning/immich_ml/models/facial_recognition/_rotation.py`: implement the broadened spatial association and non-zero winner selection without changing public ML response types.

---

### Task 1: Deduplicate 0-degree and rotated detections

**Files:**
- Modify: `machine-learning/test_face_rotations.py:1060-1130`
- Modify: `machine-learning/immich_ml/models/facial_recognition/_rotation.py:148-280`
- Test: `machine-learning/test_face_rotations.py`

**Interfaces:**
- Consumes: `box_iou(left, right) -> float`, `center(box) -> tuple[float, float]`, `contains(box, point) -> bool`, `OrientedDetections`, and `merge_rotated_detections(results) -> RotationMergeResult`.
- Produces: `boxes_overlap(left, right) -> bool` and `plausibly_same_face(left, right) -> bool`; preserves `merge_rotated_detections(results) -> RotationMergeResult` and `FaceDetectionOutput`.

- [ ] **Step 1: Write failing tests for the approved merge behavior**

In `TestFaceRotationMerge`, update the safe-match test so the full rotated detection wins:

```python
def test_safe_match_returns_complete_rotated_detection(self) -> None:
    result = merge_rotated_detections(
        [
            oriented(0, [[10, 10, 50, 50]], [0.99], marker=0),
            oriented(90, [[12, 12, 52, 52]], [0.80], marker=90),
        ]
    )

    assert result.faces["boxes"].tolist() == [[12, 12, 52, 52]]
    assert result.faces["scores"].tolist() == pytest.approx([0.80])
    assert np.all(result.faces["landmarks"] == 90)
    assert result.stats.selected_angles == (90,)
    assert result.stats.safe_matches == 1
```

Using a higher baseline score proves that non-zero orientation preference is deliberate rather than a side effect of score ordering.

Update `test_one_baseline_collects_multiple_orientations` to require the complete 180-degree winner:

```python
assert result.faces["boxes"].tolist() == [[12, 12, 52, 52]]
assert result.faces["scores"].tolist() == pytest.approx([0.90])
assert np.all(result.faces["landmarks"] == 180)
assert result.stats.safe_matches == 2
```

Update the residual-roll tie-break test so it compares two non-zero orientations rather than a baseline against one rotated member:

```python
def test_equal_rotated_scores_prefer_lower_residual_roll(self) -> None:
    result = merge_rotated_detections(
        [
            oriented(0, [[10, 10, 50, 50]], [0.99], marker=0),
            oriented(90, [[11, 11, 51, 51]], [0.90], marker=90, rolls=[20]),
            oriented(180, [[12, 12, 52, 52]], [0.90], marker=180, rolls=[5]),
        ]
    )

    assert result.faces["boxes"].tolist() == [[12, 12, 52, 52]]
    assert np.all(result.faces["landmarks"] == 180)
    assert result.stats.selected_angles == (180,)
```

Keep `test_equal_score_and_roll_prefers_lower_angle`; it already compares two non-zero orientations and protects the final deterministic tie-break.

Replace the old ambiguous-suppression test with the production regression. The boxes have low IoU and only the rotated center lies inside the baseline, so the current code returns both detections:

```python
def test_shifted_rotated_match_replaces_baseline(self) -> None:
    result = merge_rotated_detections(
        [
            oriented(0, [[0, 0, 100, 100]], [0.99], marker=0),
            oriented(90, [[70, 20, 110, 60]], [0.80], marker=90),
        ]
    )

    assert result.faces["boxes"].tolist() == [[70, 20, 110, 60]]
    assert result.faces["scores"].tolist() == pytest.approx([0.80])
    assert np.all(result.faces["landmarks"] == 90)
    assert result.stats.selected_angles == (90,)
    assert result.stats.safe_matches == 1
    assert result.stats.ambiguous_suppressed == 0
    assert result.stats.independent_faces == 0
```

Keep `test_independent_rotated_face_is_added`, `test_candidate_can_match_only_one_of_two_baselines`, and the empty-baseline test unchanged; they already protect independent faces, one-target assignment, and shaped empty output.

- [ ] **Step 2: Run the focused merge tests and verify RED**

Run from `machine-learning/`:

```bash
uv run pytest test_face_rotations.py::TestFaceRotationMerge -v
```

Expected: FAIL in the changed winner tests because the current merge retains the baseline box, and FAIL in `test_shifted_rotated_match_replaces_baseline` because the current merge returns two detections.

- [ ] **Step 3: Implement the minimal spatial association predicates**

In `_rotation.py`, replace `mutually_contains_centers` with these concrete helpers:

```python
def boxes_overlap(left: NDArray[np.float32], right: NDArray[np.float32]) -> bool:
    return (
        max(float(left[0]), float(right[0])) < min(float(left[2]), float(right[2]))
        and max(float(left[1]), float(right[1])) < min(float(left[3]), float(right[3]))
    )


def plausibly_same_face(left: NDArray[np.float32], right: NDArray[np.float32]) -> bool:
    return box_iou(left, right) > 0.4 or (
        boxes_overlap(left, right) and (contains(left, center(right)) or contains(right, center(left)))
    )
```

In the pair-building loop, retain the computed IoU for deterministic sorting but accept the approved predicate:

```python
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
```

- [ ] **Step 4: Select only non-zero members for matched groups**

For each baseline group, exclude its first, 0-degree member whenever a rotated member was assigned. Select the winner from the remaining non-zero members and return all three arrays from that same member:

```python
for group in groups.values():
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
```

Every mutually-centered candidate now satisfies `plausibly_same_face`, so remove the old ambiguous-suppression branch. Append every unassigned rotated candidate to `independent` and retain the stats field with the now-correct value `0`:

```python
independent: list[tuple[OrientedDetections, int]] = []
for result_index, result in enumerate(results):
    if result.angle == 0:
        continue
    for candidate_index in range(len(result.scores)):
        if (result_index, candidate_index) not in assigned:
            independent.append((result, candidate_index))
```

Set `ambiguous_suppressed=0` when constructing `RotationMergeStats`. Leave cross-angle NMS and `independent_faces` calculation unchanged.

- [ ] **Step 5: Run focused tests and verify GREEN**

Run from `machine-learning/`:

```bash
uv run pytest test_face_rotations.py::TestFaceRotationMerge -v
```

Expected: every `TestFaceRotationMerge` test passes, including the new shifted-pair regression, standalone baseline, independent face, multi-angle winner, and one-target assignment cases.

- [ ] **Step 6: Run rotation and existing face-recognition regression tests**

Run from `machine-learning/`:

```bash
uv run pytest test_face_rotations.py test_main.py::TestFaceRecognition -v
```

Expected: PASS with no new warnings or errors.

- [ ] **Step 7: Run focused static checks**

Run from `machine-learning/`:

```bash
uv run ruff format --check immich_ml/models/facial_recognition/_rotation.py test_face_rotations.py
uv run ruff check immich_ml/models/facial_recognition/_rotation.py test_face_rotations.py
uv run mypy --strict immich_ml/models/facial_recognition/_rotation.py
```

Expected: all three commands exit `0` without modifying files.

- [ ] **Step 8: Run the repository-owned machine-learning gate**

Run from the repository root:

```bash
mise //machine-learning:ci-unit
```

Expected: pytest, format, Ruff, and strict Mypy all pass. Record exact test, skip, warning, and exit results; do not substitute historical evidence.

- [ ] **Step 9: Review scope and commit only the implementation**

Run from the repository root:

```bash
git diff --check
git status --short
git diff -- machine-learning/immich_ml/models/facial_recognition/_rotation.py machine-learning/test_face_rotations.py
git diff -- machine-learning/README.md
```

Confirm that the production diff is limited to the two planned files and that `machine-learning/README.md` remains an unrelated unstaged user change. Then commit only the planned files:

```bash
git add -- machine-learning/immich_ml/models/facial_recognition/_rotation.py machine-learning/test_face_rotations.py
git diff --cached --check
git diff --cached --name-only
git commit -m "fix(ml): deduplicate rotated face detections"
```

Expected: the staged-name list contains exactly the two planned machine-learning files; the commit succeeds without staging `machine-learning/README.md`.
