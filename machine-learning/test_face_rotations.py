from types import SimpleNamespace
from unittest import mock

import numpy as np
import pytest
from PIL import Image
from pytest import MonkeyPatch
from pytest_mock import MockerFixture

from immich_ml.config import Settings, settings
from immich_ml.models.facial_recognition._rotation import (
    OrientedDetections,
    RotationAngle,
    boxes_to_original,
    detections_to_original,
    merge_rotated_detections,
    points_to_original,
    residual_eye_roll,
    rotate_image,
)
from immich_ml.models.facial_recognition.detection import FaceDetector


def empty_scrfd_heads() -> list[np.ndarray]:
    counts = [(640 // stride) ** 2 * 2 for stride in (8, 16, 32)]
    return [np.zeros((count, channels), dtype=np.float32) for channels in (1, 4, 10) for count in counts]


def detector_with_session(mocker: MockerFixture) -> tuple[FaceDetector, mock.Mock]:
    mocker.patch.object(FaceDetector, "load")
    detector = FaceDetector("antelopev2", cache_dir="test_cache")
    session = mock.Mock()
    session.get_inputs.return_value = [SimpleNamespace(name="input.1")]
    session.run.return_value = empty_scrfd_heads()
    detector.session = session
    return detector, session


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


class TestFaceRotationGeometry:
    def test_converts_detection_arrays_to_original_orientation(self) -> None:
        faces = {
            "boxes": np.array([[20, 70, 40, 110]], dtype=np.float32),
            "scores": np.array([0.85], dtype=np.float32),
            "landmarks": np.array([[[20, 109], [20, 99], [30, 104], [35, 106], [35, 101]]], dtype=np.float32),
        }

        result = detections_to_original(faces, 90, width=120, height=80)

        assert result.angle == 90
        assert result.boxes.tolist() == [[10, 20, 50, 40]]
        assert result.scores.tolist() == pytest.approx([0.85])
        assert result.landmarks.tolist() == [[[10, 20], [20, 20], [15, 30], [13, 35], [18, 35]]]
        assert result.residual_rolls.tolist() == pytest.approx([90.0])

    def test_rejects_mismatched_source_detection_rows(self) -> None:
        faces = {
            "boxes": np.zeros((1, 4), dtype=np.float32),
            "scores": np.zeros((0,), dtype=np.float32),
            "landmarks": np.zeros((1, 5, 2), dtype=np.float32),
        }

        with pytest.raises(ValueError, match="Mismatched face detection arrays"):
            detections_to_original(faces, 0, width=120, height=80)

    def test_rejects_non_finite_source_scores(self) -> None:
        faces = {
            "boxes": np.zeros((1, 4), dtype=np.float32),
            "scores": np.array([np.nan], dtype=np.float32),
            "landmarks": np.zeros((1, 5, 2), dtype=np.float32),
        }

        with pytest.raises(ValueError, match="finite"):
            detections_to_original(faces, 0, width=120, height=80)

    @pytest.mark.parametrize("array_name", ["boxes", "scores", "landmarks"])
    def test_rejects_non_float32_source_arrays(self, array_name: str) -> None:
        faces = {
            "boxes": np.zeros((1, 4), dtype=np.float32),
            "scores": np.zeros((1,), dtype=np.float32),
            "landmarks": np.zeros((1, 5, 2), dtype=np.float32),
        }
        faces[array_name] = faces[array_name].astype(np.float64)

        with pytest.raises(ValueError, match="float32"):
            detections_to_original(faces, 0, width=120, height=80)

    @pytest.mark.parametrize(
        ("angle", "rotated", "expected"),
        [
            (0, [10.0, 20.0], [10.0, 20.0]),
            (90, [20.0, 109.0], [10.0, 20.0]),
            (180, [109.0, 59.0], [10.0, 20.0]),
            (270, [59.0, 10.0], [10.0, 20.0]),
        ],
    )
    def test_maps_points_to_original(self, angle: RotationAngle, rotated: list[float], expected: list[float]) -> None:
        points = np.array([rotated], dtype=np.float32)

        result = points_to_original(points, angle, width=120, height=80)

        assert np.array_equal(result, np.array([expected], dtype=np.float32))

    @pytest.mark.parametrize(
        ("angle", "width", "height", "rotated", "expected"),
        [
            (0, 120, 80, [10.0, 20.0, 50.0, 40.0], [10.0, 20.0, 50.0, 40.0]),
            (90, 120, 80, [20.0, 70.0, 40.0, 110.0], [10.0, 20.0, 50.0, 40.0]),
            (180, 120, 80, [70.0, 40.0, 110.0, 60.0], [10.0, 20.0, 50.0, 40.0]),
            (270, 120, 80, [40.0, 10.0, 60.0, 50.0], [10.0, 20.0, 50.0, 40.0]),
            (0, 80, 120, [15.0, 30.0, 60.0, 90.0], [15.0, 30.0, 60.0, 90.0]),
            (90, 80, 120, [30.0, 20.0, 90.0, 65.0], [15.0, 30.0, 60.0, 90.0]),
            (180, 80, 120, [20.0, 30.0, 65.0, 90.0], [15.0, 30.0, 60.0, 90.0]),
            (270, 80, 120, [30.0, 15.0, 90.0, 60.0], [15.0, 30.0, 60.0, 90.0]),
        ],
    )
    def test_maps_continuous_box_edges_to_original(
        self,
        angle: RotationAngle,
        width: int,
        height: int,
        rotated: list[float],
        expected: list[float],
    ) -> None:
        result = boxes_to_original(np.array([rotated], dtype=np.float32), angle, width=width, height=height)

        assert np.array_equal(result, np.array([expected], dtype=np.float32))

    @pytest.mark.parametrize(("width", "height"), [(120, 80), (80, 120)])
    @pytest.mark.parametrize("angle", [0, 90, 180, 270])
    def test_inverse_points_match_actual_image_rotation(self, width: int, height: int, angle: RotationAngle) -> None:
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

        result = points_to_original(np.asarray(rotated_points, dtype=np.float32), angle, width=120, height=80)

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

    @pytest.mark.parametrize("invalid_value", [np.nan, np.inf])
    def test_rejects_non_finite_transformed_boxes(self, invalid_value: float) -> None:
        boxes = np.array([[10.0, 20.0, invalid_value, 40.0]], dtype=np.float32)

        with pytest.raises(ValueError, match="finite"):
            boxes_to_original(boxes, 90, width=120, height=80)

    def test_measures_eye_line_roll(self) -> None:
        landmarks = np.array([[[10.0, 10.0], [20.0, 20.0], [15.0, 17.0], [12.0, 25.0], [18.0, 25.0]]])

        assert residual_eye_roll(landmarks).tolist() == pytest.approx([45.0])

    @pytest.mark.parametrize("invalid_value", [np.nan, np.inf])
    def test_rejects_non_finite_landmarks(self, invalid_value: float) -> None:
        landmarks = np.array(
            [[[10.0, 10.0], [invalid_value, 20.0], [15.0, 17.0], [12.0, 25.0], [18.0, 25.0]]],
            dtype=np.float32,
        )

        with pytest.raises(ValueError, match="finite"):
            residual_eye_roll(landmarks)


class TestFaceRotationMerge:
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

    def test_rejects_non_finite_merged_boxes(self) -> None:
        malformed = oriented(0, [[0, 0, np.inf, 20]], [0.9], marker=0)

        with pytest.raises(ValueError, match="finite"):
            merge_rotated_detections([malformed])

    def test_rejects_non_finite_residual_rolls(self) -> None:
        malformed = oriented(0, [[0, 0, 20, 20]], [0.9], marker=0, rolls=[np.nan])

        with pytest.raises(ValueError, match="finite"):
            merge_rotated_detections([malformed])

    @pytest.mark.parametrize("array_name", ["boxes", "scores", "landmarks", "residual_rolls"])
    def test_rejects_non_float32_merged_arrays(self, array_name: str) -> None:
        valid = oriented(0, [[0, 0, 20, 20]], [0.9], marker=0)
        arrays = {
            "boxes": valid.boxes,
            "scores": valid.scores,
            "landmarks": valid.landmarks,
            "residual_rolls": valid.residual_rolls,
        }
        arrays[array_name] = arrays[array_name].astype(np.float64)
        malformed = OrientedDetections(
            angle=0,
            boxes=arrays["boxes"],
            scores=arrays["scores"],
            landmarks=arrays["landmarks"],
            residual_rolls=arrays["residual_rolls"],
        )

        with pytest.raises(ValueError, match="float32"):
            merge_rotated_detections([malformed])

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

    def test_equal_score_and_roll_prefers_lower_angle(self) -> None:
        result = merge_rotated_detections(
            [
                oriented(0, [[10, 10, 50, 50]], [0.80], marker=0),
                oriented(90, [[11, 11, 51, 51]], [0.90], marker=90, rolls=[5]),
                oriented(180, [[12, 12, 52, 52]], [0.90], marker=180, rolls=[5]),
            ]
        )

        assert np.all(result.faces["landmarks"] == 90)
        assert result.stats.selected_angles == (90,)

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

    def test_empty_baseline_returns_shaped_float32_arrays(self) -> None:
        result = merge_rotated_detections([oriented(0, [], [], marker=0)])

        assert result.faces["boxes"].shape == (0, 4)
        assert result.faces["scores"].shape == (0,)
        assert result.faces["landmarks"].shape == (0, 5, 2)
        assert all(array.dtype == np.float32 for array in result.faces.values())
        assert result.stats.selected_angles == ()
        assert result.stats.independent_faces == 0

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
