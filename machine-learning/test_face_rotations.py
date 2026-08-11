import numpy as np
import pytest
from pytest import MonkeyPatch

from immich_ml.config import Settings
from immich_ml.models.facial_recognition._rotation import (
    RotationAngle,
    boxes_to_original,
    points_to_original,
    residual_eye_roll,
    rotate_image,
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
