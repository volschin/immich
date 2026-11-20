import os
from pathlib import Path
from types import SimpleNamespace
from typing import cast
from unittest import mock

import numpy as np
import orjson
import pytest
from PIL import Image
from pytest import MonkeyPatch
from pytest_mock import MockerFixture

import qualify_face_rotations as qualification_cli
from immich_ml.config import Settings, settings
from immich_ml.models.facial_recognition._rotation import (
    OrientedDetections,
    RotationAngle,
    RotationMergeResult,
    RotationMergeStats,
    boxes_to_original,
    detections_to_original,
    merge_rotated_detections,
    points_to_original,
    residual_eye_roll,
    rotate_image,
)
from immich_ml.models.facial_recognition.detection import FaceDetector
from immich_ml.models.facial_recognition.recognition import FaceRecognizer
from immich_ml.schemas import FaceDetectionOptions, FaceDetectionOutput, FaceRecognitionOptions
from qualify_face_rotations import (
    QualificationArguments,
    corpus_files,
    cosine_distance,
    cuda_gate,
    cuda_process_memory_mib,
    paired_detections,
    require_protected_directory,
    run_qualification,
    summarize_gates,
    validate_public_result,
    write_public_result_atomic,
)


def empty_scrfd_heads() -> list[np.ndarray]:
    counts = [(640 // stride) ** 2 * 2 for stride in (8, 16, 32)]
    return [np.zeros((count, channels), dtype=np.float32) for channels in (1, 4, 10) for count in counts]


def detector_with_session(mocker: MockerFixture) -> tuple[FaceDetector, mock.Mock]:
    mocker.patch.object(FaceDetector, "load")
    detector = FaceDetector("antelopev2", cache_dir="test_cache")
    session = mock.Mock()
    session.for_shape.return_value = session
    session.normalizes_input = False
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

    def predict(self, image: np.ndarray, *, options: FaceDetectionOptions) -> FaceDetectionOutput:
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
        paired_detections(cast(FaceDetector, detector), np.zeros((16, 16, 3), dtype=np.uint8), 0.7)

    assert settings.face_rotations is False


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


@pytest.mark.parametrize(
    "sensitive",
    [
        "path",
        "filename",
        "crop",
        "boxes",
        "score",
        "raw_scores",
        "embedding",
        "raw_embeddings",
        "boundingBox",
        "pixels",
        "per_image",
        "perImage",
    ],
)
def test_public_result_rejects_sensitive_keys(sensitive: str) -> None:
    with pytest.raises(ValueError, match="Sensitive result keys"):
        validate_public_result({"safe": [{sensitive: "private"}]})


def test_public_result_rejects_sensitive_keys_inside_tuple() -> None:
    with pytest.raises(ValueError, match="Sensitive result keys"):
        validate_public_result({"safe": ({"filename": "private"},)})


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


def test_cuda_gate_accepts_two_effective_cuda_sessions_with_positive_memory() -> None:
    assert (
        cuda_gate(
            [["CUDAExecutionProvider", "CPUExecutionProvider"], ["CUDAExecutionProvider"]],
            1024,
        )
        is True
    )


def test_cuda_gate_never_accepts_cpu_first_with_positive_memory() -> None:
    assert cuda_gate([["CPUExecutionProvider"], ["CPUExecutionProvider"]], 1024) is False


def test_cli_rejects_configurable_expected_provider(tmp_path: Path) -> None:
    with pytest.raises(SystemExit) as raised:
        qualification_cli.parse_arguments(
            [
                "--corpus",
                str(tmp_path / "corpus"),
                "--output",
                str(tmp_path / "result.json"),
                "--min-score",
                "0.7",
                "--max-distance",
                "0.6",
                "--expected-provider",
                "CPUExecutionProvider",
            ]
        )

    assert raised.value.code == 2


def test_cuda_process_memory_uses_only_current_pid(mocker: MockerFixture) -> None:
    mocker.patch("qualify_face_rotations.os.getpid", return_value=4242)
    mocker.patch(
        "qualify_face_rotations.subprocess.run",
        return_value=SimpleNamespace(stdout="1111, 900\n4242, 512\n"),
    )

    assert cuda_process_memory_mib() == 512


def test_cuda_process_memory_returns_none_without_current_pid(mocker: MockerFixture) -> None:
    mocker.patch("qualify_face_rotations.os.getpid", return_value=os.getpid())
    mocker.patch(
        "qualify_face_rotations.subprocess.run",
        return_value=SimpleNamespace(stdout="1111, 900\n2222, 512\n"),
    )

    assert cuda_process_memory_mib() is None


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
    malformed_gate_sets = (
        {key: value for key, value in complete.items() if key != "cuda_used"},
        complete | {"x": True},
    )
    for malformed in malformed_gate_sets:
        with pytest.raises(ValueError, match="incomplete"):
            summarize_gates(malformed)


class FakeEffectiveSession:
    def __init__(self) -> None:
        self.providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]

    def get_providers(self) -> list[str]:
        return self.providers.copy()


class FakeSessionWrapper:
    def __init__(self) -> None:
        self.providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
        self.graphs = {0: SimpleNamespace(_session=FakeEffectiveSession())}


class QualificationDetector:
    def __init__(self, model_path: Path, *, fail: bool = False) -> None:
        self.model_path = model_path
        self.session = FakeSessionWrapper()
        self.fail = fail
        self.load_calls = 0

    def load(self) -> None:
        self.load_calls += 1

    def predict(self, image: np.ndarray, *, options: FaceDetectionOptions) -> FaceDetectionOutput:
        if self.fail:
            raise RuntimeError("detector failed")
        return {
            "boxes": np.array([[1, 2, 10, 12]], dtype=np.float32),
            "scores": np.array([0.9], dtype=np.float32),
            "landmarks": np.ones((1, 5, 2), dtype=np.float32),
        }

    def _predict_rotations(self, image: np.ndarray, min_score: float) -> RotationMergeResult:
        return RotationMergeResult(
            faces=self.predict(image, options=FaceDetectionOptions(min_score=min_score)),
            stats=RotationMergeStats((0,), 1, 0, 0),
        )


class QualificationRecognizer:
    def __init__(self, model_path: Path) -> None:
        self.model_path = model_path
        self.session = FakeSessionWrapper()
        self.load_calls = 0

    def load(self) -> None:
        self.load_calls += 1

    def predict(
        self, image: np.ndarray, faces: FaceDetectionOutput, *, options: FaceRecognitionOptions
    ) -> list[dict[str, object]]:
        return [
            {
                "boundingBox": {"x1": 1, "y1": 2, "x2": 10, "y2": 12},
                "embedding": "[1.0,0.0]",
                "score": 0.9,
            }
            for _ in faces["boxes"]
        ]


class ExtraFaceDetector(QualificationDetector):
    def _predict_rotations(self, image: np.ndarray, min_score: float) -> RotationMergeResult:
        return RotationMergeResult(
            faces={
                "boxes": np.array([[1, 2, 10, 12], [20, 20, 30, 30]], dtype=np.float32),
                "scores": np.array([0.9, 0.8], dtype=np.float32),
                "landmarks": np.stack(
                    (
                        np.ones((5, 2), dtype=np.float32),
                        np.full((5, 2), 2, dtype=np.float32),
                    )
                ),
            },
            stats=RotationMergeStats((0, 90), 1, 0, 1),
        )


class ImprovingQualificationDetector(QualificationDetector):
    def predict(self, image: np.ndarray, *, options: FaceDetectionOptions) -> FaceDetectionOutput:
        if image.shape[:2] != (16, 16):
            return empty_faces()
        return super().predict(image, options=options)

    def _predict_rotations(self, image: np.ndarray, min_score: float) -> RotationMergeResult:
        faces = QualificationDetector.predict(
            self,
            np.zeros((16, 16, 3), dtype=np.uint8),
            options=FaceDetectionOptions(min_score=min_score),
        )
        return RotationMergeResult(
            faces=faces,
            stats=RotationMergeStats((0,), 0, 0, 1),
        )


class FallbackQualificationDetector(QualificationDetector):
    def predict(self, image: np.ndarray, *, options: FaceDetectionOptions) -> FaceDetectionOutput:
        result = super().predict(image, options=options)
        self.session.graphs[0]._session.providers = ["CPUExecutionProvider"]
        return result


class MultipleSharedFacesDetector(QualificationDetector):
    def __init__(self, model_path: Path) -> None:
        super().__init__(model_path)
        self.expect_reference = True
        self.pairs_in_positive_source = 0

    def predict(self, image: np.ndarray, *, options: FaceDetectionOptions) -> FaceDetectionOutput:
        if self.expect_reference:
            self.expect_reference = False
            return super().predict(image, options=options)
        return {
            "boxes": np.array([[1, 2, 10, 12], [20, 20, 30, 30]], dtype=np.float32),
            "scores": np.array([0.9, 0.8], dtype=np.float32),
            "landmarks": np.stack(
                (
                    np.full((5, 2), 3, dtype=np.float32),
                    np.full((5, 2), 4, dtype=np.float32),
                )
            ),
        }

    def _predict_rotations(self, image: np.ndarray, min_score: float) -> RotationMergeResult:
        faces: FaceDetectionOutput = {
            "boxes": np.array([[1, 2, 10, 12], [20, 20, 30, 30]], dtype=np.float32),
            "scores": np.array([0.9, 0.8], dtype=np.float32),
            "landmarks": np.stack(
                (
                    np.full((5, 2), 5, dtype=np.float32),
                    np.full((5, 2), 6, dtype=np.float32),
                )
            ),
        }
        self.pairs_in_positive_source += 1
        if self.pairs_in_positive_source == 8:
            self.pairs_in_positive_source = 0
            self.expect_reference = True
        return RotationMergeResult(
            faces=faces,
            stats=RotationMergeStats((0, 90), 2, 0, 0),
        )


def embedding_at_cosine_distance(distance: float) -> str:
    projection = 1.0 - distance
    perpendicular = float(np.sqrt(1.0 - projection * projection))
    return f"[{projection},{perpendicular}]"


class MultipleSharedFacesRecognizer(QualificationRecognizer):
    def predict(
        self, image: np.ndarray, faces: FaceDetectionOutput, *, options: FaceRecognitionOptions
    ) -> list[dict[str, object]]:
        if len(faces["boxes"]) == 1:
            embeddings = ["[1.0,0.0]"]
        elif float(faces["landmarks"][0, 0, 0]) == 3.0:
            embeddings = [embedding_at_cosine_distance(0.1), embedding_at_cosine_distance(0.2)]
        else:
            embeddings = [embedding_at_cosine_distance(0.1), embedding_at_cosine_distance(1.0)]
        return [
            {
                "boundingBox": {"x1": 1, "y1": 2, "x2": 10, "y2": 12},
                "embedding": embedding,
                "score": 0.9,
            }
            for embedding in embeddings
        ]


class ExtraFaceRecognizer(QualificationRecognizer):
    def __init__(
        self,
        model_path: Path,
        *,
        shared_embedding: str,
        extra_embedding: str,
    ) -> None:
        super().__init__(model_path)
        self.shared_embedding = shared_embedding
        self.extra_embedding = extra_embedding

    def predict(
        self, image: np.ndarray, faces: FaceDetectionOutput, *, options: FaceRecognitionOptions
    ) -> list[dict[str, object]]:
        embeddings = [self.shared_embedding, self.extra_embedding] if faces["boxes"].shape[0] == 2 else ["[1.0,0.0]"]
        return [
            {
                "boundingBox": {"x1": 1, "y1": 2, "x2": 10, "y2": 12},
                "embedding": embedding,
                "score": 0.9,
            }
            for embedding in embeddings
        ]


def qualification_fixture(
    tmp_path: Path,
) -> tuple[QualificationArguments, QualificationDetector, QualificationRecognizer]:
    tmp_path.chmod(0o700)
    corpus = tmp_path / "corpus"
    positive = corpus / "positive"
    negative = corpus / "negative"
    output_parent = tmp_path / "output"
    for directory in (corpus, positive, negative, output_parent):
        directory.mkdir(mode=0o700)
    for index in range(10):
        Image.new("RGB", (16, 16), (index, 0, 0)).save(positive / f"positive-{index}.png")
        Image.new("RGB", (16, 16), (0, index, 0)).save(negative / f"negative-{index}.png")
    detection_model = tmp_path / "detection.onnx"
    recognition_model = tmp_path / "recognition.onnx"
    detection_model.write_bytes(b"detection")
    recognition_model.write_bytes(b"recognition")
    args = QualificationArguments(
        corpus=corpus,
        output=output_parent / "result.json",
        model="antelopev2",
        min_score=0.7,
        max_distance=0.6,
    )
    return args, QualificationDetector(detection_model), QualificationRecognizer(recognition_model)


def test_run_qualification_returns_only_aggregate_privacy_safe_result(tmp_path: Path) -> None:
    args, detector, recognizer = qualification_fixture(tmp_path)

    result = run_qualification(
        args,
        cast(FaceDetector, detector),
        cast(FaceRecognizer, recognizer),
        memory_reader=lambda: 128,
    )

    assert result["schema"] == "immich-face-rotations-v1"
    assert result["status"] == "ineligible"
    assert result["positive_count"] == 10
    assert result["negative_count"] == 10
    assert len(cast(list[str], result["file_sha256"])) == 20
    assert set(cast(dict[str, object], result["angles"])) == {"0", "30", "45", "60", "90", "135", "180", "270"}
    assert set(cast(dict[str, object], result["negative_false_positives"])) == {"0", "90", "180", "270"}
    assert detector.load_calls == 1
    assert recognizer.load_calls == 1
    assert str(args.corpus) not in repr(result)
    assert "positive-0.png" not in repr(result)
    validate_public_result(result)


def test_run_qualification_is_eligible_only_when_every_hard_gate_passes(tmp_path: Path) -> None:
    args, detector, recognizer = qualification_fixture(tmp_path)
    improving_detector = ImprovingQualificationDetector(detector.model_path)

    result = run_qualification(
        args,
        cast(FaceDetector, improving_detector),
        cast(FaceRecognizer, recognizer),
        memory_reader=lambda: 128,
    )

    assert result["status"] == "eligible"
    assert all(cast(dict[str, bool], result["gates"]).values())


def test_provider_availability_does_not_replace_effective_session_evidence(tmp_path: Path) -> None:
    args, detector, recognizer = qualification_fixture(tmp_path)
    detector.session.providers = ["CUDAExecutionProvider"]
    recognizer.session.providers = ["CUDAExecutionProvider"]
    detector.session.graphs[0]._session = SimpleNamespace(get_providers=lambda: ["CPUExecutionProvider"])
    recognizer.session.graphs[0]._session = SimpleNamespace(get_providers=lambda: ["CPUExecutionProvider"])

    result = run_qualification(
        args,
        cast(FaceDetector, detector),
        cast(FaceRecognizer, recognizer),
        memory_reader=lambda: 128,
    )

    assert cast(dict[str, bool], result["gates"])["cuda_used"] is False


def test_post_loop_effective_provider_state_controls_cuda_gate(tmp_path: Path) -> None:
    args, detector, recognizer = qualification_fixture(tmp_path)
    fallback_detector = FallbackQualificationDetector(detector.model_path)

    result = run_qualification(
        args,
        cast(FaceDetector, fallback_detector),
        cast(FaceRecognizer, recognizer),
        memory_reader=lambda: 128,
    )

    assert cast(dict[str, bool], result["gates"])["cuda_used"] is False
    provider = cast(dict[str, object], result["provider"])
    assert provider["expected"] == "CUDAExecutionProvider"
    assert provider["detection"] == ["CPUExecutionProvider"]


def test_model_mutation_makes_qualification_invalid(tmp_path: Path) -> None:
    args, detector, recognizer = qualification_fixture(tmp_path)

    def mutate_detection_artifact() -> int:
        detector.model_path.write_bytes(b"changed during measurement")
        return 128

    with pytest.raises(RuntimeError, match="Model artifact changed"):
        run_qualification(
            args,
            cast(FaceDetector, detector),
            cast(FaceRecognizer, recognizer),
            memory_reader=mutate_detection_artifact,
        )


def test_added_supported_corpus_member_makes_qualification_invalid(tmp_path: Path) -> None:
    args, detector, recognizer = qualification_fixture(tmp_path)

    def add_positive_member() -> int:
        Image.new("RGB", (16, 16), (255, 0, 0)).save(args.corpus / "positive" / "added.png")
        return 128

    with pytest.raises((RuntimeError, ValueError), match="corpus|Expected exactly 10"):
        run_qualification(
            args,
            cast(FaceDetector, detector),
            cast(FaceRecognizer, recognizer),
            memory_reader=add_positive_member,
        )


def test_changed_corpus_bytes_are_detected_after_measuring_the_snapshot(tmp_path: Path) -> None:
    args, detector, recognizer = qualification_fixture(tmp_path)
    source = args.corpus / "positive" / "positive-0.png"
    observed_pixels: list[tuple[int, int, int]] = []

    class MutatingDetector(QualificationDetector):
        def load(self) -> None:
            super().load()
            Image.new("RGB", (16, 16), (255, 0, 0)).save(source)

        def predict(self, image: np.ndarray, *, options: FaceDetectionOptions) -> FaceDetectionOutput:
            r, g, b = image[0, 0]
            observed_pixels.append((int(r), int(g), int(b)))
            return super().predict(image, options=options)

    with pytest.raises(RuntimeError, match="corpus changed"):
        run_qualification(
            args,
            cast(FaceDetector, MutatingDetector(detector.model_path)),
            cast(FaceRecognizer, recognizer),
            memory_reader=lambda: 128,
        )

    assert observed_pixels[0] == (0, 0, 0)


def test_run_qualification_restores_setting_after_measurement_failure(tmp_path: Path, monkeypatch: MonkeyPatch) -> None:
    args, detector, recognizer = qualification_fixture(tmp_path)
    detector.fail = True
    monkeypatch.setattr(settings, "face_rotations", True)

    with pytest.raises(RuntimeError, match="detector failed"):
        run_qualification(
            args,
            cast(FaceDetector, detector),
            cast(FaceRecognizer, recognizer),
            memory_reader=lambda: 128,
        )

    assert settings.face_rotations is True


def test_candidate_only_gate_checks_every_rotation_only_embedding(tmp_path: Path) -> None:
    args, detector, recognizer = qualification_fixture(tmp_path)
    extra_detector = ExtraFaceDetector(detector.model_path)
    extra_recognizer = ExtraFaceRecognizer(
        recognizer.model_path,
        shared_embedding="[1.0,0.0]",
        extra_embedding="[0.0,1.0]",
    )

    result = run_qualification(
        args,
        cast(FaceDetector, extra_detector),
        cast(FaceRecognizer, extra_recognizer),
        memory_reader=lambda: 128,
    )

    gates = cast(dict[str, bool], result["gates"])
    assert gates["candidate_only_embeddings_within_max_distance"] is False


def test_shared_embedding_gate_cannot_be_hidden_by_better_rotation_only_face(tmp_path: Path) -> None:
    args, detector, recognizer = qualification_fixture(tmp_path)
    extra_detector = ExtraFaceDetector(detector.model_path)
    extra_recognizer = ExtraFaceRecognizer(
        recognizer.model_path,
        shared_embedding="[0.0,1.0]",
        extra_embedding="[1.0,0.0]",
    )

    result = run_qualification(
        args,
        cast(FaceDetector, extra_detector),
        cast(FaceRecognizer, extra_recognizer),
        memory_reader=lambda: 128,
    )

    gates = cast(dict[str, bool], result["gates"])
    assert gates["embedding_non_regression"] is False


def test_embedding_gate_compares_every_baseline_preserved_shared_face(tmp_path: Path) -> None:
    args, detector, recognizer = qualification_fixture(tmp_path)
    multiple_detector = MultipleSharedFacesDetector(detector.model_path)
    multiple_recognizer = MultipleSharedFacesRecognizer(recognizer.model_path)

    result = run_qualification(
        args,
        cast(FaceDetector, multiple_detector),
        cast(FaceRecognizer, multiple_recognizer),
        memory_reader=lambda: 128,
    )

    gates = cast(dict[str, bool], result["gates"])
    assert gates["embedding_non_regression"] is False


def test_atomic_result_is_0600_and_leaves_no_temporary_file(tmp_path: Path) -> None:
    tmp_path.chmod(0o700)
    output = tmp_path / "qualification.json"

    write_public_result_atomic(output, {"schema": "test", "status": "ineligible"})

    assert output.stat().st_mode & 0o777 == 0o600
    assert not output.with_suffix(".json.tmp").exists()


def test_atomic_result_cleans_temporary_file_when_replace_fails(tmp_path: Path, monkeypatch: MonkeyPatch) -> None:
    tmp_path.chmod(0o700)
    output = tmp_path / "qualification.json"
    output.write_text("previous")

    def fail_replace(source: Path, destination: Path) -> None:
        raise OSError("replace failed")

    monkeypatch.setattr(os, "replace", fail_replace)

    with pytest.raises(OSError, match="replace failed"):
        write_public_result_atomic(output, {"schema": "test", "status": "ineligible"})

    assert output.read_text() == "previous"
    assert not output.with_suffix(".json.tmp").exists()


@pytest.mark.parametrize(("status", "exit_code"), (("eligible", 0), ("ineligible", 1)))
def test_main_writes_valid_result_before_status_exit(
    tmp_path: Path,
    monkeypatch: MonkeyPatch,
    status: str,
    exit_code: int,
) -> None:
    tmp_path.chmod(0o700)
    output = tmp_path / "qualification.json"
    monkeypatch.setattr(qualification_cli, "FaceDetector", lambda model: object())
    monkeypatch.setattr(qualification_cli, "FaceRecognizer", lambda model: object())
    monkeypatch.setattr(qualification_cli, "run_qualification", lambda args, detector, recognizer: {"status": status})

    with pytest.raises(SystemExit) as raised:
        qualification_cli.main(
            [
                "--corpus",
                str(tmp_path / "corpus"),
                "--output",
                str(output),
                "--min-score",
                "0.7",
                "--max-distance",
                "0.6",
            ]
        )

    assert raised.value.code == exit_code
    assert output.read_bytes() == orjson.dumps(
        {"status": status},
        option=orjson.OPT_INDENT_2 | orjson.OPT_SORT_KEYS,
    )


def test_main_does_not_write_result_when_measurement_is_invalid(tmp_path: Path, monkeypatch: MonkeyPatch) -> None:
    tmp_path.chmod(0o700)
    output = tmp_path / "qualification.json"
    monkeypatch.setattr(qualification_cli, "FaceDetector", lambda model: object())
    monkeypatch.setattr(qualification_cli, "FaceRecognizer", lambda model: object())

    def fail_qualification(args: object, detector: object, recognizer: object) -> dict[str, object]:
        raise RuntimeError("invalid measurement")

    monkeypatch.setattr(qualification_cli, "run_qualification", fail_qualification)

    with pytest.raises(RuntimeError, match="invalid measurement"):
        qualification_cli.main(
            [
                "--corpus",
                str(tmp_path / "corpus"),
                "--output",
                str(output),
                "--min-score",
                "0.7",
                "--max-distance",
                "0.6",
            ]
        )

    assert not output.exists()


class TestFaceRotationDetector:
    def test_disabled_path_runs_session_once(self, mocker: MockerFixture) -> None:
        mocker.patch.object(settings, "face_rotations", False)
        detector, session = detector_with_session(mocker)

        result = detector.predict(Image.new("RGB", (320, 240)), options=FaceDetectionOptions(min_score=0.7))

        assert session.run.call_count == 1
        assert result["boxes"].shape == (0, 4)

    def test_enabled_path_runs_all_four_orientations(self, mocker: MockerFixture) -> None:
        mocker.patch.object(settings, "face_rotations", True)
        detector, session = detector_with_session(mocker)

        result = detector.predict(Image.new("RGB", (320, 240)), options=FaceDetectionOptions(min_score=0.7))

        assert session.run.call_count == 4
        assert result["boxes"].shape == (0, 4)

    def test_enabled_path_decodes_input_once(self, mocker: MockerFixture) -> None:
        mocker.patch.object(settings, "face_rotations", True)
        decode = mocker.patch(
            "immich_ml.models.facial_recognition.detection.decode_pil",
            return_value=Image.new("RGB", (320, 240)),
        )
        detector, _ = detector_with_session(mocker)

        detector.predict(b"image", options=FaceDetectionOptions(min_score=0.7))

        decode.assert_called_once_with(b"image")

    def test_rotated_inference_error_has_no_baseline_fallback(self, mocker: MockerFixture) -> None:
        mocker.patch.object(settings, "face_rotations", True)
        detector, session = detector_with_session(mocker)
        session.run.side_effect = [empty_scrfd_heads(), empty_scrfd_heads(), RuntimeError("rotation failed")]

        with pytest.raises(RuntimeError, match="rotation failed"):
            detector.predict(Image.new("RGB", (320, 240)), options=FaceDetectionOptions(min_score=0.7))

        assert session.run.call_count == 3


class TestFaceRotationGeometry:
    def test_converts_detection_arrays_to_original_orientation(self) -> None:
        faces: FaceDetectionOutput = {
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
        faces: FaceDetectionOutput = {
            "boxes": np.zeros((1, 4), dtype=np.float32),
            "scores": np.zeros((0,), dtype=np.float32),
            "landmarks": np.zeros((1, 5, 2), dtype=np.float32),
        }

        with pytest.raises(ValueError, match="Mismatched face detection arrays"):
            detections_to_original(faces, 0, width=120, height=80)

    def test_rejects_non_finite_source_scores(self) -> None:
        faces: FaceDetectionOutput = {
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
            detections_to_original(cast(FaceDetectionOutput, faces), 0, width=120, height=80)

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

    def test_one_baseline_collects_multiple_orientations(self) -> None:
        result = merge_rotated_detections(
            [
                oriented(0, [[10, 10, 50, 50]], [0.99], marker=0),
                oriented(90, [[11, 11, 51, 51]], [0.85], marker=90),
                oriented(180, [[12, 12, 52, 52]], [0.90], marker=180),
            ]
        )

        assert result.faces["boxes"].tolist() == [[12, 12, 52, 52]]
        assert result.faces["scores"].tolist() == pytest.approx([0.90])
        assert np.all(result.faces["landmarks"] == 180)
        assert result.stats.safe_matches == 2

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

    def test_standalone_baseline_preserves_detection_values(self) -> None:
        result = merge_rotated_detections([oriented(0, [[10, 20, 30, 40]], [0.73], marker=7)])

        assert result.faces["boxes"].tolist() == [[10, 20, 30, 40]]
        assert result.faces["scores"].tolist() == pytest.approx([0.73])
        assert np.all(result.faces["landmarks"] == 7)
        assert result.stats.selected_angles == (0,)
        assert result.stats.safe_matches == 0
        assert result.stats.ambiguous_suppressed == 0
        assert result.stats.independent_faces == 0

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
        assert all(result.faces[key].dtype == np.float32 for key in ("boxes", "scores", "landmarks"))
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
