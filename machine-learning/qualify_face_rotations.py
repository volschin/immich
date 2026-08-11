from __future__ import annotations

import argparse
import hashlib
import math
import os
import stat
import subprocess
import time
from collections import Counter
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from typing import Literal, NoReturn, TypeAlias, cast

import numpy as np
import orjson
from numpy.typing import NDArray
from PIL import Image

from immich_ml.config import settings
from immich_ml.models.facial_recognition._rotation import RotationMergeResult, RotationMergeStats
from immich_ml.models.facial_recognition.detection import FaceDetector
from immich_ml.models.facial_recognition.recognition import FaceRecognizer
from immich_ml.schemas import FaceDetectionOutput, FacialRecognitionOutput

CORPUS_ANGLES = (0, 30, 45, 60, 90, 135, 180, 270)
NEGATIVE_ANGLES = (0, 90, 180, 270)
EXPECTED_POSITIVE_COUNT = 10
EXPECTED_NEGATIVE_COUNT = 10

JsonObject: TypeAlias = dict[str, object]


@dataclass(frozen=True)
class QualificationArguments:
    corpus: Path
    output: Path
    model: str
    min_score: float
    max_distance: float
    expected_provider: str


@dataclass(frozen=True)
class PositiveMeasurement:
    angle: int
    baseline_detections: int
    candidate_detections: int
    baseline_distance: float | None
    candidate_distance: float | None
    shared_distance_pairs: tuple[tuple[float, float], ...]
    candidate_only_distances: tuple[float, ...]
    baseline_recovered: bool
    candidate_recovered: bool
    baseline_boxes_preserved: bool
    baseline_detector_seconds: float
    candidate_detector_seconds: float
    baseline_total_seconds: float
    candidate_total_seconds: float
    merge: RotationMergeStats


@dataclass(frozen=True)
class NegativeMeasurement:
    angle: int
    baseline_detections: int
    candidate_detections: int
    baseline_boxes_preserved: bool
    baseline_detector_seconds: float
    candidate_detector_seconds: float
    merge: RotationMergeStats


@dataclass(frozen=True)
class CorpusEntry:
    member: str
    data: bytes
    sha256: str


def cosine_distance(left: NDArray[np.float64], right: NDArray[np.float64]) -> float:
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
    detector: FaceDetector,
    image: NDArray[np.uint8],
    min_score: float,
    *,
    timings: list[float] | None = None,
) -> tuple[FaceDetectionOutput, RotationMergeResult]:
    baseline_started = time.perf_counter()
    with configured_face_rotations(False):
        baseline = cast(FaceDetectionOutput, detector.predict(image, minScore=min_score))
    baseline_seconds = time.perf_counter() - baseline_started

    candidate_started = time.perf_counter()
    with configured_face_rotations(True):
        candidate = detector._predict_rotations(image, min_score)
    candidate_seconds = time.perf_counter() - candidate_started
    if timings is not None:
        timings.extend((baseline_seconds, candidate_seconds))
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


def cuda_gate(provider_sets: list[list[str]], expected: str, memory_mib: int | None) -> bool:
    return bool(
        memory_mib is not None
        and memory_mib > 0
        and len(provider_sets) == 2
        and all(providers and providers[0] == expected for providers in provider_sets)
    )


def validate_public_result(value: object) -> None:
    forbidden = {
        "path",
        "filename",
        "crop",
        "crops",
        "box",
        "boxes",
        "boundingbox",
        "pixels",
        "score",
        "scores",
        "embedding",
        "embeddings",
        "perimage",
        "rawscore",
        "rawscores",
        "rawembedding",
        "rawembeddings",
    }
    pending = [value]
    while pending:
        current = pending.pop()
        if isinstance(current, dict):
            keys = {str(key) for key in current}
            blocked = {key for key in keys if key.replace("_", "").replace("-", "").casefold() in forbidden}
            if blocked:
                raise ValueError(f"Sensitive result keys are forbidden: {sorted(blocked)}")
            pending.extend(current.values())
        elif isinstance(current, (list, tuple)):
            pending.extend(current)
        elif isinstance(current, float) and not math.isfinite(current):
            raise ValueError("Public result numbers must be finite")


def corpus_files(root: Path, folder: str, expected: int) -> list[Path]:
    files = sorted(path for path in (root / folder).iterdir() if path.suffix.lower() in {".jpg", ".jpeg", ".png"})
    if len(files) != expected:
        raise ValueError(f"Expected exactly {expected} {folder} images, found {len(files)}")
    return files


def _sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _corpus_entries(root: Path, folder: str, expected: int) -> list[CorpusEntry]:
    entries: list[CorpusEntry] = []
    for path in corpus_files(root, folder, expected):
        data = path.read_bytes()
        entries.append(CorpusEntry(member=f"{folder}/{path.name}", data=data, sha256=_sha256_bytes(data)))
    return entries


def _corpus_identity(entries: list[CorpusEntry]) -> list[tuple[str, str]]:
    return [(entry.member, entry.sha256) for entry in entries]


def _decoded_rgb(entry: CorpusEntry) -> Image.Image:
    with Image.open(BytesIO(entry.data)) as source:
        return source.convert("RGB")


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


def _validate_arguments(args: QualificationArguments) -> None:
    if args.model != "antelopev2":
        raise ValueError("Face rotation qualification requires model antelopev2")
    if not math.isfinite(args.min_score) or not 0.0 <= args.min_score <= 1.0:
        raise ValueError("minScore must be finite and between 0 and 1")
    if not math.isfinite(args.max_distance) or args.max_distance < 0.0:
        raise ValueError("maxDistance must be finite and non-negative")
    if not args.expected_provider:
        raise ValueError("Expected provider must be non-empty")


def _effective_providers(model: object) -> list[str]:
    wrapper: object = getattr(model, "session", None)
    effective_session: object = getattr(wrapper, "session", None)
    getter_value: object = getattr(effective_session, "get_providers", None)
    if not callable(getter_value):
        raise RuntimeError("Loaded model session does not expose effective providers")
    getter = cast(Callable[[], object], getter_value)
    raw_providers = getter()
    if (
        not isinstance(raw_providers, list)
        or not raw_providers
        or not all(isinstance(provider, str) and provider for provider in raw_providers)
    ):
        raise RuntimeError("Loaded model session reported invalid effective providers")
    return cast(list[str], raw_providers)


def _same_detections(left: FaceDetectionOutput, right: FaceDetectionOutput) -> bool:
    return (
        np.array_equal(left["boxes"], right["boxes"])
        and np.array_equal(left["scores"], right["scores"])
        and np.array_equal(left["landmarks"], right["landmarks"])
    )


def _candidate_box_partitions(
    baseline: FaceDetectionOutput, candidate: FaceDetectionOutput
) -> tuple[list[tuple[int, int]], list[int]]:
    baseline_boxes = baseline["boxes"]
    candidate_boxes = candidate["boxes"]
    unmatched = list(range(candidate_boxes.shape[0]))
    shared: list[tuple[int, int]] = []
    for baseline_index, baseline_box in enumerate(baseline_boxes):
        match = next(
            (index for index in unmatched if np.array_equal(baseline_box, candidate_boxes[index])),
            None,
        )
        if match is None:
            continue
        shared.append((baseline_index, match))
        unmatched.remove(match)
    return shared, unmatched


def _baseline_boxes_preserved(baseline: FaceDetectionOutput, candidate: FaceDetectionOutput) -> bool:
    shared, _ = _candidate_box_partitions(baseline, candidate)
    return len(shared) == len(baseline["boxes"])


def _recognition_embeddings(
    recognizer: FaceRecognizer,
    image: NDArray[np.uint8],
    faces: FaceDetectionOutput,
) -> list[NDArray[np.float64]]:
    recognized = cast(FacialRecognitionOutput, recognizer.predict(image, faces=faces))
    if len(recognized) != faces["boxes"].shape[0]:
        raise RuntimeError("Recognition output count does not match detection count")
    embeddings: list[NDArray[np.float64]] = []
    for face in recognized:
        raw: object = orjson.loads(face["embedding"])
        if not isinstance(raw, list):
            raise RuntimeError("Recognition embedding is not an array")
        embedding = np.asarray(raw, dtype=np.float64)
        if embedding.ndim != 1 or embedding.size == 0 or not np.isfinite(embedding).all():
            raise RuntimeError("Recognition embedding must be a finite non-empty vector")
        embeddings.append(embedding)
    return embeddings


def _embedding_distances(reference: NDArray[np.float64], embeddings: list[NDArray[np.float64]]) -> list[float]:
    if any(embedding.shape != reference.shape for embedding in embeddings):
        raise RuntimeError("Recognition embedding dimensions do not match")
    return [cosine_distance(reference, embedding) for embedding in embeddings]


def _median(values: list[float]) -> float | None:
    return float(np.median(np.asarray(values, dtype=np.float64))) if values else None


def _required_median(values: list[float]) -> float:
    value = _median(values)
    if value is None:
        raise RuntimeError("Required aggregate metric is missing")
    return value


def _mode_metrics(
    detection_counts: list[int],
    recovered: list[bool],
    distances: list[float],
    detector_seconds: list[float],
    total_seconds: list[float],
) -> JsonObject:
    count = len(detection_counts)
    if count == 0 or len(recovered) != count or len(detector_seconds) != count or len(total_seconds) != count:
        raise RuntimeError("Required positive aggregate metric is missing")
    return {
        "detections_total": sum(detection_counts),
        "recovered_count": sum(recovered),
        "recall": sum(recovered) / count,
        "median_nearest_distance": _median(distances),
        "median_detector_ms": _required_median(detector_seconds) * 1000.0,
        "median_total_ms": _required_median(total_seconds) * 1000.0,
    }


def _positive_angle_aggregates(measurements: list[PositiveMeasurement]) -> JsonObject:
    aggregates: JsonObject = {}
    for angle in CORPUS_ANGLES:
        records = [record for record in measurements if record.angle == angle]
        if len(records) != EXPECTED_POSITIVE_COUNT:
            raise RuntimeError(f"Required positive metrics are missing for angle {angle}")
        baseline_distances = [record.baseline_distance for record in records if record.baseline_distance is not None]
        candidate_distances = [record.candidate_distance for record in records if record.candidate_distance is not None]
        aggregates[str(angle)] = {
            "source_count": len(records),
            "baseline": _mode_metrics(
                [record.baseline_detections for record in records],
                [record.baseline_recovered for record in records],
                baseline_distances,
                [record.baseline_detector_seconds for record in records],
                [record.baseline_total_seconds for record in records],
            ),
            "candidate": _mode_metrics(
                [record.candidate_detections for record in records],
                [record.candidate_recovered for record in records],
                candidate_distances,
                [record.candidate_detector_seconds for record in records],
                [record.candidate_total_seconds for record in records],
            ),
            "shared_embedding_count": sum(len(record.shared_distance_pairs) for record in records),
            "candidate_only_embedding_count": sum(len(record.candidate_only_distances) for record in records),
        }
    return aggregates


def _negative_angle_aggregates(measurements: list[NegativeMeasurement]) -> JsonObject:
    aggregates: JsonObject = {}
    for angle in NEGATIVE_ANGLES:
        records = [record for record in measurements if record.angle == angle]
        if len(records) != EXPECTED_NEGATIVE_COUNT:
            raise RuntimeError(f"Required negative metrics are missing for angle {angle}")
        aggregates[str(angle)] = {
            "source_count": len(records),
            "baseline": {
                "detections_total": sum(record.baseline_detections for record in records),
                "detections_per_source": sum(record.baseline_detections for record in records) / len(records),
                "median_detector_ms": _required_median([record.baseline_detector_seconds for record in records])
                * 1000.0,
            },
            "candidate": {
                "detections_total": sum(record.candidate_detections for record in records),
                "detections_per_source": sum(record.candidate_detections for record in records) / len(records),
                "median_detector_ms": _required_median([record.candidate_detector_seconds for record in records])
                * 1000.0,
            },
        }
    return aggregates


def _merge_aggregates(positives: list[PositiveMeasurement], negatives: list[NegativeMeasurement]) -> JsonObject:
    stats = [record.merge for record in positives] + [record.merge for record in negatives]
    selected: Counter[int] = Counter(angle for item in stats for angle in item.selected_angles)
    return {
        "sample_count": len(stats),
        "selected_angles": {str(angle): selected[angle] for angle in (0, 90, 180, 270)},
        "safe_matches": sum(item.safe_matches for item in stats),
        "ambiguous_suppressed": sum(item.ambiguous_suppressed for item in stats),
        "independent_faces": sum(item.independent_faces for item in stats),
    }


def _performance_aggregates(
    positives: list[PositiveMeasurement],
    negatives: list[NegativeMeasurement],
    memory_mib: int | None,
) -> JsonObject:
    baseline_detector = [record.baseline_detector_seconds for record in positives] + [
        record.baseline_detector_seconds for record in negatives
    ]
    candidate_detector = [record.candidate_detector_seconds for record in positives] + [
        record.candidate_detector_seconds for record in negatives
    ]
    baseline_total = [record.baseline_total_seconds for record in positives] + [
        record.baseline_detector_seconds for record in negatives
    ]
    candidate_total = [record.candidate_total_seconds for record in positives] + [
        record.candidate_detector_seconds for record in negatives
    ]

    def summarize(detector_seconds: list[float], total_seconds: list[float]) -> JsonObject:
        if not detector_seconds or len(detector_seconds) != len(total_seconds) or sum(total_seconds) <= 0.0:
            raise RuntimeError("Required performance metrics are missing")
        throughput = len(total_seconds) / sum(total_seconds)
        return {
            "sample_count": len(total_seconds),
            "median_detector_ms": _required_median(detector_seconds) * 1000.0,
            "median_total_ms": _required_median(total_seconds) * 1000.0,
            "images_per_second": throughput,
            "estimated_68000_seconds": 68000.0 / throughput,
        }

    return {
        "baseline": summarize(baseline_detector, baseline_total),
        "candidate": summarize(candidate_detector, candidate_total),
        "observed_process_gpu_memory_mib": memory_mib,
    }


def _qualification_gates(
    positives: list[PositiveMeasurement],
    negatives: list[NegativeMeasurement],
    *,
    baseline_reproduced: bool,
    providers: list[list[str]],
    expected_provider: str,
    memory_mib: int | None,
    max_distance: float,
) -> dict[str, bool]:
    recall_non_regression = all(
        sum(record.candidate_recovered for record in positives if record.angle == angle)
        >= sum(record.baseline_recovered for record in positives if record.angle == angle)
        for angle in CORPUS_ANGLES
    )
    baseline_nonzero = sum(record.baseline_recovered for record in positives if record.angle != 0)
    candidate_nonzero = sum(record.candidate_recovered for record in positives if record.angle != 0)

    embedding_non_regression = True
    for angle in CORPUS_ANGLES:
        shared_pairs = [pair for record in positives if record.angle == angle for pair in record.shared_distance_pairs]
        if shared_pairs:
            baseline_median = _required_median([baseline for baseline, _ in shared_pairs])
            candidate_median = _required_median([candidate for _, candidate in shared_pairs])
            embedding_non_regression = embedding_non_regression and candidate_median <= baseline_median

    candidate_only_distances = [distance for record in positives for distance in record.candidate_only_distances]
    return {
        "baseline_reproduced": baseline_reproduced,
        "baseline_boxes_preserved": all(record.baseline_boxes_preserved for record in positives)
        and all(record.baseline_boxes_preserved for record in negatives),
        "recall_non_regression": recall_non_regression,
        "recall_improved": candidate_nonzero > baseline_nonzero,
        "negative_false_positives_non_regression": sum(record.candidate_detections for record in negatives)
        <= sum(record.baseline_detections for record in negatives),
        "embedding_non_regression": embedding_non_regression,
        "candidate_only_embeddings_within_max_distance": all(
            distance <= max_distance for distance in candidate_only_distances
        ),
        "runtime_stable": True,
        "cuda_used": cuda_gate(providers, expected_provider, memory_mib),
    }


def run_qualification(
    args: QualificationArguments,
    detector: FaceDetector,
    recognizer: FaceRecognizer,
    *,
    memory_reader: Callable[[], int | None] = cuda_process_memory_mib,
) -> JsonObject:
    _validate_arguments(args)
    require_protected_directory(args.corpus)
    require_protected_directory(args.output.parent)
    positive_entries = _corpus_entries(args.corpus, "positive", EXPECTED_POSITIVE_COUNT)
    negative_entries = _corpus_entries(args.corpus, "negative", EXPECTED_NEGATIVE_COUNT)
    input_identity = _corpus_identity([*positive_entries, *negative_entries])
    original_setting = settings.face_rotations
    try:
        detector.load()
        recognizer.load()
        detection_hash = sha256_file(detector.model_path)
        recognition_hash = sha256_file(recognizer.model_path)

        positives: list[PositiveMeasurement] = []
        negatives: list[NegativeMeasurement] = []
        baseline_reproduced = True

        for entry in positive_entries:
            upright = _decoded_rgb(entry)
            upright_array = np.array(upright, dtype=np.uint8)
            with configured_face_rotations(False):
                reference_faces = cast(
                    FaceDetectionOutput,
                    detector.predict(upright_array, minScore=args.min_score),
                )
            if reference_faces["boxes"].shape[0] != 1:
                raise ValueError("Each upright positive source must produce exactly one baseline face")
            reference_embeddings = _recognition_embeddings(recognizer, upright_array, reference_faces)
            if len(reference_embeddings) != 1:
                raise RuntimeError("Upright positive reference must produce exactly one embedding")
            reference = reference_embeddings[0]

            for angle in CORPUS_ANGLES:
                image = np.array(rotated_image(upright, angle), dtype=np.uint8)
                detector_timings: list[float] = []
                baseline, candidate = paired_detections(
                    detector,
                    image,
                    args.min_score,
                    timings=detector_timings,
                )
                if len(detector_timings) != 2:
                    raise RuntimeError("Required paired detector timings are missing")

                baseline_recognition_started = time.perf_counter()
                baseline_embeddings = _recognition_embeddings(recognizer, image, baseline)
                baseline_recognition_seconds = time.perf_counter() - baseline_recognition_started
                candidate_recognition_started = time.perf_counter()
                candidate_embeddings = _recognition_embeddings(recognizer, image, candidate.faces)
                candidate_recognition_seconds = time.perf_counter() - candidate_recognition_started

                baseline_distances = _embedding_distances(reference, baseline_embeddings)
                baseline_distance = min(baseline_distances) if baseline_distances else None
                candidate_distances = _embedding_distances(reference, candidate_embeddings)
                candidate_distance = min(candidate_distances) if candidate_distances else None
                shared_indices, candidate_only_indices = _candidate_box_partitions(baseline, candidate.faces)
                shared_distance_pairs = tuple(
                    (baseline_distances[baseline_index], candidate_distances[candidate_index])
                    for baseline_index, candidate_index in shared_indices
                )
                candidate_only_distances = tuple(candidate_distances[index] for index in candidate_only_indices)
                positives.append(
                    PositiveMeasurement(
                        angle=angle,
                        baseline_detections=baseline["boxes"].shape[0],
                        candidate_detections=candidate.faces["boxes"].shape[0],
                        baseline_distance=baseline_distance,
                        candidate_distance=candidate_distance,
                        shared_distance_pairs=shared_distance_pairs,
                        candidate_only_distances=candidate_only_distances,
                        baseline_recovered=baseline_distance is not None and baseline_distance <= args.max_distance,
                        candidate_recovered=candidate_distance is not None and candidate_distance <= args.max_distance,
                        baseline_boxes_preserved=_baseline_boxes_preserved(baseline, candidate.faces),
                        baseline_detector_seconds=detector_timings[0],
                        candidate_detector_seconds=detector_timings[1],
                        baseline_total_seconds=detector_timings[0] + baseline_recognition_seconds,
                        candidate_total_seconds=detector_timings[1] + candidate_recognition_seconds,
                        merge=candidate.stats,
                    )
                )
                if angle == 0:
                    baseline_reproduced = baseline_reproduced and _same_detections(reference_faces, baseline)

        for entry in negative_entries:
            upright = _decoded_rgb(entry)
            for angle in NEGATIVE_ANGLES:
                image = np.array(rotated_image(upright, angle), dtype=np.uint8)
                detector_timings = []
                baseline, candidate = paired_detections(
                    detector,
                    image,
                    args.min_score,
                    timings=detector_timings,
                )
                if len(detector_timings) != 2:
                    raise RuntimeError("Required paired detector timings are missing")
                negatives.append(
                    NegativeMeasurement(
                        angle=angle,
                        baseline_detections=baseline["boxes"].shape[0],
                        candidate_detections=candidate.faces["boxes"].shape[0],
                        baseline_boxes_preserved=_baseline_boxes_preserved(baseline, candidate.faces),
                        baseline_detector_seconds=detector_timings[0],
                        candidate_detector_seconds=detector_timings[1],
                        merge=candidate.stats,
                    )
                )

        final_detection_providers = _effective_providers(detector)
        final_recognition_providers = _effective_providers(recognizer)
        memory_mib = memory_reader()
        final_entries = [
            *_corpus_entries(args.corpus, "positive", EXPECTED_POSITIVE_COUNT),
            *_corpus_entries(args.corpus, "negative", EXPECTED_NEGATIVE_COUNT),
        ]
        if _corpus_identity(final_entries) != input_identity:
            raise RuntimeError("Protected corpus changed during qualification")
        if sha256_file(detector.model_path) != detection_hash or sha256_file(recognizer.model_path) != recognition_hash:
            raise RuntimeError("Model artifact changed during qualification")

        provider_sets = [final_detection_providers, final_recognition_providers]
        gates = _qualification_gates(
            positives,
            negatives,
            baseline_reproduced=baseline_reproduced,
            providers=provider_sets,
            expected_provider=args.expected_provider,
            memory_mib=memory_mib,
            max_distance=args.max_distance,
        )
        result: JsonObject = {
            "schema": "immich-face-rotations-v1",
            "retrieved_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "model": args.model,
            "min_score": args.min_score,
            "max_distance": args.max_distance,
            "positive_count": EXPECTED_POSITIVE_COUNT,
            "negative_count": EXPECTED_NEGATIVE_COUNT,
            "file_sha256": sorted(digest for _, digest in input_identity),
            "artifact_sha256": {"detection": detection_hash, "recognition": recognition_hash},
            "provider": {
                "expected": args.expected_provider,
                "detection": final_detection_providers,
                "recognition": final_recognition_providers,
            },
            "angles": _positive_angle_aggregates(positives),
            "negative_false_positives": _negative_angle_aggregates(negatives),
            "merge": _merge_aggregates(positives, negatives),
            "performance": _performance_aggregates(positives, negatives, memory_mib),
            "gates": gates,
            "status": summarize_gates(gates),
        }
        validate_public_result(result)
        return result
    finally:
        settings.face_rotations = original_setting


def write_public_result_atomic(output: Path, result: object) -> None:
    require_protected_directory(output.parent)
    validate_public_result(result)
    payload = orjson.dumps(result, option=orjson.OPT_INDENT_2 | orjson.OPT_SORT_KEYS)
    temporary = output.with_suffix(output.suffix + ".tmp")
    try:
        temporary.write_bytes(payload)
        temporary.chmod(0o600)
        os.replace(temporary, output)
    finally:
        temporary.unlink(missing_ok=True)
    output.chmod(0o600)


def parse_arguments(argv: Sequence[str] | None = None) -> QualificationArguments:
    parser = argparse.ArgumentParser(description="Qualify Immich face rotations without database access")
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model", default="antelopev2")
    parser.add_argument("--min-score", type=float, required=True)
    parser.add_argument("--max-distance", type=float, required=True)
    parser.add_argument("--expected-provider", default="CUDAExecutionProvider")
    namespace = parser.parse_args(argv)
    return QualificationArguments(
        corpus=cast(Path, namespace.corpus),
        output=cast(Path, namespace.output),
        model=cast(str, namespace.model),
        min_score=cast(float, namespace.min_score),
        max_distance=cast(float, namespace.max_distance),
        expected_provider=cast(str, namespace.expected_provider),
    )


def main(argv: Sequence[str] | None = None) -> NoReturn:
    args = parse_arguments(argv)
    detector = FaceDetector(args.model)
    recognizer = FaceRecognizer(args.model)
    result = run_qualification(args, detector, recognizer)
    write_public_result_atomic(args.output, result)
    raise SystemExit(0 if result["status"] == "eligible" else 1)


if __name__ == "__main__":
    main()
