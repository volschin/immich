# DGX Spark PP-OCRv6 Medium Override Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Make only the DGX Spark machine-learning image execute every OCR request with `PP-OCRv6_medium`, regardless of the PP-OCRv5 selection sent by the unchanged Immich server.

**Architecture:** Add one optional, exact-value ML setting and canonicalize OCR names at the model-cache boundary so inference and preload share the same v6 detector and recognizer. Extend the existing Paddle/RapidOCR adapter with a small v5/v6 resolver, then enable and validate the override only in `Dockerfile.dgx-spark`. Failures propagate through the existing ML error path; there is no PP-OCRv5 fallback.

**Tech Stack:** Python 3.11/3.14, Pydantic Settings, aiocache, RapidOCR 3.9.2 in `uv.dgx-spark.lock`, ONNX Runtime CUDA, pytest, Ruff, mypy, Docker

## Global Constraints

- The Immich server image, server configuration schema, API, and web interface must not change.
- Only `PP-OCRv6_medium` is supported; PP-OCRv6 tiny and small remain out of scope.
- `MACHINE_LEARNING_OCR_MODEL_OVERRIDE` is unset by default and accepts only `PP-OCRv6_medium`.
- Only `Dockerfile.dgx-spark` sets `MACHINE_LEARNING_OCR_MODEL_OVERRIDE=PP-OCRv6_medium`.
- Existing PP-OCRv5 behavior and the standard `machine-learning/uv.lock` remain unchanged when the override is absent.
- The DGX Spark image continues to use the frozen `machine-learning/uv.dgx-spark.lock`, which resolves RapidOCR 3.9.2.
- PP-OCRv6 resolution, download, load, and inference failures must propagate; no retry or fallback may select PP-OCRv5.
- Existing OCR records are not automatically reprocessed or migrated.

## File Structure

- Modify `machine-learning/immich_ml/config.py`: define and validate the optional exact-value OCR override.
- Modify `machine-learning/immich_ml/models/cache.py`: canonicalize OCR model names before cache-key creation and model construction.
- Create `machine-learning/immich_ml/models/ocr/model.py`: map supported Immich OCR names to RapidOCR version and size enums.
- Modify `machine-learning/immich_ml/models/constants.py`: register `PP-OCRv6_medium` as a Paddle OCR model.
- Modify `machine-learning/immich_ml/models/ocr/detection.py`: use the shared RapidOCR model resolver for downloads.
- Modify `machine-learning/immich_ml/models/ocr/recognition.py`: use the same resolver for recognition downloads.
- Modify `machine-learning/test_main.py`: cover settings validation, cache canonicalization, v5 compatibility, v6 resolution, both downloads, and hard failure.
- Modify `machine-learning/Dockerfile.dgx-spark`: set the target-only override and fail the build unless RapidOCR exposes PP-OCRv6 medium.

---

### Task 1: Exact-value override and canonical OCR cache identity

**Files:**
- Modify: `machine-learning/immich_ml/config.py:1-80`
- Modify: `machine-learning/immich_ml/models/cache.py:1-50`
- Test: `machine-learning/test_main.py:1-55,1129-1210`

**Interfaces:**
- Consumes: existing global `immich_ml.config.settings`, `ModelTask`, and `ModelCache.get(model_name, model_type, model_task, **model_kwargs)`.
- Produces: `Settings.ocr_model_override: Literal["PP-OCRv6_medium"] | None`; `ModelCache.get` passes the canonical override name to both its key and `from_model_type` for OCR only.

- [ ] **Step 1: Write failing settings tests**

Add `ValidationError` to the Pydantic imports in `machine-learning/test_main.py` and add these tests to `TestBase`:

```python
from pydantic import ValidationError


def test_sets_ocr_model_override(self, monkeypatch: MonkeyPatch) -> None:
    monkeypatch.setenv("MACHINE_LEARNING_OCR_MODEL_OVERRIDE", "PP-OCRv6_medium")

    assert Settings().ocr_model_override == "PP-OCRv6_medium"

def test_rejects_unknown_ocr_model_override(self, monkeypatch: MonkeyPatch) -> None:
    monkeypatch.setenv("MACHINE_LEARNING_OCR_MODEL_OVERRIDE", "PP-OCRv5_mobile")

    with pytest.raises(ValidationError):
        Settings()
```

- [ ] **Step 2: Run the settings tests and verify they fail**

Run from `machine-learning/`:

```bash
uv run pytest test_main.py::TestBase::test_sets_ocr_model_override test_main.py::TestBase::test_rejects_unknown_ocr_model_override -v
```

Expected: `test_sets_ocr_model_override` fails because `Settings` has no `ocr_model_override` field; the invalid-value test does not yet raise `ValidationError`.

- [ ] **Step 3: Add the minimal validated setting**

In `machine-learning/immich_ml/config.py`, import `Literal` and add the field to `Settings`:

```python
from typing import Literal


class Settings(BaseSettings):
    # existing fields stay unchanged
    ocr_model_override: Literal["PP-OCRv6_medium"] | None = None
```

Place the field next to the existing model-related settings (`preload` and `max_batch_size`). Do not add aliases, alternate values, or a fallback setting.

- [ ] **Step 4: Run the settings tests and verify they pass**

Run:

```bash
uv run pytest test_main.py::TestBase::test_sets_ocr_model_override test_main.py::TestBase::test_rejects_unknown_ocr_model_override -v
```

Expected: both tests pass.

- [ ] **Step 5: Write failing cache canonicalization tests**

Add `OcrSettings` and `PreloadModelData` to the existing imports from `immich_ml.config`, then add these tests to `TestCache` in `machine-learning/test_main.py`:

```python
async def test_ocr_override_uses_one_canonical_cache_entry(
    self, mock_get_model: mock.Mock, mocker: MockerFixture
) -> None:
    mocker.patch.object(settings, "ocr_model_override", "PP-OCRv6_medium")
    model_cache = ModelCache()

    await model_cache.get("PP-OCRv5_mobile", ModelType.RECOGNITION, ModelTask.OCR)
    await model_cache.get("PP-OCRv5_server", ModelType.RECOGNITION, ModelTask.OCR)

    assert len(model_cache.cache._cache) == 1
    mock_get_model.assert_called_once_with("PP-OCRv6_medium", ModelType.RECOGNITION, ModelTask.OCR)

async def test_ocr_without_override_keeps_requested_model(
    self, mock_get_model: mock.Mock, mocker: MockerFixture
) -> None:
    mocker.patch.object(settings, "ocr_model_override", None)
    model_cache = ModelCache()

    await model_cache.get("PP-OCRv5_mobile", ModelType.DETECTION, ModelTask.OCR)

    mock_get_model.assert_called_once_with("PP-OCRv5_mobile", ModelType.DETECTION, ModelTask.OCR)

async def test_ocr_override_does_not_change_non_ocr_models(
    self, mock_get_model: mock.Mock, mocker: MockerFixture
) -> None:
    mocker.patch.object(settings, "ocr_model_override", "PP-OCRv6_medium")
    model_cache = ModelCache()

    await model_cache.get("ViT-B-32__openai", ModelType.VISUAL, ModelTask.SEARCH)

    mock_get_model.assert_called_once_with("ViT-B-32__openai", ModelType.VISUAL, ModelTask.SEARCH)

async def test_preloaded_ocr_uses_override(
    self, monkeypatch: MonkeyPatch, mock_get_model: mock.Mock, mocker: MockerFixture
) -> None:
    mocker.patch.object(settings, "ocr_model_override", "PP-OCRv6_medium")
    model_cache = ModelCache()
    monkeypatch.setattr("immich_ml.main.model_cache", model_cache)
    preload = PreloadModelData(
        ocr=OcrSettings(detection="PP-OCRv5_mobile", recognition="PP-OCRv5_server")
    )

    await preload_models(preload)

    mock_get_model.assert_has_calls(
        [
            mock.call("PP-OCRv6_medium", ModelType.DETECTION, ModelTask.OCR),
            mock.call("PP-OCRv6_medium", ModelType.RECOGNITION, ModelTask.OCR),
        ],
        any_order=True,
    )
```

- [ ] **Step 6: Run the cache tests and verify they fail**

Run:

```bash
uv run pytest \
  test_main.py::TestCache::test_ocr_override_uses_one_canonical_cache_entry \
  test_main.py::TestCache::test_ocr_without_override_keeps_requested_model \
  test_main.py::TestCache::test_ocr_override_does_not_change_non_ocr_models \
  test_main.py::TestCache::test_preloaded_ocr_uses_override -v
```

Expected: the canonical-entry test fails because the cache still creates separate v5 keys and passes v5 to `from_model_type`; the two isolation tests document the unchanged behavior.

- [ ] **Step 7: Canonicalize the OCR name at the cache boundary**

In `machine-learning/immich_ml/models/cache.py`, import `settings` and normalize before constructing `key`:

```python
from immich_ml.config import settings


async def get(
    self, model_name: str, model_type: ModelType, model_task: ModelTask, **model_kwargs: Any
) -> InferenceModel:
    if model_task == ModelTask.OCR and settings.ocr_model_override is not None:
        model_name = settings.ocr_model_override
    key = f"{model_name}{model_type}{model_task}"
```

Leave TTL handling, lock handling, and all non-OCR paths unchanged.

- [ ] **Step 8: Run Task 1 tests and the existing cache suite**

Run:

```bash
uv run pytest test_main.py::TestBase::test_sets_ocr_model_override \
  test_main.py::TestBase::test_rejects_unknown_ocr_model_override \
  test_main.py::TestCache -v
```

Expected: all selected tests pass, including existing TTL, preload, and model-selection cases.

- [ ] **Step 9: Commit Task 1**

```bash
git add machine-learning/immich_ml/config.py machine-learning/immich_ml/models/cache.py machine-learning/test_main.py
git commit -m "feat(ml): add target-specific OCR model override"
```

---

### Task 2: PP-OCRv6 medium resolution and hard-fail downloads

**Files:**
- Create: `machine-learning/immich_ml/models/ocr/model.py`
- Modify: `machine-learning/immich_ml/models/constants.py:78-89`
- Modify: `machine-learning/immich_ml/models/ocr/detection.py:7-59`
- Modify: `machine-learning/immich_ml/models/ocr/recognition.py:6-55`
- Test: `machine-learning/test_main.py:20-35,1056-1128`

**Interfaces:**
- Consumes: canonical OCR model name produced by Task 1; RapidOCR `OCRVersion` and `ModelType` enums.
- Produces: `resolve_rapidocr_model(model_name: str) -> tuple[OCRVersion, RapidModelType]`; detection and recognition pass its values into their existing `FileInfo` downloads.

- [ ] **Step 1: Write failing source and resolver tests**

Add imports to `machine-learning/test_main.py`:

```python
from immich_ml.models.constants import get_model_source
from immich_ml.models.ocr.model import resolve_rapidocr_model
from immich_ml.schemas import ModelSource
```

Add these tests to `TestOcr`:

```python
def test_registers_ppocrv6_medium_as_paddle(self) -> None:
    assert get_model_source("PP-OCRv6_medium") == ModelSource.PADDLE

def test_resolves_ppocrv5_mobile(self) -> None:
    version, model_type = resolve_rapidocr_model("PP-OCRv5_mobile")

    assert version.value == "PP-OCRv5"
    assert model_type.value == "mobile"

def test_resolves_ppocrv6_medium(self, mocker: MockerFixture) -> None:
    version = mock.sentinel.ppocrv6
    model_type = mock.sentinel.medium
    mocker.patch("immich_ml.models.ocr.model.OCRVersion", {"PPOCRV6": version})
    mocker.patch("immich_ml.models.ocr.model.RapidModelType", {"MEDIUM": model_type})

    assert resolve_rapidocr_model("PP-OCRv6_medium") == (version, model_type)
```

The dictionaries deliberately let the standard RapidOCR 3.8.1 test environment exercise the v6 branch without changing the standard lock; the DGX image later verifies the real 3.9.2 enums.

- [ ] **Step 2: Run the resolver tests and verify they fail at collection**

Run from `machine-learning/`:

```bash
uv run pytest test_main.py::TestOcr::test_registers_ppocrv6_medium_as_paddle \
  test_main.py::TestOcr::test_resolves_ppocrv5_mobile \
  test_main.py::TestOcr::test_resolves_ppocrv6_medium -v
```

Expected: collection fails with `ModuleNotFoundError: No module named 'immich_ml.models.ocr.model'`.

- [ ] **Step 3: Add the minimal shared resolver and Paddle registration**

Create `machine-learning/immich_ml/models/ocr/model.py`:

```python
from rapidocr.utils.typings import OCRVersion
from rapidocr.utils.typings import ModelType as RapidModelType


def resolve_rapidocr_model(model_name: str) -> tuple[OCRVersion, RapidModelType]:
    if model_name == "PP-OCRv6_medium":
        return OCRVersion["PPOCRV6"], RapidModelType["MEDIUM"]
    return (
        OCRVersion["PPOCRV5"],
        RapidModelType["MOBILE"] if "mobile" in model_name else RapidModelType["SERVER"],
    )
```

Add the single supported v6 name to `_PADDLE_MODELS` in `machine-learning/immich_ml/models/constants.py`:

```python
_PADDLE_MODELS = {
    "PP-OCRv6_medium",
    # existing PP-OCRv5 entries remain unchanged
}
```

Enum lookup by name is intentional: RapidOCR 3.8.1 remains importable for standard-image tests, while only the DGX override evaluates the new v6 members provided by RapidOCR 3.9.2.

- [ ] **Step 4: Run the resolver tests and verify they pass**

Run:

```bash
uv run pytest test_main.py::TestOcr::test_registers_ppocrv6_medium_as_paddle \
  test_main.py::TestOcr::test_resolves_ppocrv5_mobile \
  test_main.py::TestOcr::test_resolves_ppocrv6_medium -v
```

Expected: all three tests pass.

- [ ] **Step 5: Write failing download and no-fallback tests**

Add these tests to `TestOcr`:

```python
def test_detection_download_uses_ppocrv6_medium(self, mocker: MockerFixture) -> None:
    version = mock.sentinel.ppocrv6
    model_type = mock.sentinel.medium
    resolver = mocker.patch(
        "immich_ml.models.ocr.detection.resolve_rapidocr_model", return_value=(version, model_type)
    )
    get_model_url = mocker.patch(
        "immich_ml.models.ocr.detection.InferSession.get_model_url",
        return_value={"model_dir": "https://example.invalid/det.onnx", "SHA256": "det-sha"},
    )
    download = mocker.patch("immich_ml.models.ocr.detection.DownloadFile.run")

    detector = TextDetector("PP-OCRv6_medium", cache_dir="test_cache")
    detector._download()

    resolver.assert_called_once_with("PP-OCRv6_medium")
    file_info = get_model_url.call_args.args[0]
    assert file_info.ocr_version is version
    assert file_info.model_type is model_type
    assert file_info.task_type.value == "det"
    download.assert_called_once()

def test_recognition_download_uses_ppocrv6_medium(self, mocker: MockerFixture) -> None:
    version = mock.sentinel.ppocrv6
    model_type = mock.sentinel.medium
    resolver = mocker.patch(
        "immich_ml.models.ocr.recognition.resolve_rapidocr_model", return_value=(version, model_type)
    )
    get_model_url = mocker.patch(
        "immich_ml.models.ocr.recognition.InferSession.get_model_url",
        return_value={"model_dir": "https://example.invalid/rec.onnx", "SHA256": "rec-sha"},
    )
    download = mocker.patch("immich_ml.models.ocr.recognition.DownloadFile.run")

    recognizer = TextRecognizer("PP-OCRv6_medium", cache_dir="test_cache")
    recognizer._download()

    resolver.assert_called_once_with("PP-OCRv6_medium")
    file_info = get_model_url.call_args.args[0]
    assert file_info.ocr_version is version
    assert file_info.model_type is model_type
    assert file_info.task_type.value == "rec"
    download.assert_called_once()

def test_ppocrv6_download_error_does_not_fallback(self, mocker: MockerFixture) -> None:
    resolver = mocker.patch(
        "immich_ml.models.ocr.detection.resolve_rapidocr_model",
        return_value=(mock.sentinel.ppocrv6, mock.sentinel.medium),
    )
    mocker.patch(
        "immich_ml.models.ocr.detection.InferSession.get_model_url",
        side_effect=RuntimeError("v6 unavailable"),
    )
    download = mocker.patch("immich_ml.models.ocr.detection.DownloadFile.run")

    with pytest.raises(RuntimeError, match="v6 unavailable"):
        TextDetector("PP-OCRv6_medium", cache_dir="test_cache")._download()

    resolver.assert_called_once_with("PP-OCRv6_medium")
    download.assert_not_called()
```

- [ ] **Step 6: Run the new download tests and verify they fail**

Run:

```bash
uv run pytest test_main.py::TestOcr::test_detection_download_uses_ppocrv6_medium \
  test_main.py::TestOcr::test_recognition_download_uses_ppocrv6_medium \
  test_main.py::TestOcr::test_ppocrv6_download_error_does_not_fallback -v
```

Expected: tests fail because the two OCR modules do not yet expose or call `resolve_rapidocr_model` and still hard-code PP-OCRv5.

- [ ] **Step 7: Wire both downloaders to the shared resolver**

In both `detection.py` and `recognition.py`, import:

```python
from .model import resolve_rapidocr_model
```

In `TextDetector._download`, resolve once and pass the values to `FileInfo`:

```python
ocr_version, model_type = resolve_rapidocr_model(self.model_name)
model_info = InferSession.get_model_url(
    FileInfo(
        engine_type=EngineType.ONNXRUNTIME,
        ocr_version=ocr_version,
        task_type=TaskType.DET,
        lang_type=LangDet.CH,
        model_type=model_type,
    )
)
```

In `TextRecognizer._download`, use the same pattern while preserving `self.language` and `TaskType.REC`:

```python
ocr_version, model_type = resolve_rapidocr_model(self.model_name)
model_info = InferSession.get_model_url(
    FileInfo(
        engine_type=EngineType.ONNXRUNTIME,
        ocr_version=ocr_version,
        task_type=TaskType.REC,
        lang_type=self.language,
        model_type=model_type,
    )
)
```

Remove the now-unused `RapidModelType` imports from both files. Keep preprocessing, postprocessing, recognition shape `(3, 48, 320)`, language handling, and `OrtSession` unchanged.

- [ ] **Step 8: Run all OCR and resolver tests**

Run:

```bash
uv run pytest test_main.py::TestOcr -v
```

Expected: all `TestOcr` tests pass, including existing PP-OCRv5 score, batching, and recognition tests.

- [ ] **Step 9: Run focused formatting, linting, and type checking**

Run from `machine-learning/`:

```bash
uv run ruff format --check immich_ml test_main.py
uv run ruff check immich_ml test_main.py
uv run mypy --strict immich_ml/
```

Expected: all three commands exit 0. If Ruff reports formatting differences, run `uv run ruff format immich_ml test_main.py`, then rerun all three commands.

- [ ] **Step 10: Commit Task 2**

```bash
git add machine-learning/immich_ml/models/constants.py \
  machine-learning/immich_ml/models/ocr/model.py \
  machine-learning/immich_ml/models/ocr/detection.py \
  machine-learning/immich_ml/models/ocr/recognition.py \
  machine-learning/test_main.py
git commit -m "feat(ml): support PP-OCRv6 medium"
```

---

### Task 3: Enable and validate the override only in the DGX Spark image

**Files:**
- Modify: `machine-learning/Dockerfile.dgx-spark:157-204`
- Verify unchanged: `machine-learning/Dockerfile`

**Interfaces:**
- Consumes: `MACHINE_LEARNING_OCR_MODEL_OVERRIDE` and `PP-OCRv6_medium` support from Tasks 1-2; RapidOCR 3.9.2 from `uv.dgx-spark.lock`.
- Produces: a DGX Spark runtime environment with the override baked in and a build-time assertion for real PP-OCRv6/medium enum support.

- [ ] **Step 1: Run target-isolation checks and verify the DGX assertion is absent**

Run from the repository root:

```bash
rg -n 'MACHINE_LEARNING_OCR_MODEL_OVERRIDE=PP-OCRv6_medium' machine-learning/Dockerfile.dgx-spark
```

Expected: exit 1 with no matches.

Confirm the standard image also has no override:

```bash
rg -n 'MACHINE_LEARNING_OCR_MODEL_OVERRIDE' machine-learning/Dockerfile
```

Expected: exit 1 with no matches.

- [ ] **Step 2: Set the override in the DGX production stage**

Extend the existing production `ENV` block in `machine-learning/Dockerfile.dgx-spark`:

```dockerfile
ENV TRANSFORMERS_CACHE=/cache \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PATH="/opt/venv/bin:$PATH" \
    PYTHONPATH=/usr/src \
    DEVICE=cuda \
    VIRTUAL_ENV=/opt/venv \
    MACHINE_LEARNING_CACHE_FOLDER=/cache \
    MACHINE_LEARNING_OCR_MODEL_OVERRIDE=PP-OCRv6_medium
```

Do not add the variable to `machine-learning/Dockerfile`, Compose, `.env`, or the server image.

- [ ] **Step 3: Add PP-OCRv6 build-time dependency assertions**

Extend the existing production-stage Python assertion block after the ORT imports:

```dockerfile
from rapidocr.utils.typings import OCRVersion, ModelType; \
assert OCRVersion['PPOCRV6'].value == 'PP-OCRv6', 'RapidOCR lacks PP-OCRv6 support'; \
assert ModelType['MEDIUM'].value == 'medium', 'RapidOCR lacks the medium model type'; \
```

Keep the existing CUDA-provider and `dlopen` checks intact. This makes a stale or incorrectly resolved DGX lock fail during image construction rather than at the first OCR job.

- [ ] **Step 4: Verify target isolation and Dockerfile syntax surface**

Run:

```bash
test "$(rg -l 'MACHINE_LEARNING_OCR_MODEL_OVERRIDE=PP-OCRv6_medium' \
  machine-learning/Dockerfile machine-learning/Dockerfile.dgx-spark)" = "machine-learning/Dockerfile.dgx-spark"
rg -n "OCRVersion\['PPOCRV6'\]|ModelType\['MEDIUM'\]" machine-learning/Dockerfile.dgx-spark
git diff --check
```

Expected: the isolation test exits 0, both enum assertions are shown, and `git diff --check` exits 0.

- [ ] **Step 5: Commit Task 3**

```bash
git add machine-learning/Dockerfile.dgx-spark
git commit -m "build(ml): force PP-OCRv6 medium on DGX Spark"
```

---

### Task 4: Full regression and isolated DGX CUDA acceptance

**Files:**
- Verify: all files changed in Tasks 1-3
- Runtime fixture: `mobile/assets/feature_message/ocr.webp` mounted read-only into the isolated acceptance container

**Interfaces:**
- Consumes: committed implementation from Tasks 1-3 and local NVIDIA Container Toolkit access.
- Produces: current evidence for unit/type/lint gates, image construction, baked configuration, real OCR response, canonical v6 model loading, and CUDA-process activity; no production container is changed.

- [ ] **Step 1: Run the repository-defined machine-learning CPU CI gate**

Run from the repository root:

```bash
mise //machine-learning:ci-unit
```

Expected: the CPU-extra install, format, lint, mypy, and pytest tasks all exit 0. Record the exact pytest pass and skip counts from the output.

- [ ] **Step 2: Verify scope and standard-image isolation**

Run:

```bash
git diff origin/main...HEAD -- machine-learning/uv.lock machine-learning/Dockerfile web server
git diff --check origin/main...HEAD
```

Expected: no diff for the standard lock, standard ML Dockerfile, web, or server; the diff check exits 0.

- [ ] **Step 3: Build the DGX Spark image from the frozen lock**

Run from the repository root:

```bash
docker build --file machine-learning/Dockerfile.dgx-spark \
  --tag immich-ml-dgx-spark:ppocrv6 machine-learning
```

Expected: build exits 0, including the RapidOCR PP-OCRv6/medium assertions and the existing CUDA EP library checks.

- [ ] **Step 4: Inspect the shipped override without starting Immich**

Run:

```bash
docker image inspect immich-ml-dgx-spark:ppocrv6 \
  --format '{{range .Config.Env}}{{println .}}{{end}}' \
  | rg '^MACHINE_LEARNING_OCR_MODEL_OVERRIDE=PP-OCRv6_medium$'

docker run --rm --entrypoint python immich-ml-dgx-spark:ppocrv6 -c \
  "from immich_ml.config import settings; from rapidocr.utils.typings import OCRVersion, ModelType; assert settings.ocr_model_override == 'PP-OCRv6_medium'; assert OCRVersion['PPOCRV6'].value == 'PP-OCRv6'; assert ModelType['MEDIUM'].value == 'medium'; print(settings.ocr_model_override)"
```

Expected: both commands exit 0 and print the exact override value.

- [ ] **Step 5: Start an isolated GPU-enabled acceptance container**

Use an exact task-specific name and first prove it is unused:

```bash
export IMMICH_OCR_ACCEPT_CONTAINER=immich-ml-ocr-v6-acceptance
test -z "$(docker ps -aq --filter name=^/${IMMICH_OCR_ACCEPT_CONTAINER}$)"
docker run -d --rm \
  --name "$IMMICH_OCR_ACCEPT_CONTAINER" \
  --gpus all \
  --publish 127.0.0.1:33003:3003 \
  --volume /cache \
  immich-ml-dgx-spark:ppocrv6
```

Expected: Docker prints one container ID. This container is independent of the production Compose project and uses an anonymous cache volume removed with the container.

If any later acceptance step fails, execute Step 8 immediately before diagnosing the failure so the isolated container cannot remain running accidentally.

- [ ] **Step 6: Wait for health and submit a real OCR request using v5 request names**

Run:

```bash
for attempt in $(seq 1 60); do
  if curl -fsS http://127.0.0.1:33003/ping >/dev/null; then
    break
  fi
  sleep 1
done
curl -fsS http://127.0.0.1:33003/ping

curl -fsS -X POST http://127.0.0.1:33003/predict \
  -F 'entries={"ocr":{"detection":{"modelName":"PP-OCRv5_mobile","options":{"minScore":0.5,"maxResolution":736}},"recognition":{"modelName":"PP-OCRv5_server","options":{"minScore":0.8}}}}' \
  -F 'image=@mobile/assets/feature_message/ocr.webp' \
  | jq -e '
      .ocr as $ocr
      | ($ocr.text | type == "array" and length > 0 and all(.[]; type == "string" and length > 0))
        and ($ocr.box | type == "array" and length > 0 and (length % 8 == 0))
        and ($ocr.boxScore | type == "array" and length > 0)
        and ($ocr.textScore | type == "array" and length > 0)
        and (($ocr.box | length) / 8 == ($ocr.text | length))
        and (($ocr.boxScore | length) == ($ocr.text | length))
        and (($ocr.textScore | length) == ($ocr.text | length))
    '
```

Expected: `/ping` returns `pong`; `/predict` returns HTTP 200 despite the two different v5 names, and `jq` prints only `true` after validating non-empty arrays, non-empty recognized strings, and matching text/box/score counts. The response body and recognized text are not persisted or printed.

- [ ] **Step 7: Validate canonical v6 logs and CUDA activity**

Run:

```bash
docker logs "$IMMICH_OCR_ACCEPT_CONTAINER" 2>&1 \
  | rg "Loading (detection|recognition) model 'PP-OCRv6_medium'"
docker logs "$IMMICH_OCR_ACCEPT_CONTAINER" 2>&1 \
  | rg 'CUDAExecutionProvider'

docker top "$IMMICH_OCR_ACCEPT_CONTAINER" -eo pid= | tr -d ' ' > /tmp/immich-ppocrv6-container-pids.txt
nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader \
  > /tmp/immich-ppocrv6-compute-apps.csv
awk -F, '
  NR == FNR { p[$1] = 1; next }
  { pid = $1; gsub(/^[[:space:]]+|[[:space:]]+$/, "", pid); if (pid in p) found = 1 }
  END { exit found ? 0 : 1 }
' /tmp/immich-ppocrv6-container-pids.txt /tmp/immich-ppocrv6-compute-apps.csv
```

Expected: logs show both canonical `PP-OCRv6_medium` model halves and `CUDAExecutionProvider`; at least one container Python PID is present in NVIDIA's active compute-app list after the real workload. Step 6 already validated the response without persisting it.

- [ ] **Step 8: Stop only the isolated acceptance container**

Resolve and stop the exact validated target:

```bash
test "$(docker inspect --format '{{.Name}}' "$IMMICH_OCR_ACCEPT_CONTAINER")" = "/$IMMICH_OCR_ACCEPT_CONTAINER"
docker stop "$IMMICH_OCR_ACCEPT_CONTAINER"
test -z "$(docker ps -aq --filter name=^/${IMMICH_OCR_ACCEPT_CONTAINER}$)"
```

Expected: the named acceptance container stops and is automatically removed; no production Immich container is touched.

- [ ] **Step 9: Verify the final repository state**

Run:

```bash
git status --short --branch
git log --oneline origin/main..HEAD
```

Expected: the worktree is clean and the log contains the approved design, this implementation plan, and the three implementation commits. Do not deploy or rerun the production OCR queue without a separate explicit instruction.
