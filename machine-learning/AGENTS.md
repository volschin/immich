# Machine Learning Working Agreements

## Scope

These instructions apply to the entire `machine-learning/` tree, including
`Dockerfile.dgx-spark`. Follow the repository-wide instructions as well.

Keep every change limited to the current goal. Before editing, inspect the
working tree and preserve unrelated or pre-existing changes.

## Standard and DGX Spark boundaries

- Decide explicitly whether a change is shared ML behavior or DGX-Spark-only
  behavior. Do not widen a DGX-Spark task into the standard ML image, server,
  web, mobile, Compose, or production configuration.
- Put shared Python behavior in `immich_ml/` only when the shared behavior is
  part of the goal. Gate DGX-only behavior with the existing DGX configuration
  boundary instead of changing the standard runtime implicitly.
- Treat `Dockerfile` and `Dockerfile.dgx-spark` as independent image contracts.
  A change to one does not authorize a matching change to the other.
- Do not start model reprocessing, face refreshes, OCR jobs, image publishing,
  deployment, or other production mutations unless they are explicitly
  requested.

## Dependencies and lockfiles

- `pyproject.toml` defines the Python dependencies. `uv.lock` is the standard
  lockfile; `uv.dgx-spark.lock` is the separate DGX Spark lockfile used by
  `Dockerfile.dgx-spark`.
- Never copy one lockfile over the other or assume that updating one updates
  the other. Inspect both after upstream dependency changes.
- Update only the lockfile required by the goal. When regenerating the DGX
  lockfile, follow the alternate-lock procedure documented in
  `Dockerfile.dgx-spark` and preserve its OpenCV override.
- Review the resulting dependency diff. Do not accept unrelated upgrades or
  lockfile churn.

## Python changes and verification

- Add focused tests alongside behavior changes and preserve fail-closed error
  handling. Do not introduce fallbacks unless the goal explicitly requires
  them.
- Use focused tests while iterating. Before claiming an ML code or dependency
  change is complete, run `mise //machine-learning:ci-unit` from the repository
  root and inspect the full result.
- `ci-unit` verifies the standard CPU test environment; it does not prove that
  the DGX image builds, loads its CUDA provider, or executes work on the GPU.
- Check `git status` and the diff before and after verification. Keep tool-made
  changes only when they are required by the goal, and never discard unrelated
  user changes.
- Documentation-only changes require a focused diff/content check; do not run
  the full ML suite solely for Markdown edits.

## `Dockerfile.dgx-spark`

- This file is the custom ARM64 NVIDIA GB10/CUDA image. Keep its changes
  DGX-Spark-only unless the task explicitly expands the scope.
- Preserve immutable base-image and tool-image digests. Version bumps require
  review of the exact upstream artifact and a deliberate digest update.
- Verify the ONNX Runtime wheel hash, Python ABI, ARM64 architecture, and CUDA/cuDNN
  compatibility together. A source build must also verify CUDA architectures and
  the linked CUTLASS/LLM symbols.
- Keep build-only packages in the builder stage.
- Preserve the build-time checks that reject a shadowing CPU ONNX Runtime,
  require `CUDAExecutionProvider`, and `dlopen` the CUDA provider library.
  Provider enumeration alone is insufficient because ONNX Runtime can still
  fall back to CPU when the provider library cannot load.
- Treat `MACHINE_LEARNING_OCR_MODEL_OVERRIDE=PP-OCRv6_medium` and
  `MACHINE_LEARNING_FACE_ROTATIONS=true` as intentional DGX image policy. Do
  not move, remove, or generalize either setting without explicit scope and
  corresponding tests.
- Review every ONNX Runtime upgrade for telemetry behavior before building it.
  For versions whose build wrapper supports telemetry, compile it out with the
  upstream no-telemetry option and fail the build unless the generated CMake
  cache proves `onnxruntime_USE_TELEMETRY:BOOL=OFF`. A runtime environment
  variable alone is not sufficient for an image built from source here. For the
  official wheel, use the upstream ORT_DISABLE_TELEMETRY setting before import.
- Do not weaken build assertions or replace hard failures with silent CPU,
  OCR-model, or feature fallbacks to make a build pass.

## DGX image acceptance

- Build the exact `Dockerfile.dgx-spark` artifact on a compatible ARM64/CUDA
  builder before claiming image compatibility. Record the source revision,
  build arguments, base digests, and resulting immutable image digest.
- Build success is not runtime acceptance. On DGX Spark, verify the shipped
  image health, create a real ML session or inference workload, and prove
  actual GPU activity. Keep OCR and image-derived acceptance artifacts free of
  plaintext or other sensitive payloads.
- A rollout is a separate operation. Before any authorized deployment, inspect
  the current live state, prepare a rollback path, change only the intended ML
  image reference, and verify unrelated services remain unchanged.

## Upstream ML workflows

- Install with `uv sync --extra cpu`; run tools through `uv run` or the mise tasks.
- `mise //machine-learning:check` is `mypy --strict`, and ruff enforces line length 120. Code must pass both.
- `immich_ml/main.py` is the app (`/predict`, `/ping`); `pipeline.py` composes the Clip, FacialRecognition and Ocr pipelines.

## Skills

- **Add or change a model**: models live in `immich_ml/models/{clip,facial_recognition,ocr}/` and extend `InferenceModel` in `models/base.py`, which downloads weights with Hugging Face `snapshot_download` into the cache folder. Loaded models are kept in `models/cache.py` `ModelCache`, keyed by class, name and graph, with TTL eviction. Execution backends (ONNX Runtime, RKNN, Arm NN) are in `immich_ml/sessions/`.
- **Run tests**: the upstream suite is in `test_main.py`. One class with `uv run pytest test_main.py -k TestCache`, one test with `test_main.py::TestCLIP::test_name`. `mise //machine-learning:test-full` downloads real models and runs the prediction endpoint tests.
