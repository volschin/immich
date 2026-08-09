# DGX Spark PP-OCRv6 Medium Override Design

## Goal

Make the DGX Spark machine-learning image use `PP-OCRv6_medium` for every OCR request without changing the Immich server image or web interface. The selected PP-OCRv5 model name sent by the server is intentionally ignored by this image.

The change must not alter the behavior of any other Immich machine-learning image.

## Scope

- Extend the shared machine-learning OCR implementation so it can resolve and download RapidOCR's PP-OCRv6 medium detection and recognition models.
- Add an optional machine-learning model-name override and enable it only in `Dockerfile.dgx-spark`.
- Keep PP-OCRv5 behavior unchanged when the override is absent.
- Add focused tests for override resolution, cache identity, download parameters, and unchanged default behavior.
- Verify the DGX Spark image with its existing RapidOCR 3.9.2 dependency.

The following are out of scope:

- Changes to the Immich server image, server configuration schema, API, or web interface.
- Adding PP-OCRv6 to the model selector.
- Supporting PP-OCRv6 tiny or small models.
- Falling back to PP-OCRv5 when PP-OCRv6 fails.
- Automatically reprocessing existing assets after deployment.

## Architecture

### Target-specific activation

Add an optional `MACHINE_LEARNING_OCR_MODEL_OVERRIDE` setting to the machine-learning service. It is unset by default and accepts only `PP-OCRv6_medium`; any other configured value fails settings validation during startup. `Dockerfile.dgx-spark` sets it to `PP-OCRv6_medium`.

The setting exists in shared machine-learning code, but it changes behavior only when explicitly set. Standard CPU, CUDA, OpenVINO, ROCm, ARM NN, and RKNN images therefore retain their existing OCR model selection.

### Canonical model resolution

Normalize the OCR model name at the model-cache boundary before constructing the cache key or model instance:

- For OCR requests with the override set, use `PP-OCRv6_medium`.
- For all other tasks and for OCR without the override, preserve the requested model name.

This boundary covers ordinary inference and configured model preloading. It also ensures that different PP-OCRv5 choices from the unchanged web interface map to one detector and one recognizer rather than creating duplicate PP-OCRv6 model instances.

### PP-OCRv6 model loading

Register `PP-OCRv6_medium` as a Paddle OCR model. Detection and recognition select their RapidOCR download parameters from the canonical model name:

- OCR version: `OCRVersion.PPOCRV6`
- Model type: `RapidModelType.MEDIUM`
- Runtime format: ONNX, using Immich's existing `OrtSession`
- Recognition language: the unified PP-OCRv6 multilingual model

Existing PP-OCRv5 mappings remain unchanged. The DGX Spark dependency lock already resolves RapidOCR 3.9.2, which provides the required PP-OCRv6 enums and hosted ONNX model metadata. The standard dependency lock does not need to change because images using it never enable the override.

## Request Flow

1. The unchanged Immich server sends an OCR request containing its configured PP-OCRv5 model name.
2. The DGX Spark ML service parses the request and determines the normal OCR dependency order.
3. At the model-cache boundary, it replaces the requested OCR model name with `PP-OCRv6_medium`.
4. Detection and recognition resolve to their PP-OCRv6 medium ONNX artifacts and share the canonical disk-cache location.
5. Immich's existing OCR preprocessing, inference, postprocessing, and response schema remain unchanged.
6. The server stores the returned OCR text and boxes exactly as before.

## Failure Behavior

The override is authoritative. If the PP-OCRv6 model cannot be resolved, downloaded, loaded, or executed, the existing machine-learning error path returns a failed request to the Immich server. The implementation must not retry with PP-OCRv5 or silently run any model other than PP-OCRv6 medium.

Startup preloading, when configured, follows the same rule and fails visibly if PP-OCRv6 medium cannot load.

## Testing and Acceptance

Focused automated tests must prove:

- OCR requests are normalized to `PP-OCRv6_medium` only when the override is set.
- Detection and recognition use canonical cache keys independent of the PP-OCRv5 name sent by the server.
- PP-OCRv6 medium resolves to `PPOCRV6` and `MEDIUM` download parameters for both model halves.
- Without the override, existing PP-OCRv5 model selection and cache identity remain unchanged.
- Non-OCR model selection is unaffected.
- No fallback to PP-OCRv5 exists.

DGX Spark image acceptance must additionally prove:

- The image builds from `Dockerfile.dgx-spark` with the frozen DGX dependency lock.
- The shipped environment reports RapidOCR with PP-OCRv6 and medium-model support.
- A real OCR request loads both PP-OCRv6 medium ONNX models and returns the existing OCR response shape.
- ONNX Runtime uses the CUDA execution provider during that workload.
- A fresh image inspection confirms that only the DGX Spark image sets the override.

## Deployment

Deploy the rebuilt DGX Spark ML image without changing the Immich server container. Existing OCR records are not migrated automatically. After live acceptance, rerun Immich's OCR job for the assets that should receive PP-OCRv6 results.
