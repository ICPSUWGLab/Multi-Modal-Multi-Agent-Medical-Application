# Web Upload Inference Service

Request-scoped inference pipeline for tabular + image Alzheimer models with generated explainability artifacts (CVaR, correlation, Bayesian-network structure/overlay graphs).

## What this service does

For each `POST /infer/upload` request, the system:

1. Stages uploads into a new request folder.
2. Scores uploaded records/images with discovered models.
3. Builds request artifacts (wide model CSV, CVaR, correlations, BN posterior + graphs).
4. Returns a compact diagnosis payload with artifact URLs.

Main orchestration entry point: [`run_upload_inference()`](pipeline/web_inference_orchestrator.py:819)

---

## Project entry points

- API server: [`api/web_inference_api.py`](api/web_inference_api.py)
- CLI wrapper: [`api/web_inference_cli.py`](api/web_inference_cli.py)
- Core orchestrator: [`pipeline/web_inference_orchestrator.py`](pipeline/web_inference_orchestrator.py)
- BN inference renderer: [`bn/infer_bn_from_outputs.py`](bn/infer_bn_from_outputs.py)

---

## Quick start

### 1) Create and activate venv

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### 2) Install dependencies

```powershell
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 3) Run API

```powershell
python -m api.web_inference_api --host 127.0.0.1 --port 8000 --python .\.venv\Scripts\python.exe
```

Health check:

```powershell
curl.exe http://127.0.0.1:8000/health
```

---

## API contract

### `GET /health`

Returns runtime status + active config.

### `POST /infer/upload`

Multipart form upload.

Accepted fields:

- Any field starting with `csv` → CSV upload.
- Any field starting with `img` or `image` → image upload.
- Optional text field `person_id`.

Rules:

- At least one upload is required.
- Every CSV must contain exactly one row.

Response includes:

- `person_id`
- `diagnosis`
- `model_predictions`
- `explanatory_images` (absolute URLs)

### `GET /infer/artifacts/{request_id}/{image_key}`

Allowed keys:

- `bn_overlay_png`
- `bn_structure_png`
- `association_heatmap_png`
- `cvar_distribution_png`
- `cvar_by_model_png`

---

## Example requests

### Full request (2 CSV + 2 images)

```powershell
curl.exe -X POST "http://127.0.0.1:8000/infer/upload" `
  -F "csv1=@test/cases/yes_csv1.csv" `
  -F "csv2=@test/cases/yes_csv2.csv" `
  -F "img1=@test/cases/yes_img1.jpg" `
  -F "img2=@test/cases/yes_img2.jpg"
```

### CSV-only

```powershell
curl.exe -X POST "http://127.0.0.1:8000/infer/upload" `
  -F "csv=@test/cases/yes_csv1.csv" `
  -F "csv=@test/cases/yes_csv2.csv"
```

### Image-only

```powershell
curl.exe -X POST "http://127.0.0.1:8000/infer/upload" `
  -F "img=@test/cases/yes_img1.jpg"
```

---

## Request artifact layout

For each request id `req_...`, outputs are written under:

- `artifacts/web_requests/<request_id>/inputs/`
- `artifacts/web_requests/<request_id>/artifacts/csv/`
- `artifacts/web_requests/<request_id>/artifacts/cvar/confidence/`
- `artifacts/web_requests/<request_id>/artifacts/corr_matrix/`
- `artifacts/web_requests/<request_id>/artifacts/bn_inference/`
- `artifacts/web_requests/<request_id>/logs/`
- `artifacts/web_requests/<request_id>/result_summary.json`
- `artifacts/web_requests/<request_id>/artifacts_bundle.zip`

Artifact collection logic: [`_collect_artifacts()`](pipeline/web_inference_orchestrator.py:537)

---

## Model assignment behavior (important)

### Tabular uploads

CSV files are matched to tabular model slugs by expected-column overlap:

- scoring: [`_score_tabular_upload_for_slug()`](pipeline/web_inference_orchestrator.py:319)
- assignment: [`_assign_csv_uploads_to_slugs()`](pipeline/web_inference_orchestrator.py:353)

### Image uploads

Image files are assigned by positional modulo across discovered image slugs:

- [`_assign_image_uploads_to_slugs()`](pipeline/web_inference_orchestrator.py:422)

That means one uploaded image can feed multiple image-model slugs when uploads are fewer than discovered image models.

---

## BN graph behavior

BN inference step:

- script: [`scripts/infer_bn_from_outputs.py`](scripts/infer_bn_from_outputs.py)
- core: [`bn/infer_bn_from_outputs.py`](bn/infer_bn_from_outputs.py)

Current rendering behavior:

- request-specific graph node scope (used evidence + target)
- structure and overlay share the same per-request node positions
- overlay includes node-level annotations (`raw`, discretized `state`, target `pred/prob`)

---

## CLI usage

Run via CLI wrapper:

```powershell
python -m api.web_inference_cli `
  --csv test/cases/yes_csv1.csv `
  --csv test/cases/yes_csv2.csv `
  --img test/cases/yes_img1.jpg `
  --img test/cases/yes_img2.jpg `
  --python .\.venv\Scripts\python.exe `
  --json_out artifacts\cli_result.json
```

---

## Tests

Key tests:

- API: [`test/unit/test_web_inference_api.py`](test/unit/test_web_inference_api.py)
- CLI: [`test/unit/test_web_inference_cli.py`](test/unit/test_web_inference_cli.py)
- Diagnosis aggregation: [`test/unit/test_diagnosis_aggregation.py`](test/unit/test_diagnosis_aggregation.py)
- BN graph scope/annotations: [`test/unit/test_bn_infer_graph_scope.py`](test/unit/test_bn_infer_graph_scope.py)
- Contract snapshots: [`test/integration/test_diagnosis_contract_snapshots.py`](test/integration/test_diagnosis_contract_snapshots.py)

Run tests:

```powershell
.\.venv\Scripts\python.exe -m pytest -q
```
