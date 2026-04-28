# Web Upload Inference Service

Request based inference pipeline for tabular and image Alzheimer models with generated explainability artifacts (CVaR, correlation, Bayesian-network structure/overlay graphs).

## What this service does

For each `POST /infer/upload` request, the system:

1. Stages uploads into a new request folder.
2. Scores uploaded records/images with discovered models.
3. Builds request artifacts (wide model CSV, CVaR, correlations, BN posterior + graphs).
4. Returns a diagnosis payload with artifact URLs.

Main entry point: [`run_upload_inference()`](pipeline/web_inference_orchestrator.py:819)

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
- `csv_model_trace`
- `image_model_trace`
- `explanatory_images`

`csv_model_trace` groups tabular predictions by uploaded CSV, and each CSV entry includes one prediction per tabular model that used that CSV.
When served through the API, `csv_model_trace[].input_csv` is converted into a browser-safe URL for the staged request CSV.

`image_model_trace` groups predictions by uploaded image, and each image entry includes one prediction per discovered image model.
When served through the API, `image_model_trace[].input_image` is converted into a browser-safe URL for the staged request image.

Example response shape:

```json
{
  "person_id": "4758",
  "diagnosis": {
    "alzheimers_yes_no": "yes",
    "alzheimers_binary": 1,
    "source": "tabular_model_majority"
  },
  "model_predictions": [
    {
      "model_slug": "alzheimer_s_disease_dataset",
      "model_name": "alzheimer_s_disease_dataset.pkl",
      "model_type": "tabular",
      "pred_label": 1,
      "confidence": 0.8625,
      "alzheimers_yes_no": "yes"
    }
  ],
  "csv_model_trace": [
    {
      "input_csv": "http://127.0.0.1:8000/infer/inputs/req_.../inputs/csv1_normalized.csv",
      "predictions": [
        {
          "model_slug": "alzheimer_s_disease_dataset",
          "model_name": "alzheimer_s_disease_dataset.pkl",
          "pred_label": 1,
          "pred_class": null,
          "true_label": null,
          "confidence": 0.8625,
          "correct": null,
          "alzheimers_yes_no": "yes"
        }
      ]
    }
  ],
  "image_model_trace": [
    {
      "input_image": "http://127.0.0.1:8000/infer/inputs/req_.../inputs/img1_yes_img1.jpg",
      "predictions": [
        {
          "model_slug": "alzheimer_mri_4_classes_dataset",
          "model_name": "alzheimer_mri_4_classes_dataset.pt",
          "pred_label": 1,
          "pred_class": "MildDemented",
          "confidence": 0.88,
          "alzheimers_yes_no": null
        },
        {
          "model_slug": "alzheimer_s_disease_multiclass_images_dataset",
          "model_name": "alzheimer_s_disease_multiclass_images_dataset.pt",
          "pred_label": 0,
          "pred_class": "NonDemented",
          "confidence": 0.91,
          "alzheimers_yes_no": "no"
        }
      ]
    }
  ],
  "explanatory_images": {
    "bn_overlay_png": "http://127.0.0.1:8000/infer/artifacts/req_.../bn_overlay_png"
  }
}
```

### `GET /infer/artifacts/{request_id}/{image_key}`

Allowed keys:

- `bn_overlay_png`
- `bn_structure_png`
- `association_heatmap_png`
- `cvar_distribution_png`
- `cvar_by_model_png`

### `GET /infer/inputs/{request_id}/{input_rel_path}`

Serves a staged uploaded image from the request `inputs/` folder so the frontend can render image-specific result previews.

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

## Model assignment behavior

### Tabular uploads

CSV files are matched to tabular model slugs by expected column overlap:

- scoring: [`_score_tabular_upload_for_slug()`](pipeline/web_inference_orchestrator.py:319)
- assignment: [`_assign_csv_uploads_to_slugs()`](pipeline/web_inference_orchestrator.py:353)

### Image uploads

All uploaded images are evaluated by each discovered image model slug:

- [`_assign_image_uploads_to_slugs()`](pipeline/web_inference_orchestrator.py:422)

---

## BN graph behavior

BN inference step:

- script: [`scripts/infer_bn_from_outputs.py`](scripts/infer_bn_from_outputs.py)
- core: [`bn/infer_bn_from_outputs.py`](bn/infer_bn_from_outputs.py)

Current rendering behavior:

- request-specific graph node scope (used evidence + target)
- structure and overlay share the same per-request node positions
- overlay includes node-level annotations (model nodes: `pred/conf`, target: `pred/prob`)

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
