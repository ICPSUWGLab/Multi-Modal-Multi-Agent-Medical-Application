# Web Upload Inference Service

## 1) Request to response

### Step A: Client sends multipart form upload

Endpoint: `POST /infer/upload`

Accepted upload field patterns:

- Any field whose name starts with `csv` is treated as a CSV upload.
- Any field whose name starts with `img` or `image` is treated as an image upload.
- Optional text field `person_id` can be supplied.

### Step B: API collects and classifies inputs

Module: `api/web_inference_api.py`

- Parses form data.
- Builds normalized upload objects (`field_name`, `filename`, `payload`).
- Sends the upload sets to the orchestrator.
- Returns HTTP 400 for validation errors (`ValueError`), HTTP 500 for runtime/internal errors.

### Step C: Orchestrator creates request scoped workspace

Module: `pipeline/web_inference_orchestrator.py`

For each call, a new request directory is created under:

- `artifacts/web_requests/<request_id>/`

Subdirectories are created for:

- `inputs/`
- `artifacts/csv/`
- `artifacts/cvar/confidence/`
- `artifacts/corr_matrix/`
- `artifacts/bn_inference/`
- `logs/`

### Step D: Input staging and validation

CSV handling:

- Each uploaded CSV is written into `inputs/`.
- Each CSV must contain exactly one row.

Image handling:

- Direct image files are accepted (`.jpg`, `.jpeg`, `.png`, `.bmp`, `.gif`, `.tif`, `.tiff`, `.webp`).
- ZIP uploads are accepted; the first extracted image is used.

Person ID resolution:

- Priority:
  1. explicit `person_id` field,
  2. first non-empty identifier from uploaded CSV columns (`person_id`, `PatientID`, etc.),
  3. generated fallback ID (`upload_<8hex>`).

### Step E: Model discovery and model assignment

Model root is controlled by `--models_dir` (default `models`).

Discovery behavior:

- Tabular models: `.pkl`, `.joblib`
- Image models: `.pt`, `.pth`
- Search locations: model root and one directory level below it.

Assignment behavior:

- CSV uploads are matched to tabular model slugs using expected column overlap.
- Image uploads are assigned across discovered image model slugs.

### Step F: Manifest generation

The orchestrator writes a one-row request manifest to:

- `artifacts/csv/person_manifest.csv`

This manifest points to staged CSV/image inputs with model-specific keys expected by scoring.

### Step G: Server executes the inference pipeline steps

The orchestrator runs these subprocess steps in order:

1. `scripts/make_person_csv.py`
2. `scripts/cvar.py --metric_suffix confidence`
3. `scripts/make_corr_matrix.py`
4. `scripts/infer_bn_from_outputs.py`

For each step, stdout/stderr are captured in:

- `logs/01_make_person_csv.log`
- `logs/02_cvar_confidence.log`
- `logs/03_corr_matrix.log`
- `logs/04_bn_inference.log`

If any step returns non-zero exit code, the request fails with a runtime error and the log path is included in the error message.

### Step H: Final diagnosis and response shaping

The orchestrator reads generated inference outputs and computes final diagnosis fields.

Diagnosis source priority:

1. `tabular_model_majority`
2. `single_tabular_vote`
3. `first_tabular_model`
4. `bn_inference.pred_state`
5. `unavailable`

It then builds the client response containing:

- `person_id`
- `diagnosis`
- `model_predictions`
- `explanatory_images`

The same payload is written to:

- `artifacts/web_requests/<request_id>/result_summary.json`

An archive is also generated at:

- `artifacts/web_requests/<request_id>/artifacts_bundle.zip`

---

## 2) HTTP API contract

### `GET /health`

Returns:

```json
{
  "status": "ok",
  "config": {
    "python_exe": "python",
    "models_dir": "models",
    "bn_model": "artifacts/bn/bn_model.pkl",
    "bn_reference_csv": "artifacts/csv/person_models_wide.csv",
    "requests_root": "artifacts/web_requests"
  }
}
```

### `POST /infer/upload`

Request type: `multipart/form-data`

Rules:

- At least one file upload is required (CSV and/or image).
- Any provided CSV must have exactly one row.
- `person_id` is optional.

Example response shape:

```json
{
  "person_id": "4758",
  "diagnosis": {
    "alzheimers_yes_no": "yes",
    "alzheimers_binary": 1,
    "source": "first_tabular_model"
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
  "explanatory_images": {
    "bn_overlay_png": "http://127.0.0.1:8000/infer/artifacts/<request_id>/bn_overlay_png",
    "bn_structure_png": "http://127.0.0.1:8000/infer/artifacts/<request_id>/bn_structure_png",
    "association_heatmap_png": "http://127.0.0.1:8000/infer/artifacts/<request_id>/association_heatmap_png",
    "cvar_distribution_png": "http://127.0.0.1:8000/infer/artifacts/<request_id>/cvar_distribution_png",
    "cvar_by_model_png": "http://127.0.0.1:8000/infer/artifacts/<request_id>/cvar_by_model_png"
  }
}
```

### `GET /infer/artifacts/{request_id}/{image_key}`

Returns a generated explanatory image for a prior request.

Allowed `image_key` values:

- `bn_overlay_png`
- `bn_structure_png`
- `association_heatmap_png`
- `cvar_distribution_png`
- `cvar_by_model_png`

Example:

```powershell
curl.exe "http://127.0.0.1:8000/infer/artifacts/<request_id>/cvar_distribution_png" --output cvar_distribution_global.png
```

Error mapping:

- HTTP 400: request/validation errors (missing uploads, malformed CSV, invalid image/zip, etc.)
- HTTP 500: pipeline step failures or unexpected server errors

---

## 3) Run the server

### Environment setup (venv + requirements)

From repo root:

```bash
python -m venv .venv
```

Activate virtual environment:

```powershell
.\.venv\Scripts\Activate.ps1
```

```bash
source .venv/bin/activate
```

Install dependencies from [`requirements.txt`](requirements.txt):

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

---

Install dependencies (minimum practical set for this workflow):

```bash
pip install fastapi uvicorn python-multipart pandas numpy scipy matplotlib joblib pgmpy
```

Start API from repo root:

```bash
python scripts/web_inference_api.py --host 127.0.0.1 --port 8000 --models_dir models --python python
```

PowerShell (Windows, explicit interpreter path recommended):

```powershell
$PY = "C:/Users/cpslab/anaconda3/envs/sample/python.exe"
python scripts/web_inference_api.py --host 127.0.0.1 --port 8000 --models_dir models --python $PY
```

### API runtime options

- `--host` (default: `127.0.0.1`)
- `--port` (default: `8000`)
- `--python` (default: `python`) - executable used by subprocess pipeline steps
- `--models_dir` (default: `models`)
- `--bn_model` (default: `artifacts/bn/bn_model.pkl`)
- `--bn_reference_csv` (default: `artifacts/csv/person_models_wide.csv`)
- `--requests_root` (default: `artifacts/web_requests`)

Interpreter note:

- CLI and API both launch subprocess pipeline steps. If you are in a venv, pass the same interpreter explicitly so subprocesses use the same environment:

```powershell
python scripts/web_inference_cli.py --python .\.venv\Scripts\python.exe ...
python scripts/web_inference_api.py --python .\.venv\Scripts\python.exe ...
```

---

## 4) Example API requests (PowerShell)

### From repo root (relative file paths)

```powershell
curl.exe -X POST "http://127.0.0.1:8000/infer/upload" `
  -F "csv=@test/cases/yes_csv1.csv" `
  -F "csv=@test/cases/yes_csv2.csv" `
  -F "img=@test/cases/yes_img1.jpg" `
  -F "img=@test/cases/yes_img2.jpg" `
  -F "person_id=pid-77"
```

### From outside repo root (absolute file paths)

```powershell
$ROOT = "C:/Users/cpslab/Downloads/Alex"
curl.exe -X POST "http://127.0.0.1:8000/infer/upload" `
  -F "csv=@$ROOT/test/cases/yes_csv1.csv" `
  -F "csv=@$ROOT/test/cases/yes_csv2.csv" `
  -F "img=@$ROOT/test/cases/yes_img1.jpg" `
  -F "img=@$ROOT/test/cases/yes_img2.jpg" `
  -F "person_id=pid-77"
```
---
## 5) CLI runner

### CSV-only (YES)

```bash
python scripts/web_inference_cli.py \
  --csv test/cases/yes_csv1.csv \
  --csv test/cases/yes_csv2.csv \
  --models_dir models \
  --json_out test/out/cli_yes_csv_only.json
```

### CSV-only (NO)

```powershell
python scripts/web_inference_cli.py `
  --csv test/cases/no_csv1.csv `
  --csv test/cases/no_csv2.csv `
  --models_dir models `
  --json_out test/out/cli_no_csv_only.json
```

### With images

```powershell
python scripts/web_inference_cli.py `
  --csv test/cases/yes_csv1.csv `
  --csv test/cases/yes_csv2.csv `
  --img test/cases/yes_img1.jpg `
  --img test/cases/yes_img2.jpg `
  --models_dir models `
  --json_out test/out/cli_yes_csv_img.json
```

### Legacy argument path (`--csv1/--csv2/--img1/--img2`)

```powershell
python scripts/web_inference_cli.py `
  --csv1 test/cases/yes_csv1.csv `
  --csv2 test/cases/yes_csv2.csv `
  --img1 test/cases/yes_img1.jpg `
  --img2 test/cases/yes_img2.jpg `
  --models_dir models `
  --json_out test/out/cli_legacy_2csv_2img.json
```

### ZIP image path

```powershell
Compress-Archive -Path test/cases/yes_img1.jpg -DestinationPath test/out/yes_img1.zip -Force
python scripts/web_inference_cli.py `
  --csv test/cases/yes_csv1.csv `
  --csv test/cases/yes_csv2.csv `
  --img test/out/yes_img1.zip `
  --img test/cases/yes_img2.jpg `
  --models_dir models `
  --json_out test/out/cli_yes_zip_img.json
```

`--img` accepts either a direct image file or a ZIP containing image files.

### Validation failure path

```powershell
python scripts/web_inference_cli.py
```
---

## 6) Implementation map

- Entry script: `scripts/web_inference_api.py`
- API layer: `api/web_inference_api.py`
- Core orchestration logic: `pipeline/web_inference_orchestrator.py`
- Subprocess script wrappers: `scripts/make_person_csv.py`, `scripts/cvar.py`, `scripts/make_corr_matrix.py`, `scripts/infer_bn_from_outputs.py`
- Person-level scoring: `pipeline/make_person_csv.py`
- Risk summary plots: `risk/cvar.py`
- Association/correlation artifacts: `pipeline/make_corr_matrix.py`
- BN inference from model outputs: `bn/infer_bn_from_outputs.py`
- Shared path resolution: `shared/path_policy.py`
- Artifact constants/contracts: `shared/artifact_contracts.py`

---

## 7) Contract tests for response payload

Contract validation for the returned response shape is covered by:

- `test/integration/test_diagnosis_contract_snapshots.py`
- `test/cases/yes_result.json`
- `test/cases/no_result.json`

These tests assert top-level keys, diagnosis labels, model prediction fields, and explanatory image key constraints.

---

## 8) API test (PowerShell)

Start with:

```powershell
$ROOT = "C:/Users/cpslab/Downloads/Alex"
```

### A) `GET /health`

```powershell
curl.exe http://127.0.0.1:8000/health
```

### B) Repeated upload fields (`csv`, `img`) + `person_id`

```powershell
curl.exe -X POST "http://127.0.0.1:8000/infer/upload" `
  -F "csv=@$ROOT/test/cases/yes_csv1.csv" `
  -F "csv=@$ROOT/test/cases/yes_csv2.csv" `
  -F "img=@$ROOT/test/cases/yes_img1.jpg" `
  -F "img=@$ROOT/test/cases/yes_img2.jpg" `
  -F "person_id=pid-77"
```

The `explanatory_images` object in this response contains absolute URLs. Each key can be fetched directly.

```powershell
curl.exe "http://127.0.0.1:8000/infer/artifacts/<request_id>/bn_overlay_png" --output bn_overlay.png
curl.exe "http://127.0.0.1:8000/infer/artifacts/<request_id>/bn_structure_png" --output bn_structure.png
curl.exe "http://127.0.0.1:8000/infer/artifacts/<request_id>/association_heatmap_png" --output association_heatmap.png
curl.exe "http://127.0.0.1:8000/infer/artifacts/<request_id>/cvar_distribution_png" --output cvar_distribution_global.png
curl.exe "http://127.0.0.1:8000/infer/artifacts/<request_id>/cvar_by_model_png" --output cvar_by_model.png
```

### C) Legacy upload field names (`csv1`, `csv2`, `img1`, `img2`)

```powershell
curl.exe -X POST "http://127.0.0.1:8000/infer/upload" `
  -F "csv1=@$ROOT/test/cases/yes_csv1.csv" `
  -F "csv2=@$ROOT/test/cases/yes_csv2.csv" `
  -F "img1=@$ROOT/test/cases/yes_img1.jpg" `
  -F "img2=@$ROOT/test/cases/yes_img2.jpg"
```

### D) `image*` prefix handling (`image` field)

```powershell
curl.exe -X POST "http://127.0.0.1:8000/infer/upload" `
  -F "csv=@$ROOT/test/cases/yes_csv1.csv" `
  -F "image=@$ROOT/test/cases/yes_img1.jpg"
```

### E) CSV-only upload

```powershell
curl.exe -X POST "http://127.0.0.1:8000/infer/upload" `
  -F "csv=@$ROOT/test/cases/yes_csv1.csv" `
  -F "csv=@$ROOT/test/cases/yes_csv2.csv"
```

### F) Validation error path (no uploads)

```powershell
curl.exe -X POST "http://127.0.0.1:8000/infer/upload" -F "person_id=only-text"
```
