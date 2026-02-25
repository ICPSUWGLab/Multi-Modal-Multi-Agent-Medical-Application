## One command to run full pipeline

Run from `Summer2025/models_eval`:

```bash
python scripts/run_full_pipeline.py
```

On Windows, if `python` on PATH points to Microsoft Store aliases, use the launcher wrapper from the models_eval root:

```bat
run_full_pipeline.cmd
```

This command initiates the full flow:

1) Train tabular models (`train_csv_models.py`)
2) Train image models (`train_image_models.py`)
3) Build person manifest (`make_person_manifest.py`)
4) Generate per-person long/wide model outputs (`make_person_csv.py`)
5) Build correlation/association outputs (`make_corr_matrix.py`)
6) Learn Bayesian network + BN artifacts (`learn_ bayesian_network.py`)

Useful flags:

```bash
python scripts/run_full_pipeline.py --dry_run
python scripts/run_full_pipeline.py --skip_image_train
python scripts/run_full_pipeline.py --skip_corr --skip_bn
python scripts/run_full_pipeline.py --image_epochs 5 --image_batch_size 16
python scripts/run_full_pipeline.py --use_pretrained_models --pretrained_models_dir datasets
```

Windows wrapper examples:

```bat
run_full_pipeline.cmd --dry_run
run_full_pipeline.cmd --skip_image_train
run_full_pipeline.cmd --use_pretrained_models --pretrained_models_dir datasets
```

By default, the program uses the existing Alzheimer dataset ZIPs already referenced by the project scripts. It also syncs trained tabular model files (`.pkl`/`.joblib`) into `datasets/` before `make_person_csv.py` so model discovery works with the current `--models_dir datasets` convention.

## Use with preexisting models

You can run the pipeline without retraining by using preexisting model artifacts:

```bash
python scripts/run_full_pipeline.py \
  --use_pretrained_models \
  --pretrained_models_dir datasets \
  --dry_run
```

Process Flow:

- Skips tabular model training (`train_csv_models.py`)
- Skips image model training (`train_image_models.py`)
- Skips tabular model sync into `datasets/`
- Continues with manifest creation, person-level scoring, corr matrix, and BN learning using models discovered under `--pretrained_models_dir` (or `--models_dir`)

If your pretrained models are stored outside `datasets/`, point `--pretrained_models_dir` to that folder.

## Path policy

- Prefer relative paths rooted at `Summer2025/models_eval`.
- All scripts resolve input paths through `path_policy.py`.
- Output directories are created via shared helpers and default under `artifacts/`.
- Manifest-stored file paths are normalized to portable `/` separators.

## Web upload inference API (single-person upload, pretrained models)

This project now includes a lightweight API entrypoint for web interfaces that need
inference-only processing for a **single person upload** using pretrained models.

Input contract for the upload:

- 2 tabular files (matching the two tabular model schemas)
- 2 image inputs (matching the two image model families)

Row-count behavior:

- Each uploaded CSV must contain **exactly 1 row**.

Script:

- `scripts/web_inference_api.py`

What it does per request:

1) Accept two tabular CSV uploads (`csv1`, `csv2`) and two image uploads (`img1`, `img2`).
2) Build a request-scoped manifest.
3) Run targetless per-person scoring using pretrained models (`make_person_csv.py --allow_missing_target`).
4) Run confidence-only CVaR (`cvar.py --metric_suffix confidence`).
5) Run correlation/association artifacts (`make_corr_matrix.py`).
6) Run pretrained BN inference from model-output evidence only (`infer_bn_from_outputs.py`) with no BN retraining.
7) Return artifact paths and create a ZIP bundle for download.

### Install API dependencies

```bash
pip install fastapi uvicorn python-multipart
```

For BN inference endpoints/scripts, install:

```bash
pip install pgmpy
```

### Start the API

Run from `Summer2025/models_eval`:

```bash
python scripts/web_inference_api.py --host 127.0.0.1 --port 8000
```

Optional flags:

- `--python` Python executable used for subprocess pipeline scripts.
- `--models_dir` pretrained models root (default: `datasets`).
- `--bn_model` pretrained BN model file (default: `artifacts/bn/bn_model.pkl`).
- `--bn_reference_csv` reference CSV for BN evidence discretization (default: `artifacts/csv/person_models_wide.csv`).
- `--requests_root` root for request-scoped outputs (default: `artifacts/web_requests`).

### Endpoints

- `GET /health`
- `POST /infer/upload`

`POST /infer/upload` expects multipart form files:

- `csv1`: tabular CSV with exactly 1 row
- `csv2`: tabular CSV with exactly 1 row
- `img1`: image file or ZIP of images for image model family #1
- `img2`: image file or ZIP of images for image model family #2

Behavior notes:

- If `person_id` is missing, it is auto-injected.
- `csv1` and `csv2` must resolve to the same `person_id` set.
- Upload flow is inference-only (pretrained models + pretrained BN inference).
- No training or BN relearning is executed in this API path.

### Example request (PowerShell)

```powershell
curl.exe -X POST "http://127.0.0.1:8000/infer/upload" ^
  -F "csv1=@input_csv1.csv" ^
  -F "csv2=@input_csv2.csv" ^
  -F "img1=@input_img1.zip" ^
  -F "img2=@input_img2.zip"
```

Response includes:

- request id/time
- uploaded row counts per CSV and internal record count
- relative artifact paths
- bundle zip path

Primary generated artifacts per request:

- `artifacts/csv/person_manifest.csv`
- `artifacts/csv/person_models_wide.csv`
- `artifacts/cvar/confidence/cvar_summary.{csv,json}`
- `artifacts/corr_matrix/association_matrix_all.csv`
- `artifacts/bn_inference/bn_posteriors.{csv,json}`
- `artifacts/bn_inference/bn_graph_inference_structure.png`
- `artifacts/bn_inference/bn_graph_inference_overlay_<person_id>.png`
- `artifacts_bundle.zip`

## BN inference from model outputs (standalone)

Script:

- `scripts/infer_bn_from_outputs.py`

Purpose:

- Load a pretrained BN (`bn_model.pkl`).
- Consume request-time `person_models_wide.csv`.
- Use selected model-output evidence columns (default: `mN_confidence`).
- Produce per-person target posteriors without retraining BN.
- Render inference-time BN graph artifacts:
  - static pretrained BN structure graph
  - request overlay graph with evidence states + posterior summary

Example:

```bash
python scripts/infer_bn_from_outputs.py \
  --csv artifacts/csv/person_models_wide.csv \
  --bn_model artifacts/bn/bn_model.pkl \
  --reference_csv artifacts/csv/person_models_wide.csv \
  --out_dir artifacts/bn_inference \
  --evidence_suffix confidence
```

## Shared helpers

- `path_policy.py`
  - `resolve_existing_path(...)`
  - `resolve_output_dir(...)`
  - `candidate_roots(...)`
  - `to_portable(...)`
- `artifact_contracts.py`
  - canonical filenames:
    - `person_manifest.csv`
    - `manifest_coverage.csv`
    - `person_models_wide.csv`
    - `person_model_prefix_map.json`
    - `metrics.json`
    - `calibration_data.json`
    - `reliability.png`
  - schema checks:
    - `require_columns(...)`
    - `detect_model_metric_columns(...)`

## Recommended execution order

Run from `Summer2025/models_eval` for simplest relative paths.

1) Build manifest

```bash
python scripts/make_person_manifest.py \
  --out_dir artifacts/csv
```

2) Evaluate per-person model outputs

```bash
python scripts/make_person_csv.py \
  --person_manifest artifacts/csv/person_manifest.csv \
  --models_dir datasets \
  --out_dir artifacts/csv
```

3) Correlation/association report

```bash
python scripts/make_corr_matrix.py \
  --csv artifacts/csv/person_models_wide.csv \
  --out_dir artifacts/corr_matrix
```

4) Bayesian network learning

```bash
python "scripts/learn_ bayesian_network.py" \
  --csv artifacts/csv/person_models_wide.csv \
  --out_dir artifacts/bn
```

5) Reliability plot from tabular calibration

```bash
python scripts/make_reliability_plot.py \
  --calib_json artifacts/calibration_data.json \
  --out_png artifacts/reliability.png
```

## Notes

- `train_csv_models.py` now resolves dataset paths with shared policy and writes to normalized artifact roots.
- `train_image_models.py` now resolves zip input and output directories using shared policy.
