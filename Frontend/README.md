# Frontend Web Application

This folder contains the React frontend for the Alzheimer's inference web application. It is the browser client that accepts uploaded CSV and image inputs, sends them to the backend inference API, renders the returned diagnosis and model outputs, displays generated artifact images, and stores completed runs in browser history for later review.

The app is built with React, TypeScript, Vite, Tailwind CSS, and React Router.

## Purpose

The frontend is responsible for:

- collecting one or more CSV files and/or image files from the user
- accepting an optional `person_id`
- validating uploaded image files before submission
- sending a multipart request to `POST /infer/upload`
- rendering diagnosis, per-model predictions, CSV test traces, image test traces, and explanatory images
- allowing artifact preview and download
- saving completed runs to browser `localStorage`
- re-rendering saved runs on the History page

This means the frontend is mostly a thin orchestration and presentation layer. The backend performs the actual model discovery, scoring, artifact generation, and diagnosis aggregation.

## Pages

### Home

The Home page is the main workflow. It lets the user:

- upload CSV files
- upload image files
- preview uploaded images before submission
- review client-side validation warnings or errors
- confirm that uploaded images are intended MRI or brain-scan inputs
- run inference
- inspect results grouped into sections

Main files:

- [src/pages/HomePage.tsx](src/pages/HomePage.tsx)
- [src/components/UploadPanel.tsx](src/components/UploadPanel.tsx)

### History

The History page shows completed runs saved in browser storage on the current machine and in the current browser profile. It lets the user:

- review previous runs
- expand saved runs to re-open model results
- preview and download returned images again
- download a PDF report for a saved run
- delete one run or clear all saved history

Main files:

- [src/pages/HistoryPage.tsx](src/pages/HistoryPage.tsx)
- [src/components/HistoryRunCard.tsx](src/components/HistoryRunCard.tsx)

## End-To-End Workflow

The current implementation works like this:

1. The user selects any combination of CSV files and image files on the Home page.
2. The frontend validates image uploads in the browser with `validateUploadedImages()` from [src/utils/imageValidation.ts](src/utils/imageValidation.ts).
3. If images were selected, the user must explicitly confirm they are intended MRI or brain-scan inputs.
4. The frontend builds a `FormData` payload:
   - each CSV file is appended under the `csv` field
   - each image file is appended under the `img` field
   - `person_id` is appended only if the user provided one
5. The frontend sends that payload to `POST http://127.0.0.1:8000/infer/upload`.
6. The backend stages the request, discovers available models, runs the pipeline, generates artifacts, and returns a JSON response.
7. The frontend renders the response in separate UI sections:
   - diagnosis summary
   - combined model predictions
   - CSV test results
   - image test results
   - explanatory images
8. The full response, plus the original uploaded filenames and timestamp, is saved to browser history with `saveRunToHistory()` from [src/utils/historyStorage.ts](src/utils/historyStorage.ts).

## How Results Are Rendered

### Diagnosis Summary

[src/components/ResultsSummary.tsx](src/components/ResultsSummary.tsx) shows:

- resolved `person_id`
- top-level diagnosis yes or no label
- binary diagnosis value
- diagnosis source returned by the backend
- warning messages if the response looks suspicious

Suspicion warnings are built by `buildSuspiciousResultWarnings()` in [src/utils/imageValidation.ts](src/utils/imageValidation.ts). These warnings are UI guidance only; they do not change backend results.

### Combined Model Predictions

[src/components/ModelPredictions.tsx](src/components/ModelPredictions.tsx) renders the top-level `model_predictions` array. Before rendering, it combines duplicate model entries by:

- building a key from `model_slug`, `model_name`, and `model_type`
- removing `input_path`
- keeping the highest-confidence prediction for each key

This means the summary card is intentionally model-centric, not file-centric.

### CSV Test Results

[src/components/CsvModelTrace.tsx](src/components/CsvModelTrace.tsx) renders `csv_model_trace`, grouped by `input_csv`. Each entry shows:

- the CSV file or backend-served CSV URL
- all tabular-model predictions attached to that CSV
- predicted label and class
- true label when available
- confidence
- correctness when available
- derived Alzheimer's yes or no mapping when possible

### Image Test Results

[src/components/ImageModelTrace.tsx](src/components/ImageModelTrace.tsx) renders `image_model_trace`, grouped by `input_image`. Each entry shows:

- the uploaded image preview
- all image-model predictions attached to that image
- predicted label and class
- confidence
- derived Alzheimer's yes or no mapping when possible

Each image can also be opened in the shared modal defined in [src/components/ImageModal.tsx](src/components/ImageModal.tsx).

### Explanatory Images And Artifacts

[src/components/ExplanatoryImages.tsx](src/components/ExplanatoryImages.tsx) renders the backend `explanatory_images` object, which is a dynamic `Record<string, string>`.

The frontend currently has built-in labels and descriptions for these artifact keys:

- `bn_overlay_png`
- `bn_structure_png`
- `association_heatmap_png`
- `cvar_distribution_png`
- `cvar_by_model_png`

If the backend returns one of those keys, the UI shows a friendly title and explanation. If the backend returns a different artifact key, the frontend still renders it, but falls back to:

- the raw key as the title
- a generic description saying it was generated by the backend

Users can:

- preview each artifact in the modal
- download one artifact at a time
- download all artifact images sequentially

### Saved History

The History page stores and re-renders the entire response payload in `localStorage` under the key `alzheimers-inference-history`.

Each saved run contains:

- a generated local history `id`
- creation timestamp
- the entered `personIdInput`
- original CSV filenames
- original image filenames
- the full API response

Important caveat:

- history stores backend image URLs, not the image bytes themselves
- if the backend server is unavailable later, some saved image previews or downloads may fail even though the run metadata is still present

## API Contract

The frontend expects a response shaped like this:

```ts
type ApiResponse = {
  person_id: string;
  diagnosis: {
    alzheimers_yes_no: string | null;
    alzheimers_binary: number | null;
    source: string | null;
  };
  model_predictions: Array<{
    model_slug?: string;
    model_name?: string;
    model_type?: string;
    pred_label?: string | number | null;
    pred_class?: string | null;
    confidence?: number | null;
    alzheimers_yes_no?: string;
    input_path?: string;
  }>;
  csv_model_trace: Array<{
    input_csv: string;
    predictions: Array<{
      model_slug?: string;
      model_name?: string;
      pred_label?: string | number | null;
      pred_class?: string | null;
      true_label?: string | number | null;
      confidence?: number | null;
      correct?: string | number | boolean | null;
      alzheimers_yes_no?: string | null;
    }>;
  }>;
  image_model_trace: Array<{
    input_image: string;
    predictions: Array<{
      model_slug?: string;
      model_name?: string;
      pred_label?: string | number | null;
      pred_class?: string | null;
      confidence?: number | null;
      alzheimers_yes_no?: string | null;
    }>;
  }>;
  explanatory_images: Record<string, string>;
};
```

Frontend type definitions live in [src/types/api.ts](src/types/api.ts).

Relevant backend files:

- [../api/web_inference_api.py](../api/web_inference_api.py)
- [../pipeline/web_inference_orchestrator.py](../pipeline/web_inference_orchestrator.py)

## Backend Interaction Details

The frontend currently hardcodes the backend base URL in [src/pages/HomePage.tsx](src/pages/HomePage.tsx):

```ts
const API_BASE_URL = "http://127.0.0.1:8000";
```

The backend performs a few transformations that matter to the frontend:

- explanatory artifact paths are mapped to absolute API URLs
- image trace input paths are mapped to downloadable URLs when they came from uploaded request files
- CSV trace input paths are also mapped to downloadable URLs

That mapping is performed in [../api/web_inference_api.py](../api/web_inference_api.py), so the frontend can render and download backend-generated assets without understanding the server's filesystem layout.

## Project Structure

```text
Frontend/
  public/                    Static assets
  src/
    assets/                  Images used by the UI
    components/              Reusable result and layout components
    pages/                   Route-level screens
    tests/                   Unit and component tests
    types/                   Shared API and history types
    utils/                   Validation, storage, download, and export helpers
    App.tsx                  App routes and shell
    main.tsx                 React entry point
    index.css                Global Tailwind-driven styling
  package.json               Scripts and dependencies
  vite.config.ts             Vite configuration
```

Especially useful files:

- [src/App.tsx](src/App.tsx): route wiring for Home and History
- [src/pages/HomePage.tsx](src/pages/HomePage.tsx): upload, submit, render, and save flow
- [src/pages/HistoryPage.tsx](src/pages/HistoryPage.tsx): saved-run history workflow
- [src/components/ModelPredictions.tsx](src/components/ModelPredictions.tsx): combined model summary rendering
- [src/components/CsvModelTrace.tsx](src/components/CsvModelTrace.tsx): per-CSV trace rendering
- [src/components/ImageModelTrace.tsx](src/components/ImageModelTrace.tsx): per-image trace rendering
- [src/components/ExplanatoryImages.tsx](src/components/ExplanatoryImages.tsx): artifact gallery
- [src/utils/modelLabels.ts](src/utils/modelLabels.ts): model label and description mapping
- [src/utils/historyStorage.ts](src/utils/historyStorage.ts): browser persistence helpers
- [src/utils/pdfExports.ts](src/utils/pdfExports.ts): saved-run PDF export

## Running The Frontend

### Prerequisites

- Node.js
- npm
- the backend API running on `127.0.0.1:8000`

### Install

From the `Frontend` folder:

```powershell
npm install
```

### Start Development

```powershell
npm run dev
```

Vite typically serves the app at `http://localhost:5173`.

### Build

```powershell
npm run build
```

### Preview The Production Build

```powershell
npm run preview
```

### Lint

```powershell
npm run lint
```

### Test

```powershell
npm run test
```

Watch mode:

```powershell
npm run test:watch
```

## Running The Full Stack Locally

From the repository root, start the backend first:

```powershell
python -m api.web_inference_api --host 127.0.0.1 --port 8000 --python .\.venv\Scripts\python.exe
```

Then start the frontend in a second terminal:

```powershell
cd Frontend
npm run dev
```

Once both are running:

1. Open the frontend in the browser.
2. Upload at least one CSV file or image file.
3. Run inference.
4. Review diagnosis, traces, and explanatory images.
5. Open `/history` to review saved runs.

## How To Add More Prediction Models

Adding a model is mostly a backend task. The frontend is already designed to render dynamic model output, so in many cases only light UI cleanup is needed.

### 1. Add The Model Artifact To The Backend Model Directory

Model discovery is handled in `pipeline/web_inference_orchestrator.py` by `_discover_model_catalog()`.

The backend currently discovers:

- tabular models with `.pkl` or `.joblib`
- image models with `.pt` or `.pth`

It searches:

- files directly under the configured `models` directory
- files one directory level below `models`

The frontend never loads model files directly. It only consumes the backend response.

### 2. Understand How The Backend Creates Model Slugs

The slug is derived from the model filename by `_guess_slug_from_model_path()`.

Example:

```text
models/my_new_model_full.pkl
```

becomes a slug similar to:

```text
my_new_model
```

That slug is important because:

- it appears in `model_predictions`
- it is used for friendly frontend labels
- some backend diagnosis logic depends on specific slugs

### 3. Make Sure New Tabular Models Can Match Uploaded CSV Files

For tabular models, the backend tries to assign uploaded CSV files to discovered model slugs by comparing CSV columns against the model's expected feature columns.

That matching is driven by:

- `_load_tabular_expected_by_slug()`
- `_assign_csv_uploads_to_slugs()`

Best results happen when the saved model exposes `feature_names_in_` or equivalent feature metadata that the loader can inspect.

Important input rule:

- uploaded CSV files must contain exactly one row

If a CSV does not already contain a recognized ID column, the backend normalizes it and injects `PatientID`.

### 4. Understand Current Image Routing Behavior

For image models, the backend currently assigns every uploaded image to every discovered image-model slug through `_assign_image_uploads_to_slugs()`.

That means:

- the frontend will display image predictions for each returned image-model result
- there is no frontend-side image-to-model routing logic
- if you need selective routing, modality-specific routing, or per-model input filtering, that change belongs in the backend orchestrator

### 5. Make Sure The Backend Returns Prediction Rows

The frontend depends on the backend producing model inference rows that can be transformed into:

- `model_predictions`
- `csv_model_trace`
- `image_model_trace`

Those user-facing payloads are built by:

- `_build_user_model_predictions()`
- `_build_user_csv_model_trace()`
- `_build_user_image_model_trace()`

As long as your new model appears in the backend inference rows with the expected fields such as `model_slug`, `model_name`, `model_type`, `pred_label`, and `confidence`, the frontend will render it automatically.

### 6. If You Want The New Model To Affect The Final Diagnosis, Update Backend Aggregation

This is the most important caveat.

The top-level diagnosis in the current backend is not computed from every discovered model. It is derived in `_derive_alzheimers_inference()` and currently prioritizes:

- hardcoded tabular votes from `alzheimer_s_disease_dataset`
- hardcoded tabular votes from `alzheimers_prediction_dataset_global`
- Bayesian network fallback if tabular voting is unavailable

So adding a new model file alone will not make that model influence the summary diagnosis unless you update the backend aggregation rules.

### 7. Add Friendly Frontend Labels For Better UX

If the backend returns a new slug, the frontend still works without any code changes. However, it will fall back to a generic label.

To improve presentation, add a mapping in [src/utils/modelLabels.ts](src/utils/modelLabels.ts):

```ts
const MODEL_LABELS: Record<string, { label: string; description?: string }> = {
  my_new_model: {
    label: "My New Model",
    description: "Short explanation of what this model evaluates.",
  },
};
```

This improves both:

- top-level model prediction cards
- per-CSV and per-image trace cards

### 8. Update Artifact Descriptions If The Backend Adds New Image Outputs

If a new model or pipeline step produces additional artifact images, the frontend will still render them automatically if they arrive in `explanatory_images`.

To give them polished titles and explanations, extend the `imageDescriptions` map in [src/components/ExplanatoryImages.tsx](src/components/ExplanatoryImages.tsx).

### 9. Update Types If The Response Shape Changes

If the backend adds new fields or changes the response contract, update:

- [src/types/api.ts](src/types/api.ts)

Then update the affected components to render the new data.

## Reuse And Customization Notes

If someone wants to reuse this frontend in another project, these are the main adaptation points:

- move the hardcoded backend URL to `import.meta.env.VITE_API_BASE_URL`
- update `src/utils/modelLabels.ts` for the model catalog used by the new backend
- update `src/components/ExplanatoryImages.tsx` for any new artifact types
- update `src/types/api.ts` if the backend response contract differs
- add or change routes in [src/App.tsx](src/App.tsx) if the workflow needs more pages
- extend [src/utils/imageValidation.ts](src/utils/imageValidation.ts) if stricter upload rules are required

## Testing

Tests live under [src/tests/](src/tests/).

The project includes coverage for:

- app and route rendering
- upload workflow behavior
- history behavior
- image modal behavior
- model label helpers
- image validation
- download helpers
- PDF export helpers

If you change the response contract or add new sections, updating tests alongside the UI is recommended.

## Troubleshooting

### The frontend loads but inference requests fail

Check that the backend API is running on `http://127.0.0.1:8000`, because that value is currently hardcoded in `HomePage.tsx`.

### A new model appears with a generic name

Add a friendly label and description in `src/utils/modelLabels.ts`.

### A new model returns predictions but does not change the diagnosis summary

This is expected unless backend diagnosis aggregation is updated in `_derive_alzheimers_inference()`.

### Saved runs are present but some images no longer open

History stores URLs to backend-served files. If those request-scoped files are no longer available or the backend is offline, image preview and download can fail even though the run record still exists in `localStorage`.

## Summary

This frontend is reusable because it already renders dynamic model predictions, dynamic per-input traces, and dynamic explanatory artifacts from the backend response contract. In practice, reusing it for a similar inference system usually means:

1. keep the response shape compatible
2. adjust labels and artifact descriptions
3. update backend aggregation rules only if new models should change the top-level diagnosis
