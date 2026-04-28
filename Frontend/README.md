# Frontend Web Application

This folder contains the React frontend for the Alzheimer's inference web application. It provides a browser-based interface for uploading CSV and image inputs, running inference through the backend API, reviewing model-level predictions, viewing generated explanatory images, and browsing previously saved runs.

The app is built with React, TypeScript, Vite, Tailwind CSS, and React Router.

## What The Frontend Does

The frontend is responsible for:

- collecting one or more CSV files and/or brain scan image files from the user
- optionally accepting a `person_id`
- validating image uploads before submission
- sending a multipart request to the backend at `POST /infer/upload`
- rendering the returned diagnosis, model predictions, and explanatory images
- rendering CSV-specific test results for each uploaded CSV
- rendering image-specific test results for each uploaded image
- letting users preview and download explanatory images
- saving completed runs to browser local storage for later review on the History page

At a high level, the flow is:

1. The user uploads CSVs and/or images on the Home page.
2. The frontend validates inputs and posts them to the backend.
3. The backend returns a JSON payload with diagnosis, model outputs, per-CSV and per-image test traces, and artifact image URLs.
4. The frontend renders those results and stores the run locally in the browser.

## Tech Stack

- React 19
- TypeScript
- Vite
- Tailwind CSS
- React Router
- Vitest + Testing Library
- jsPDF for export helpers

## Application Pages

### Home Page

The Home page is the main inference workflow. It includes:

- upload inputs panel for CSV and image files
- optional `person_id` input
- client-side image validation and confirmation checkbox
- results summary card
- model predictions card
- CSV test results card
- image test results card
- explanatory images card with preview and download actions

Main file:

- [src/pages/HomePage.tsx](src/pages/HomePage.tsx)

### History Page

The History page shows runs saved in browser local storage. This is local to the current browser and machine; it is not persisted by the backend.

Users can:

- review past runs
- re-open image previews
- export or download from saved results
- delete individual runs
- clear the full local history

Main file:

- [src/pages/HistoryPage.tsx](src/pages/HistoryPage.tsx)

## Important Files And Folders

```text
Frontend/
  public/                    Static assets
  src/
    components/              Reusable UI pieces
    pages/                   Route-level pages
    tests/                   Unit and component tests
    types/                   Shared TypeScript types for API/history data
    utils/                   Helpers for history, exports, validation, labels
    App.tsx                  App shell and routes
    main.tsx                 React entry point
  package.json               Scripts and dependencies
  vite.config.ts             Vite configuration
```

Some especially useful files:

- [src/App.tsx](src/App.tsx): app routes and page shell
- [src/components/UploadPanel.tsx](src/components/UploadPanel.tsx): upload form UI
- [src/components/ModelPredictions.tsx](src/components/ModelPredictions.tsx): renders per-model prediction cards
- [src/components/ExplanatoryImages.tsx](src/components/ExplanatoryImages.tsx): explanatory image gallery and downloads
- [src/types/api.ts](src/types/api.ts): expected backend response shape
- [src/utils/modelLabels.ts](src/utils/modelLabels.ts): friendly labels and descriptions for known model slugs
- [src/utils/historyStorage.ts](src/utils/historyStorage.ts): local storage persistence

## Backend Contract

The frontend currently posts to a backend running at:

```ts
http://127.0.0.1:8000
```

That base URL is currently hardcoded in:

- [src/pages/HomePage.tsx](src/pages/HomePage.tsx)

The request is sent to:

```text
POST /infer/upload
```

The frontend expects a response shaped like:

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

Relevant backend files in the repo:

- [../api/web_inference_api.py](../api/web_inference_api.py)
- [../pipeline/web_inference_orchestrator.py](../pipeline/web_inference_orchestrator.py)

## How To Run The Frontend

### Prerequisites

- Node.js installed
- npm installed
- the backend API running locally on `127.0.0.1:8000`

### Install Dependencies

From the `Frontend` folder:

```powershell
npm install
```

### Start The Development Server

```powershell
npm run dev
```

Vite will start a local dev server, typically at:

```text
http://localhost:5173
```

### Build For Production

```powershell
npm run build
```

### Preview A Production Build

```powershell
npm run preview
```

### Run Linting

```powershell
npm run lint
```

### Run Tests

```powershell
npm run test
```

Watch mode:

```powershell
npm run test:watch
```

## How To Run The Full App Locally

From the repository root, start the backend first. The current root README shows the backend command:

```powershell
python -m api.web_inference_api --host 127.0.0.1 --port 8000 --python .\.venv\Scripts\python.exe
```

Then in a second terminal:

```powershell
cd Frontend
npm run dev
```

Once both services are running:

1. Open the frontend in your browser.
2. Upload at least one CSV or image file.
3. Submit the form.
4. Review the diagnosis, model outputs, and explanatory images.
5. Visit `/history` to review runs saved in local storage.

## Current Frontend Features

- Upload CSV and image files in one request
- Optional person ID field
- Client-side image validation and warning/error display
- Image preview modal
- Download one explanatory image or all explanatory images
- Render friendly names for known backend models
- Save completed runs in local browser history
- View and manage saved history

## Known Model Labels In The UI

The frontend maps certain backend model slugs to user-friendly labels and descriptions in [src/utils/modelLabels.ts](src/utils/modelLabels.ts).

Current known mappings include:

- `alzheimer_mri_4_classes_dataset`
- `alzheimer_s_disease_dataset`
- `alzheimer_s_disease_multiclass_images_dataset`
- `alzheimers_prediction_dataset_global`

If a new model slug is returned by the backend and is not listed there yet, the frontend will still render it, but it will fall back to a generic label based on the model name or slug.

## How To Add More Models

There are two parts to adding a new model:

1. make the backend discover and return the new model
2. optionally improve how the frontend presents that model

### Backend: Add The Model Artifact

The backend discovers model files automatically from the configured `models` directory. In the current code, these file types are recognized:

- tabular models: `.pkl`, `.joblib`
- image models: `.pt`, `.pth`

Discovery logic lives in:

- [../pipeline/web_inference_orchestrator.py](../pipeline/web_inference_orchestrator.py)
- [../pipeline/make_person_csv.py](../pipeline/make_person_csv.py)

The slug used by the frontend and backend is inferred from the model filename. For example, a model file named:

```text
my_new_model.pkl
```

will produce a slug similar to:

```text
my_new_model
```

### Backend: Make Sure Inputs Can Be Assigned Correctly

For a new tabular model:

- the backend tries to match uploaded CSVs to the model by comparing CSV columns against the model's expected feature columns
- if the model artifact exposes feature names, the orchestrator can usually assign CSV uploads automatically

For a new image model:

- the backend assigns uploaded images across discovered image model slugs
- image assignment is currently positional across available image models

If your new model needs special routing or custom matching rules, you will likely need to update the backend orchestration logic.

### Backend: Make Sure The API Returns It

The frontend does not need custom code to render an extra returned prediction as long as the backend includes it in `model_predictions`.

That payload is built in:

- [../pipeline/web_inference_orchestrator.py](../pipeline/web_inference_orchestrator.py)

The frontend will display any returned model prediction card using the `model_slug`, `model_name`, `model_type`, `pred_label`, and `confidence` fields.

### Important Diagnosis Caveat

Adding a model to the backend does not automatically make it part of the top-level diagnosis shown in the summary.

Right now, the final diagnosis logic in the backend is derived from a specific set of tabular model slugs, with Bayesian-network fallback logic. That behavior is implemented in `pipeline/web_inference_orchestrator.py` inside the diagnosis aggregation code.

So if you want a new model to influence the final diagnosis, you may need to update backend aggregation logic in addition to adding the model file itself.

### Frontend: Add A Friendly Label And Description

If you want the new model to display with a polished title and short explanation in the UI, update:

- [src/utils/modelLabels.ts](src/utils/modelLabels.ts)

Add a new entry to `MODEL_LABELS`, for example:

```ts
const MODEL_LABELS: Record<string, { label: string; description?: string }> = {
  my_new_model: {
    label: "My New Model",
    description: "Short explanation of what this model evaluates.",
  },
};
```

Once that is added, the new model will show a better display label in the `ModelPredictions` component.

### Frontend: Update Types If The API Shape Changes

If the backend starts returning new fields on each prediction or changes the overall response shape, update:

- [src/types/api.ts](src/types/api.ts)

Then update any affected rendering logic in the relevant components.

## Extending The Frontend

Some common extension points:

### Add A New Result Section

If the backend returns more result data, you can:

1. extend `ApiResponse` in `src/types/api.ts`
2. pass the new data through `HomePage.tsx`
3. render it in a new component under `src/components/`

### Change The Backend URL

Right now the backend URL is hardcoded in `HomePage.tsx`. If you deploy the frontend separately from the backend, a good next improvement would be moving this to a Vite environment variable such as `import.meta.env.VITE_API_BASE_URL`.

### Add More Routes

Routes are defined in:

- [src/App.tsx](src/App.tsx)

To add a page:

1. create a component in `src/pages/`
2. add a `<Route />` in `App.tsx`
3. update the navbar if navigation should expose it

### Add More Validation

Upload validation is handled in:

- [src/utils/imageValidation.ts](src/utils/imageValidation.ts)

If you want stricter client-side checks, this is the right place to extend.

## Testing Notes

The project includes tests for:

- page rendering
- upload and results UI behavior
- history behavior
- image modal behavior
- utility helpers

Tests live under:

- [src/tests/](src/tests/)

If you add new UI behavior or change the API shape, updating or extending tests alongside the change is a good idea.

## Troubleshooting

### The frontend loads but requests fail

Check that the backend API is running on `http://127.0.0.1:8000`. The frontend currently expects that exact address.

### A new backend model appears with an ugly or generic name

Add a friendly mapping in `src/utils/modelLabels.ts`.

### A new backend model does not affect the diagnosis summary

That is expected unless the backend diagnosis aggregation logic is updated to include it.

### History is missing after refresh or on another machine

History is stored in browser local storage, not in the backend database or server filesystem.

## Summary

This frontend is a thin but feature-rich client for the inference backend. Most backend model additions do not require major frontend changes because the UI already renders dynamic `model_predictions`. In practice, the most common frontend follow-up when adding a model is simply:

1. ensure the backend returns the model in `model_predictions`
2. add a friendly entry in `src/utils/modelLabels.ts`
3. update types or UI only if the response contract changes
