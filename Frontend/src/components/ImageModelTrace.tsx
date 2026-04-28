import SectionToggleButton from "./SectionToggleButton";
import type { ImageModelTraceItem } from "../types/api";
import { getModelPresentation } from "../utils/modelLabels";

type ImageModelTraceProps = {
  traces: ImageModelTraceItem[];
  showImageTraceSection: boolean;
  onToggleSection: () => void;
  onPreviewImage: (key: string, url: string) => void;
};

function formatConfidence(value: number | null | undefined): string {
  return typeof value === "number" ? value.toFixed(4) : "Unavailable";
}

function getInputImageLabel(url: string, index: number): string {
  const trimmed = url.trim();
  if (!trimmed) {
    return `Uploaded image ${index + 1}`;
  }

  const lastSlash = Math.max(trimmed.lastIndexOf("/"), trimmed.lastIndexOf("\\"));
  const rawLabel = lastSlash >= 0 ? trimmed.slice(lastSlash + 1) : trimmed;

  try {
    return decodeURIComponent(rawLabel) || `Uploaded image ${index + 1}`;
  } catch {
    return rawLabel || `Uploaded image ${index + 1}`;
  }
}

function ImageModelTrace({
  traces,
  showImageTraceSection,
  onToggleSection,
  onPreviewImage,
}: ImageModelTraceProps) {
  return (
    <div className="rounded-3xl bg-white p-6 shadow-sm ring-1 ring-slate-200">
      <div className="flex items-start justify-between gap-4">
        <div>
          <h3 className="text-lg font-semibold text-slate-900">
            Image Test Results
          </h3>
          <p className="mt-1 text-sm text-slate-600">
            Review what each uploaded image produced across the image models.
          </p>
        </div>

        <SectionToggleButton
          isOpen={showImageTraceSection}
          onClick={onToggleSection}
        />
      </div>

      {showImageTraceSection &&
        (traces.length === 0 ? (
          <div className="mt-6 rounded-2xl bg-slate-50 p-6 text-sm text-slate-600">
            No image-specific test results returned.
          </div>
        ) : (
          <div className="mt-6 max-h-[40rem] space-y-6 overflow-y-auto pr-2">
            {traces.map((trace, index) => {
              const imageLabel = getInputImageLabel(trace.input_image, index);

              return (
                <div
                  key={`${trace.input_image}-${index}`}
                  className="rounded-2xl border border-slate-200 bg-slate-50 p-4"
                >
                  <div className="grid gap-5 lg:grid-cols-[minmax(0,17rem),1fr]">
                    <div className="space-y-3">
                      <div className="flex items-start justify-between gap-3">
                        <div>
                          <h4 className="text-base font-semibold text-slate-900">
                            {imageLabel}
                          </h4>
                          <p className="mt-1 break-all text-xs text-slate-500">
                            {trace.input_image}
                          </p>
                        </div>

                        <span className="rounded-full bg-slate-900 px-3 py-1 text-xs font-medium text-white">
                          {trace.predictions.length} result
                          {trace.predictions.length === 1 ? "" : "s"}
                        </span>
                      </div>

                      <button
                        type="button"
                        onClick={() => onPreviewImage(imageLabel, trace.input_image)}
                        className="block w-full overflow-hidden rounded-2xl border border-slate-200 bg-white"
                      >
                        <img
                          src={trace.input_image}
                          alt={imageLabel}
                          className="h-60 w-full object-cover transition hover:scale-[1.01]"
                        />
                      </button>
                    </div>

                    <div className="space-y-3">
                      {trace.predictions.length === 0 ? (
                        <div className="rounded-2xl bg-white p-4 text-sm text-slate-600 ring-1 ring-slate-200">
                          No image-model predictions were attached to this image.
                        </div>
                      ) : (
                        trace.predictions.map((prediction, predictionIndex) => {
                          const presentation = getModelPresentation(
                            prediction.model_slug,
                            prediction.model_name
                          );

                          return (
                            <div
                              key={`${prediction.model_slug ?? "image-model"}-${predictionIndex}`}
                              className="rounded-2xl bg-white p-4 ring-1 ring-slate-200"
                            >
                              <div className="flex flex-col gap-3 sm:flex-row sm:items-start sm:justify-between">
                                <div>
                                  <h5 className="text-sm font-semibold text-slate-900">
                                    {presentation.label}
                                  </h5>
                                  <p className="mt-1 text-sm text-slate-600">
                                    {presentation.description}
                                  </p>
                                  <p className="mt-2 text-xs text-slate-500">
                                    {prediction.model_name ??
                                      prediction.model_slug ??
                                      "Unknown model"}
                                  </p>
                                </div>

                                <span className="w-fit rounded-full bg-slate-100 px-3 py-1 text-xs font-semibold text-slate-700 ring-1 ring-slate-200">
                                  image
                                </span>
                              </div>

                              <div className="mt-4 grid gap-3 sm:grid-cols-4">
                                <div className="rounded-xl bg-slate-50 p-3 ring-1 ring-slate-200">
                                  <p className="text-xs font-semibold uppercase tracking-wide text-slate-500">
                                    Pred Label
                                  </p>
                                  <p className="mt-2 text-sm font-medium text-slate-900">
                                    {String(prediction.pred_label ?? "Unavailable")}
                                  </p>
                                </div>

                                <div className="rounded-xl bg-slate-50 p-3 ring-1 ring-slate-200">
                                  <p className="text-xs font-semibold uppercase tracking-wide text-slate-500">
                                    Pred Class
                                  </p>
                                  <p className="mt-2 text-sm font-medium text-slate-900">
                                    {prediction.pred_class ?? "Unavailable"}
                                  </p>
                                </div>

                                <div className="rounded-xl bg-slate-50 p-3 ring-1 ring-slate-200">
                                  <p className="text-xs font-semibold uppercase tracking-wide text-slate-500">
                                    Confidence
                                  </p>
                                  <p className="mt-2 text-sm font-medium text-slate-900">
                                    {formatConfidence(prediction.confidence)}
                                  </p>
                                </div>

                                <div className="rounded-xl bg-slate-50 p-3 ring-1 ring-slate-200">
                                  <p className="text-xs font-semibold uppercase tracking-wide text-slate-500">
                                    Alzheimer&apos;s Yes/No
                                  </p>
                                  <p className="mt-2 text-sm font-medium text-slate-900">
                                    {prediction.alzheimers_yes_no ?? "Unavailable"}
                                  </p>
                                </div>
                              </div>
                            </div>
                          );
                        })
                      )}
                    </div>
                  </div>
                </div>
              );
            })}
          </div>
        ))}
    </div>
  );
}

export default ImageModelTrace;
