import SectionToggleButton from "./SectionToggleButton";
import type { CsvModelTraceItem } from "../types/api";
import { getModelPresentation } from "../utils/modelLabels";

type CsvModelTraceProps = {
  traces: CsvModelTraceItem[];
  showCsvTraceSection: boolean;
  onToggleSection: () => void;
};

function formatConfidence(value: number | null | undefined): string {
  return typeof value === "number" ? value.toFixed(4) : "Unavailable";
}

function formatCorrect(value: string | number | boolean | null | undefined): string {
  if (typeof value === "boolean") {
    return value ? "Yes" : "No";
  }
  if (value === 1 || value === "1") {
    return "Yes";
  }
  if (value === 0 || value === "0") {
    return "No";
  }
  return value == null ? "Unavailable" : String(value);
}

function getInputCsvLabel(url: string, index: number): string {
  const trimmed = url.trim();
  if (!trimmed) {
    return `Uploaded CSV ${index + 1}`;
  }

  const lastSlash = Math.max(trimmed.lastIndexOf("/"), trimmed.lastIndexOf("\\"));
  const rawLabel = lastSlash >= 0 ? trimmed.slice(lastSlash + 1) : trimmed;

  try {
    return decodeURIComponent(rawLabel) || `Uploaded CSV ${index + 1}`;
  } catch {
    return rawLabel || `Uploaded CSV ${index + 1}`;
  }
}

function CsvModelTrace({
  traces,
  showCsvTraceSection,
  onToggleSection,
}: CsvModelTraceProps) {
  return (
    <div className="rounded-3xl bg-white p-6 shadow-sm ring-1 ring-slate-200">
      <div className="flex items-start justify-between gap-4">
        <div>
          <h3 className="text-lg font-semibold text-slate-900">
            CSV Test Results
          </h3>
          <p className="mt-1 text-sm text-slate-600">
            Review what each uploaded CSV produced across the tabular models.
          </p>
        </div>

        <SectionToggleButton
          isOpen={showCsvTraceSection}
          onClick={onToggleSection}
        />
      </div>

      {showCsvTraceSection &&
        (traces.length === 0 ? (
          <div className="mt-6 rounded-2xl bg-slate-50 p-6 text-sm text-slate-600">
            No CSV-specific test results returned.
          </div>
        ) : (
          <div className="mt-6 max-h-[40rem] space-y-6 overflow-y-auto pr-2">
            {traces.map((trace, index) => {
              const csvLabel = getInputCsvLabel(trace.input_csv, index);

              return (
                <div
                  key={`${trace.input_csv}-${index}`}
                  className="rounded-2xl border border-slate-200 bg-slate-50 p-4"
                >
                  <div className="mb-4 flex flex-col gap-3 sm:flex-row sm:items-start sm:justify-between">
                    <div>
                      <h4 className="text-base font-semibold text-slate-900">
                        {csvLabel}
                      </h4>
                      <p className="mt-1 break-all text-xs text-slate-500">
                        {trace.input_csv}
                      </p>
                    </div>

                    <div className="flex flex-wrap items-center gap-2">
                      <span className="rounded-full bg-slate-900 px-3 py-1 text-xs font-medium text-white">
                        {trace.predictions.length} result
                        {trace.predictions.length === 1 ? "" : "s"}
                      </span>
                      <a
                        href={trace.input_csv}
                        target="_blank"
                        rel="noreferrer"
                        className="rounded-xl border border-slate-300 bg-white px-3 py-2 text-xs font-semibold text-slate-700 transition hover:bg-slate-100"
                      >
                        Open CSV
                      </a>
                    </div>
                  </div>

                  {trace.predictions.length === 0 ? (
                    <div className="rounded-2xl bg-white p-4 text-sm text-slate-600 ring-1 ring-slate-200">
                      No tabular-model predictions were attached to this CSV.
                    </div>
                  ) : (
                    <div className="space-y-3">
                      {trace.predictions.map((prediction, predictionIndex) => {
                        const presentation = getModelPresentation(
                          prediction.model_slug,
                          prediction.model_name
                        );

                        return (
                          <div
                            key={`${prediction.model_slug ?? "csv-model"}-${predictionIndex}`}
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
                                tabular
                              </span>
                            </div>

                            <div className="mt-4 grid gap-3 sm:grid-cols-3 xl:grid-cols-6">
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
                                  True Label
                                </p>
                                <p className="mt-2 text-sm font-medium text-slate-900">
                                  {String(prediction.true_label ?? "Unavailable")}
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
                                  Correct
                                </p>
                                <p className="mt-2 text-sm font-medium text-slate-900">
                                  {formatCorrect(prediction.correct)}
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
                      })}
                    </div>
                  )}
                </div>
              );
            })}
          </div>
        ))}
    </div>
  );
}

export default CsvModelTrace;
