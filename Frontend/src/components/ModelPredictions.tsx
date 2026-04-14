import SectionToggleButton from "./SectionToggleButton";
import type { ModelPrediction } from "../types/api";
import { getModelPresentation } from "../utils/modelLabels";

type ModelPredictionsProps = {
  predictions: ModelPrediction[];
  showPredictionsSection: boolean;
  onToggleSection: () => void;
};

function ModelPredictions({
  predictions,
  showPredictionsSection,
  onToggleSection,
}: ModelPredictionsProps) {
  return (
    <div className="rounded-3xl bg-white p-6 shadow-sm ring-1 ring-slate-200">
      <div className="flex items-start justify-between gap-4">
        <div>
          <h3 className="text-lg font-semibold text-slate-900">
            Model Predictions
          </h3>
          <p className="mt-1 text-sm text-slate-600">
            Individual model outputs returned by the backend.
          </p>
        </div>

        <SectionToggleButton
          isOpen={showPredictionsSection}
          onClick={onToggleSection}
        />
      </div>

      {showPredictionsSection &&
        (predictions.length === 0 ? (
          <div className="mt-6 rounded-2xl bg-slate-50 p-6 text-sm text-slate-600">
            No model predictions returned.
          </div>
        ) : (
          <div className="mt-6 max-h-[32rem] overflow-y-auto pr-2">
            <div className="space-y-4">
              {predictions.map((pred, index) => {
                const presentation = getModelPresentation(
                  pred.model_slug,
                  pred.model_name
                );

                return (
                  <div
                    key={`${pred.model_slug ?? "model"}-${index}`}
                    className="rounded-2xl border border-slate-200 bg-slate-50 p-4"
                  >
                    <div className="flex flex-col gap-3 sm:flex-row sm:items-start sm:justify-between">
                      <div>
                        <h4 className="text-base font-semibold text-slate-900">
                          {presentation.label}
                        </h4>

                        <p className="mt-1 text-sm text-slate-600">
                          {presentation.description}
                        </p>

                        <p className="mt-2 text-xs text-slate-500">
                          {pred.model_name ?? pred.model_slug ?? "Unknown model"}
                        </p>
                      </div>

                      <span className="w-fit rounded-full bg-slate-900 px-3 py-1 text-xs font-medium text-white">
                        {pred.model_type ?? "Unknown"}
                      </span>
                    </div>

                    <div className="mt-4 grid gap-3 sm:grid-cols-3">
                      <div className="rounded-xl bg-white p-3 ring-1 ring-slate-200">
                        <p className="text-xs font-semibold uppercase tracking-wide text-slate-500">
                          Pred Label
                        </p>
                        <p className="mt-2 text-sm font-medium text-slate-900">
                          {String(pred.pred_label ?? "Unavailable")}
                        </p>
                      </div>

                      <div className="rounded-xl bg-white p-3 ring-1 ring-slate-200">
                        <p className="text-xs font-semibold uppercase tracking-wide text-slate-500">
                          Confidence
                        </p>
                        <p className="mt-2 text-sm font-medium text-slate-900">
                          {typeof pred.confidence === "number"
                            ? pred.confidence.toFixed(4)
                            : "Unavailable"}
                        </p>
                      </div>

                      <div className="rounded-xl bg-white p-3 ring-1 ring-slate-200">
                        <p className="text-xs font-semibold uppercase tracking-wide text-slate-500">
                          Alzheimer&apos;s Yes/No
                        </p>
                        <p className="mt-2 text-sm font-medium text-slate-900">
                          {pred.alzheimers_yes_no ?? "Unavailable"}
                        </p>
                      </div>
                    </div>
                  </div>
                );
              })}
            </div>
          </div>
        ))}
    </div>
  );
}

export default ModelPredictions;