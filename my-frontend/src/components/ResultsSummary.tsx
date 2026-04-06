import type { ApiResponse } from "../types/api";

type ResultsSummaryProps = {
  result: ApiResponse | null;
  loading: boolean;
  resultWarnings?: string[];
};

function ResultsSummary({
  result,
  loading,
  resultWarnings = [],
}: ResultsSummaryProps) {
  return (
    <div className="rounded-3xl bg-white p-6 shadow-sm ring-1 ring-slate-200">
      <div className="flex items-start justify-between gap-4">
        <div>
          <h2 className="text-xl font-semibold text-slate-900">Results</h2>
          <p className="mt-1 text-sm text-slate-600">
            Diagnosis summary and model output will appear here after a
            successful request.
          </p>
        </div>

        <div
          className={`rounded-full px-3 py-1 text-xs font-semibold ${
            loading
              ? "bg-amber-100 text-amber-700"
              : result
              ? "bg-emerald-100 text-emerald-700"
              : "bg-slate-100 text-slate-600"
          }`}
        >
          {loading ? "Processing" : result ? "Ready" : "Idle"}
        </div>
      </div>

      {!result && !loading && (
        <div className="mt-6 rounded-2xl border border-dashed border-slate-300 bg-slate-50 p-8 text-center">
          <p className="text-sm text-slate-600">
            No results yet. Upload files and run inference to see the
            diagnosis, model predictions, and explanatory images.
          </p>
        </div>
      )}

      {loading && (
        <div className="mt-6 rounded-2xl bg-slate-50 p-8">
          <div className="flex items-center gap-3">
            <div className="h-5 w-5 animate-spin rounded-full border-2 border-slate-300 border-t-slate-900" />
            <p className="text-sm font-medium text-slate-700">
              Running inference pipeline...
            </p>
          </div>
        </div>
      )}

      {result && (
        <>
          <div className="mt-6 grid gap-4 sm:grid-cols-2">
            <div className="rounded-2xl bg-slate-50 p-4 ring-1 ring-slate-200">
              <p className="text-xs font-semibold uppercase tracking-wide text-slate-500">
                Person ID
              </p>
              <p className="mt-2 text-lg font-semibold text-slate-900">
                {result.person_id}
              </p>
            </div>

            <div className="rounded-2xl bg-slate-50 p-4 ring-1 ring-slate-200">
              <p className="text-xs font-semibold uppercase tracking-wide text-slate-500">
                Diagnosis
              </p>
              <p className="mt-2 text-lg font-semibold text-slate-900">
                {result.diagnosis.alzheimers_yes_no ?? "Unavailable"}
              </p>
            </div>

            <div className="rounded-2xl bg-slate-50 p-4 ring-1 ring-slate-200">
              <p className="text-xs font-semibold uppercase tracking-wide text-slate-500">
                Binary
              </p>
              <p className="mt-2 text-lg font-semibold text-slate-900">
                {result.diagnosis.alzheimers_binary ?? "Unavailable"}
              </p>
            </div>

            <div className="rounded-2xl bg-slate-50 p-4 ring-1 ring-slate-200">
              <p className="text-xs font-semibold uppercase tracking-wide text-slate-500">
                Source
              </p>
              <p className="mt-2 break-words text-sm font-medium text-slate-900">
                {result.diagnosis.source ?? "Unavailable"}
              </p>
            </div>
          </div>

          {resultWarnings.length > 0 && (
            <div className="mt-6 rounded-2xl border border-amber-200 bg-amber-50 px-4 py-4">
              <p className="text-sm font-semibold text-amber-700">
                Please review your inputs
              </p>
              <ul className="mt-2 list-disc space-y-1 pl-5 text-sm text-amber-700">
                {resultWarnings.map((warning, index) => (
                  <li key={`result-warning-${index}`}>{warning}</li>
                ))}
              </ul>
            </div>
          )}
        </>
      )}
    </div>
  );
}

export default ResultsSummary;