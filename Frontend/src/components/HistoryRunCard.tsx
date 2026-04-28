import { useState } from "react";
import type { SelectedImage } from "../types/api";
import type { RunHistoryItem } from "../types/history";
import { downloadAllImages, downloadImage } from "../utils/imageDownloads";
import { downloadRunAsPdf } from "../utils/pdfExports";
import ModelPredictions from "./ModelPredictions";
import CsvModelTrace from "./CsvModelTrace";
import ImageModelTrace from "./ImageModelTrace";
import ExplanatoryImages from "./ExplanatoryImages";

type HistoryRunCardProps = {
  item: RunHistoryItem;
  onDelete: (id: string) => void;
  onPreviewImage: (image: SelectedImage) => void;
  onError: (message: string) => void;
};

function HistoryRunCard({
  item,
  onDelete,
  onPreviewImage,
  onError,
}: HistoryRunCardProps) {
  const [expanded, setExpanded] = useState(false);
  const [showPredictionsSection, setShowPredictionsSection] = useState(true);
  const [showCsvTraceSection, setShowCsvTraceSection] = useState(true);
  const [showImageTraceSection, setShowImageTraceSection] = useState(true);
  const [showImagesSection, setShowImagesSection] = useState(true);
  const [exportingPdf, setExportingPdf] = useState(false);

  const formattedDate = new Date(item.createdAt).toLocaleString();

  const handlePdfDownload = async () => {
    try {
      setExportingPdf(true);
      await downloadRunAsPdf(item);
    } catch (err) {
      const message =
        err instanceof Error ? err.message : "Failed to generate PDF report.";
      onError(message);
    } finally {
      setExportingPdf(false);
    }
  };

  return (
    <div className="rounded-3xl bg-white p-6 shadow-sm ring-1 ring-slate-200">
      <div className="flex flex-col gap-4 lg:flex-row lg:items-start lg:justify-between">
        <div className="space-y-3">
          <div>
            <h2 className="text-lg font-semibold text-slate-900">
              Run from {formattedDate}
            </h2>
            <p className="mt-1 text-sm text-slate-600">
              Stored locally in this browser.
            </p>
          </div>

          <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-4">
            <div className="rounded-2xl bg-slate-50 p-3 ring-1 ring-slate-200">
              <p className="text-xs font-semibold uppercase tracking-wide text-slate-500">
                Person ID
              </p>
              <p className="mt-2 text-sm font-semibold text-slate-900">
                {item.result.person_id}
              </p>
            </div>

            <div className="rounded-2xl bg-slate-50 p-3 ring-1 ring-slate-200">
              <p className="text-xs font-semibold uppercase tracking-wide text-slate-500">
                Diagnosis
              </p>
              <p className="mt-2 text-sm font-semibold text-slate-900">
                {item.result.diagnosis.alzheimers_yes_no ?? "Unavailable"}
              </p>
            </div>

            <div className="rounded-2xl bg-slate-50 p-3 ring-1 ring-slate-200">
              <p className="text-xs font-semibold uppercase tracking-wide text-slate-500">
                Source
              </p>
              <p className="mt-2 break-words text-sm font-semibold text-slate-900">
                {item.result.diagnosis.source ?? "Unavailable"}
              </p>
            </div>

            <div className="rounded-2xl bg-slate-50 p-3 ring-1 ring-slate-200">
              <p className="text-xs font-semibold uppercase tracking-wide text-slate-500">
                Files
              </p>
              <p className="mt-2 text-sm font-semibold text-slate-900">
                {item.csvFileNames.length} CSV / {item.imageFileNames.length} image
              </p>
            </div>
          </div>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <button
            type="button"
            onClick={handlePdfDownload}
            disabled={exportingPdf}
            className="rounded-2xl border border-slate-300 px-4 py-2 text-sm font-semibold text-slate-700 hover:bg-slate-100 disabled:cursor-not-allowed disabled:opacity-60"
          >
            {exportingPdf ? "Generating PDF..." : "Download PDF"}
          </button>

          <button
            type="button"
            onClick={() => setExpanded((prev) => !prev)}
            className="rounded-2xl bg-slate-900 px-4 py-2 text-sm font-semibold text-white hover:bg-slate-800"
          >
            {expanded ? "Hide Details" : "View Details"}
          </button>

          <button
            type="button"
            onClick={() => onDelete(item.id)}
            className="rounded-2xl border border-red-300 px-4 py-2 text-sm font-semibold text-red-700 hover:bg-red-50"
          >
            Delete
          </button>
        </div>
      </div>

      {expanded && (
        <div className="mt-6 space-y-6">
          <div className="grid gap-6 md:grid-cols-2">
            <div className="rounded-2xl bg-slate-50 p-4 ring-1 ring-slate-200">
              <h3 className="text-sm font-semibold text-slate-900">
                Uploaded CSV Files
              </h3>
              {item.csvFileNames.length === 0 ? (
                <p className="mt-3 text-sm text-slate-600">None recorded.</p>
              ) : (
                <ul className="mt-3 space-y-2">
                  {item.csvFileNames.map((name) => (
                    <li
                      key={name}
                      className="rounded-xl bg-white px-3 py-2 text-sm text-slate-700 ring-1 ring-slate-200"
                    >
                      {name}
                    </li>
                  ))}
                </ul>
              )}
            </div>

            <div className="rounded-2xl bg-slate-50 p-4 ring-1 ring-slate-200">
              <h3 className="text-sm font-semibold text-slate-900">
                Uploaded Image Files
              </h3>
              {item.imageFileNames.length === 0 ? (
                <p className="mt-3 text-sm text-slate-600">None recorded.</p>
              ) : (
                <ul className="mt-3 space-y-2">
                  {item.imageFileNames.map((name) => (
                    <li
                      key={name}
                      className="rounded-xl bg-white px-3 py-2 text-sm text-slate-700 ring-1 ring-slate-200"
                    >
                      {name}
                    </li>
                  ))}
                </ul>
              )}
            </div>
          </div>

          <ModelPredictions
            predictions={item.result.model_predictions}
            showPredictionsSection={showPredictionsSection}
            onToggleSection={() => setShowPredictionsSection((prev) => !prev)}
          />

          <CsvModelTrace
            traces={item.result.csv_model_trace ?? []}
            showCsvTraceSection={showCsvTraceSection}
            onToggleSection={() => setShowCsvTraceSection((prev) => !prev)}
          />

          <ImageModelTrace
            traces={item.result.image_model_trace ?? []}
            showImageTraceSection={showImageTraceSection}
            onToggleSection={() => setShowImageTraceSection((prev) => !prev)}
            onPreviewImage={(key, url) => onPreviewImage({ key, url })}
          />

          <ExplanatoryImages
            images={item.result.explanatory_images}
            showImagesSection={showImagesSection}
            onToggleSection={() => setShowImagesSection((prev) => !prev)}
            onDownloadAll={() =>
              downloadAllImages(item.result.explanatory_images, onError)
            }
            onDownloadSingle={(url, filename) =>
              downloadImage(url, filename, onError)
            }
            onPreviewImage={(key, url) => onPreviewImage({ key, url })}
          />
        </div>
      )}
    </div>
  );
}

export default HistoryRunCard;
