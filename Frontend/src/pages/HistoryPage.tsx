import { useEffect, useState } from "react";
import ImageModal from "../components/ImageModal";
import HistoryRunCard from "../components/HistoryRunCard";
import type { SelectedImage } from "../types/api";
import type { RunHistoryItem } from "../types/history";
import {
  clearRunHistory,
  deleteRunFromHistory,
  getRunHistory,
} from "../utils/historyStorage";
import { downloadImage } from "../utils/imageDownloads";

function HistoryPage() {
  const [historyItems, setHistoryItems] = useState<RunHistoryItem[]>([]);
  const [selectedImage, setSelectedImage] = useState<SelectedImage | null>(null);
  const [error, setError] = useState("");

  useEffect(() => {
    setHistoryItems(getRunHistory());
  }, []);

  const handleDelete = (id: string) => {
    deleteRunFromHistory(id);
    setHistoryItems(getRunHistory());
  };

  const handleClearAll = () => {
    clearRunHistory();
    setHistoryItems([]);
  };

  return (
    <>
      <header className="mb-8">
        <div className="rounded-3xl bg-gradient-to-r from-slate-900 to-slate-700 px-6 py-8 text-white shadow-lg">
          <p className="text-sm font-medium uppercase tracking-[0.2em] text-slate-300">
            Stored Run History
          </p>
          <h1 className="mt-2 text-3xl font-bold tracking-tight sm:text-4xl">
            Inference Log
          </h1>
          <p className="mt-3 max-w-3xl text-sm text-slate-200 sm:text-base">
            Review previously completed runs saved in this browser.
          </p>
        </div>
      </header>

      <div className="space-y-6">
        <div className="rounded-3xl bg-white p-6 shadow-sm ring-1 ring-slate-200">
          <div className="flex flex-col gap-4 sm:flex-row sm:items-center sm:justify-between">
            <div>
              <h2 className="text-xl font-semibold text-slate-900">
                Saved Runs
              </h2>
              <p className="mt-1 text-sm text-slate-600">
                Results are stored locally on this device using browser storage.
              </p>
            </div>

            {historyItems.length > 0 && (
              <button
                type="button"
                onClick={handleClearAll}
                className="inline-flex items-center justify-center rounded-2xl border border-red-300 px-4 py-2 text-sm font-semibold text-red-700 transition hover:bg-red-50"
              >
                Clear All History
              </button>
            )}
          </div>

          {error && (
            <div className="mt-6 rounded-2xl border border-red-200 bg-red-50 px-4 py-3 text-sm text-red-700">
              <span className="font-semibold">Error:</span> {error}
            </div>
          )}

          {historyItems.length === 0 ? (
            <div className="mt-6 rounded-2xl border border-dashed border-slate-300 bg-slate-50 p-8 text-center">
              <p className="text-sm text-slate-600">
                No saved runs yet. Complete an inference on the Home page and it
                will appear here.
              </p>
            </div>
          ) : (
            <div className="mt-6 space-y-6">
              {historyItems.map((item) => (
                <HistoryRunCard
                  key={item.id}
                  item={item}
                  onDelete={handleDelete}
                  onPreviewImage={setSelectedImage}
                  onError={setError}
                />
              ))}
            </div>
          )}
        </div>
      </div>

      <ImageModal
        selectedImage={selectedImage}
        onClose={() => setSelectedImage(null)}
        onDownload={(url, filename) => downloadImage(url, filename, setError)}
      />
    </>
  );
}

export default HistoryPage;