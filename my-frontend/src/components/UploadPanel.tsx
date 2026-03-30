import type { ChangeEvent, FormEvent } from "react";
import SectionToggleButton from "./SectionToggleButton";

type ImagePreviewItem = {
  id: string;
  name: string;
  type: string;
  isPreviewable: boolean;
  url: string;
};

type UploadPanelProps = {
  personId: string;
  csvFileNames: string[];
  imageFileNames: string[];
  imagePreviewItems: ImagePreviewItem[];
  loading: boolean;
  error: string;
  showUploadSection: boolean;
  onToggleSection: () => void;
  onPersonIdChange: (value: string) => void;
  onCsvChange: (e: ChangeEvent<HTMLInputElement>) => void;
  onImageChange: (e: ChangeEvent<HTMLInputElement>) => void;
  onSubmit: (e: FormEvent) => void;
  onPreviewImage: (key: string, url: string) => void;
};

function UploadPanel({
  personId,
  csvFileNames,
  imageFileNames,
  imagePreviewItems,
  loading,
  error,
  showUploadSection,
  onToggleSection,
  onPersonIdChange,
  onCsvChange,
  onImageChange,
  onSubmit,
  onPreviewImage,
}: UploadPanelProps) {
  return (
    <div className="rounded-3xl bg-white p-6 shadow-sm ring-1 ring-slate-200">
      <div className="flex items-start justify-between gap-4">
        <div>
          <h2 className="text-xl font-semibold text-slate-900">
            Upload Inputs
          </h2>
          <p className="mt-1 text-sm text-slate-600">
            Provide at least one CSV file or one image file. A person ID is
            optional.
          </p>
        </div>

        <SectionToggleButton
          isOpen={showUploadSection}
          onClick={onToggleSection}
        />
      </div>

      {showUploadSection && (
        <form onSubmit={onSubmit} className="mt-6 space-y-6">
          <div>
            <label
              htmlFor="personId"
              className="block text-sm font-medium text-slate-700"
            >
              Person ID
            </label>
            <input
              id="personId"
              type="text"
              value={personId}
              onChange={(e) => onPersonIdChange(e.target.value)}
              placeholder="Optional person identifier"
              className="mt-2 w-full rounded-2xl border border-slate-300 bg-white px-4 py-3 text-slate-900 outline-none transition focus:border-slate-500 focus:ring-4 focus:ring-slate-200"
            />
          </div>

          <div>
            <label
              htmlFor="csvFiles"
              className="block text-sm font-medium text-slate-700"
            >
              CSV Files
            </label>
            <div className="mt-2 rounded-2xl border border-dashed border-slate-300 bg-slate-50 p-4">
              <input
                id="csvFiles"
                type="file"
                accept=".csv"
                multiple
                onChange={onCsvChange}
                className="block w-full text-sm text-slate-700 file:mr-4 file:rounded-xl file:border-0 file:bg-slate-900 file:px-4 file:py-2 file:text-sm file:font-medium file:text-white hover:file:bg-slate-800"
              />

              {csvFileNames.length > 0 && (
                <div className="mt-4 max-h-44 overflow-y-auto pr-2">
                  <ul className="space-y-2">
                    {csvFileNames.map((name) => (
                      <li
                        key={name}
                        className="rounded-xl bg-white px-3 py-2 text-sm text-slate-700 ring-1 ring-slate-200"
                      >
                        {name}
                      </li>
                    ))}
                  </ul>
                </div>
              )}
            </div>
          </div>

          <div>
            <label
              htmlFor="imageFiles"
              className="block text-sm font-medium text-slate-700"
            >
              Image Files
            </label>
            <div className="mt-2 rounded-2xl border border-dashed border-slate-300 bg-slate-50 p-4">
              <input
                id="imageFiles"
                type="file"
                accept=".jpg,.jpeg,.png,.bmp,.gif,.tif,.tiff,.webp,.zip"
                multiple
                onChange={onImageChange}
                className="block w-full text-sm text-slate-700 file:mr-4 file:rounded-xl file:border-0 file:bg-slate-900 file:px-4 file:py-2 file:text-sm file:font-medium file:text-white hover:file:bg-slate-800"
              />

              {imageFileNames.length > 0 && (
                <div className="mt-4 max-h-44 overflow-y-auto pr-2">
                  <ul className="space-y-2">
                    {imageFileNames.map((name) => (
                      <li
                        key={name}
                        className="rounded-xl bg-white px-3 py-2 text-sm text-slate-700 ring-1 ring-slate-200"
                      >
                        {name}
                      </li>
                    ))}
                  </ul>
                </div>
              )}

              {imagePreviewItems.length > 0 && (
                <div className="mt-5">
                  <p className="mb-3 text-sm font-semibold text-slate-700">
                    Selected Image Previews
                  </p>

                  <div className="max-h-80 overflow-y-auto pr-2">
                    <div className="grid grid-cols-2 gap-3 sm:grid-cols-3">
                      {imagePreviewItems.map((item) => (
                        <div
                          key={item.id}
                          className="overflow-hidden rounded-2xl border border-slate-200 bg-white"
                        >
                          {item.isPreviewable ? (
                            <button
                              type="button"
                              onClick={() =>
                                onPreviewImage(item.name, item.url)
                              }
                              className="block w-full"
                            >
                              <img
                                src={item.url}
                                alt={item.name}
                                className="h-28 w-full object-cover"
                              />
                            </button>
                          ) : (
                            <div className="flex h-28 items-center justify-center bg-slate-100 px-2 text-center text-xs text-slate-500">
                              Preview not available
                            </div>
                          )}

                          <div className="border-t border-slate-200 px-3 py-2">
                            <p className="truncate text-xs font-medium text-slate-700">
                              {item.name}
                            </p>
                          </div>
                        </div>
                      ))}
                    </div>
                  </div>
                </div>
              )}
            </div>
          </div>

          <button
            type="submit"
            disabled={loading}
            className="inline-flex w-full items-center justify-center rounded-2xl bg-slate-900 px-5 py-3 text-sm font-semibold text-white transition hover:bg-slate-800 disabled:cursor-not-allowed disabled:bg-slate-400"
          >
            {loading ? "Analyzing..." : "Upload and Run Inference"}
          </button>
        </form>
      )}

      {error && (
        <div className="mt-6 rounded-2xl border border-red-200 bg-red-50 px-4 py-3 text-sm text-red-700">
          <span className="font-semibold">Error:</span> {error}
        </div>
      )}
    </div>
  );
}

export default UploadPanel;