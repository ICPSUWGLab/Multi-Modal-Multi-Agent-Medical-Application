import {
  useEffect,
  useMemo,
  useState,
  type ChangeEvent,
  type FormEvent,
} from "react";

type Diagnosis = {
  alzheimers_yes_no: string | null;
  alzheimers_binary: number | null;
  source: string | null;
};

type ModelPrediction = {
  model_slug?: string;
  model_name?: string;
  model_type?: string;
  pred_label?: string | number | null;
  confidence?: number | null;
  alzheimers_yes_no?: string;
};

type ApiResponse = {
  person_id: string;
  diagnosis: Diagnosis;
  model_predictions: ModelPrediction[];
  explanatory_images: Record<string, string>;
};

const API_BASE_URL = "http://127.0.0.1:8000";

function App() {
  const [personId, setPersonId] = useState("");
  const [csvFiles, setCsvFiles] = useState<FileList | null>(null);
  const [imageFiles, setImageFiles] = useState<FileList | null>(null);

  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const [result, setResult] = useState<ApiResponse | null>(null);

  const [selectedImage, setSelectedImage] = useState<{
    key: string;
    url: string;
  } | null>(null);

  const [showUploadSection, setShowUploadSection] = useState(true);
  const [showPredictionsSection, setShowPredictionsSection] = useState(true);
  const [showImagesSection, setShowImagesSection] = useState(true);

  const handleCsvChange = (e: ChangeEvent<HTMLInputElement>) => {
    setCsvFiles(e.target.files);
  };

  const handleImageChange = (e: ChangeEvent<HTMLInputElement>) => {
    setImageFiles(e.target.files);
  };

  const handleSubmit = async (e: FormEvent) => {
    e.preventDefault();
    setError("");
    setResult(null);

    const hasCsv = csvFiles && csvFiles.length > 0;
    const hasImages = imageFiles && imageFiles.length > 0;

    if (!hasCsv && !hasImages) {
      setError("Please select at least one CSV or image file.");
      return;
    }

    const formData = new FormData();

    if (csvFiles) {
      for (const file of Array.from(csvFiles)) {
        formData.append("csv", file);
      }
    }

    if (imageFiles) {
      for (const file of Array.from(imageFiles)) {
        formData.append("img", file);
      }
    }

    if (personId.trim()) {
      formData.append("person_id", personId.trim());
    }

    try {
      setLoading(true);

      const response = await fetch(`${API_BASE_URL}/infer/upload`, {
        method: "POST",
        body: formData,
      });

      const data = await response.json();

      if (!response.ok) {
        throw new Error(data.detail || "Request failed.");
      }

      setResult(data);
    } catch (err) {
      const message =
        err instanceof Error ? err.message : "Something went wrong.";
      setError(message);
    } finally {
      setLoading(false);
    }
  };

  const downloadImage = async (url: string, filename: string) => {
    try {
      const response = await fetch(url);
      const blob = await response.blob();
      const blobUrl = window.URL.createObjectURL(blob);

      const link = document.createElement("a");
      link.href = blobUrl;
      link.download = filename;
      document.body.appendChild(link);
      link.click();
      link.remove();

      window.URL.revokeObjectURL(blobUrl);
    } catch {
      setError(`Failed to download ${filename}`);
    }
  };

  const downloadAllImages = async () => {
    if (!result) return;

    const entries = Object.entries(result.explanatory_images);
    for (const [key, url] of entries) {
      await downloadImage(url, `${key}.png`);
    }
  };

  const csvFileNames = csvFiles ? Array.from(csvFiles).map((file) => file.name) : [];
  const imageFileNames = imageFiles
    ? Array.from(imageFiles).map((file) => file.name)
    : [];

  const imagePreviewItems = useMemo(() => {
    if (!imageFiles) return [];

    return Array.from(imageFiles).map((file, index) => ({
      id: `${file.name}-${index}`,
      name: file.name,
      type: file.type,
      isPreviewable:
        file.type.startsWith("image/") ||
        /\.(jpg|jpeg|png|bmp|gif|tif|tiff|webp)$/i.test(file.name),
      url: URL.createObjectURL(file),
    }));
  }, [imageFiles]);

  useEffect(() => {
    return () => {
      for (const item of imagePreviewItems) {
        URL.revokeObjectURL(item.url);
      }
    };
  }, [imagePreviewItems]);

  const SectionToggleButton = ({
    isOpen,
    onClick,
  }: {
    isOpen: boolean;
    onClick: () => void;
  }) => (
    <button
      type="button"
      onClick={onClick}
      className="inline-flex items-center justify-center rounded-xl border border-slate-300 px-3 py-2 text-sm font-medium text-slate-700 transition hover:bg-slate-100"
    >
      {isOpen ? "Collapse" : "Expand"}
    </button>
  );

  return (
    <main className="min-h-screen bg-slate-100">
      <div className="mx-auto max-w-6xl px-4 py-8 sm:px-6 lg:px-8">
        <header className="mb-8">
          <div className="rounded-3xl bg-gradient-to-r from-slate-900 to-slate-700 px-6 py-8 text-white shadow-lg">
            <p className="text-sm font-medium uppercase tracking-[0.2em] text-slate-300">
              Medical Inference Dashboard
            </p>
            <h1 className="mt-2 text-3xl font-bold tracking-tight sm:text-4xl">
              Alzheimer&apos;s Inference Upload
            </h1>
            <p className="mt-3 max-w-3xl text-sm text-slate-200 sm:text-base">
              Upload one or more CSV files and/or brain images to run the
              inference pipeline and review the returned diagnosis, model
              predictions, and explanatory images.
            </p>
          </div>
        </header>

        <div className="grid gap-8 lg:grid-cols-12">
          <section className="lg:col-span-5">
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
                  onClick={() => setShowUploadSection((prev) => !prev)}
                />
              </div>

              {showUploadSection && (
                <form onSubmit={handleSubmit} className="mt-6 space-y-6">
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
                      onChange={(e) => setPersonId(e.target.value)}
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
                        onChange={handleCsvChange}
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
                        onChange={handleImageChange}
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
                                        setSelectedImage({
                                          key: item.name,
                                          url: item.url,
                                        })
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
          </section>

          <section className="lg:col-span-7">
            <div className="space-y-6">
              <div className="rounded-3xl bg-white p-6 shadow-sm ring-1 ring-slate-200">
                <div className="flex items-start justify-between gap-4">
                  <div>
                    <h2 className="text-xl font-semibold text-slate-900">
                      Results
                    </h2>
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
                )}
              </div>

              {result && (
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
                      onClick={() =>
                        setShowPredictionsSection((prev) => !prev)
                      }
                    />
                  </div>

                  {showPredictionsSection &&
                    (result.model_predictions.length === 0 ? (
                      <div className="mt-6 rounded-2xl bg-slate-50 p-6 text-sm text-slate-600">
                        No model predictions returned.
                      </div>
                    ) : (
                      <div className="mt-6 max-h-[32rem] overflow-y-auto pr-2">
                        <div className="space-y-4">
                          {result.model_predictions.map((pred, index) => (
                            <div
                              key={`${pred.model_slug ?? "model"}-${index}`}
                              className="rounded-2xl border border-slate-200 bg-slate-50 p-4"
                            >
                              <div className="flex flex-col gap-3 sm:flex-row sm:items-start sm:justify-between">
                                <div>
                                  <h4 className="text-base font-semibold text-slate-900">
                                    {pred.model_name ??
                                      pred.model_slug ??
                                      "Unknown model"}
                                  </h4>
                                  <p className="mt-1 text-sm text-slate-500">
                                    {pred.model_slug ?? "No slug available"}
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
                          ))}
                        </div>
                      </div>
                    ))}
                </div>
              )}

              {result && (
                <div className="rounded-3xl bg-white p-6 shadow-sm ring-1 ring-slate-200">
                  <div className="flex flex-col gap-4 sm:flex-row sm:items-start sm:justify-between">
                    <div>
                      <h3 className="text-lg font-semibold text-slate-900">
                        Explanatory Images
                      </h3>
                      <p className="mt-1 text-sm text-slate-600">
                        Click an image to enlarge it or download it.
                      </p>
                    </div>

                    <div className="flex items-center gap-2">
                      {Object.keys(result.explanatory_images).length > 0 && (
                        <button
                          type="button"
                          onClick={downloadAllImages}
                          className="inline-flex items-center justify-center rounded-2xl bg-slate-900 px-4 py-2 text-sm font-semibold text-white transition hover:bg-slate-800"
                        >
                          Download All
                        </button>
                      )}

                      <SectionToggleButton
                        isOpen={showImagesSection}
                        onClick={() => setShowImagesSection((prev) => !prev)}
                      />
                    </div>
                  </div>

                  {showImagesSection &&
                    (Object.keys(result.explanatory_images).length === 0 ? (
                      <div className="mt-6 rounded-2xl bg-slate-50 p-6 text-sm text-slate-600">
                        No explanatory images returned.
                      </div>
                    ) : (
                      <div className="mt-6 max-h-[36rem] overflow-y-auto pr-2">
                        <div className="grid gap-6 md:grid-cols-2">
                          {Object.entries(result.explanatory_images).map(
                            ([key, url]) => (
                              <div
                                key={key}
                                className="overflow-hidden rounded-2xl border border-slate-200 bg-slate-50"
                              >
                                <div className="flex items-center justify-between gap-3 border-b border-slate-200 bg-white px-4 py-3">
                                  <h4 className="text-sm font-semibold text-slate-900">
                                    {key}
                                  </h4>
                                  <button
                                    type="button"
                                    onClick={() =>
                                      downloadImage(url, `${key}.png`)
                                    }
                                    className="rounded-xl bg-slate-900 px-3 py-2 text-xs font-medium text-white transition hover:bg-slate-800"
                                  >
                                    Download
                                  </button>
                                </div>

                                <button
                                  type="button"
                                  onClick={() => setSelectedImage({ key, url })}
                                  className="block w-full p-4 text-left"
                                >
                                  <img
                                    src={url}
                                    alt={key}
                                    className="w-full rounded-xl border border-slate-200 bg-white object-cover transition hover:scale-[1.01]"
                                  />
                                </button>
                              </div>
                            )
                          )}
                        </div>
                      </div>
                    ))}
                </div>
              )}
            </div>
          </section>
        </div>
      </div>

      {selectedImage && (
        <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/75 p-4">
          <div className="relative w-full max-w-5xl rounded-3xl bg-white p-4 shadow-2xl">
            <div className="mb-4 flex items-center justify-between gap-3">
              <div>
                <h4 className="text-lg font-semibold text-slate-900">
                  {selectedImage.key}
                </h4>
                <p className="text-sm text-slate-500">
                  Enlarged image preview
                </p>
              </div>

              <div className="flex items-center gap-2">
                <button
                  type="button"
                  onClick={() =>
                    downloadImage(
                      selectedImage.url,
                      `${selectedImage.key}.png`
                    )
                  }
                  className="rounded-2xl bg-slate-900 px-4 py-2 text-sm font-semibold text-white hover:bg-slate-800"
                >
                  Download
                </button>
                <button
                  type="button"
                  onClick={() => setSelectedImage(null)}
                  className="rounded-2xl border border-slate-300 px-4 py-2 text-sm font-semibold text-slate-700 hover:bg-slate-100"
                >
                  Close
                </button>
              </div>
            </div>

            <div className="max-h-[80vh] overflow-auto rounded-2xl bg-slate-100 p-3">
              <img
                src={selectedImage.url}
                alt={selectedImage.key}
                className="mx-auto w-full rounded-2xl border border-slate-200 bg-white object-contain"
              />
            </div>
          </div>
        </div>
      )}
    </main>
  );
}

export default App;