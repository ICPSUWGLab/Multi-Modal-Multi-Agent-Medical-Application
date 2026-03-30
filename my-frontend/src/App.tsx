import {
  useEffect,
  useMemo,
  useState,
  type ChangeEvent,
  type FormEvent,
} from "react";
import UploadPanel from "./components/UploadPanel";
import ResultsSummary from "./components/ResultsSummary";
import ModelPredictions from "./components/ModelPredictions";
import ExplanatoryImages from "./components/ExplanatoryImages";
import ImageModal from "./components/ImageModal";
import type { ApiResponse, SelectedImage } from "./types/api";

const API_BASE_URL = "http://127.0.0.1:8000";

function App() {
  const [personId, setPersonId] = useState("");
  const [csvFiles, setCsvFiles] = useState<FileList | null>(null);
  const [imageFiles, setImageFiles] = useState<FileList | null>(null);

  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const [result, setResult] = useState<ApiResponse | null>(null);

  const [selectedImage, setSelectedImage] = useState<SelectedImage | null>(null);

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

  const handlePreviewImage = (key: string, url: string) => {
    setSelectedImage({ key, url });
  };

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
            <UploadPanel
              personId={personId}
              csvFileNames={csvFileNames}
              imageFileNames={imageFileNames}
              imagePreviewItems={imagePreviewItems}
              loading={loading}
              error={error}
              showUploadSection={showUploadSection}
              onToggleSection={() =>
                setShowUploadSection((prev) => !prev)
              }
              onPersonIdChange={setPersonId}
              onCsvChange={handleCsvChange}
              onImageChange={handleImageChange}
              onSubmit={handleSubmit}
              onPreviewImage={handlePreviewImage}
            />
          </section>

          <section className="lg:col-span-7">
            <div className="space-y-6">
              <ResultsSummary result={result} loading={loading} />

              {result && (
                <ModelPredictions
                  predictions={result.model_predictions}
                  showPredictionsSection={showPredictionsSection}
                  onToggleSection={() =>
                    setShowPredictionsSection((prev) => !prev)
                  }
                />
              )}

              {result && (
                <ExplanatoryImages
                  images={result.explanatory_images}
                  showImagesSection={showImagesSection}
                  onToggleSection={() =>
                    setShowImagesSection((prev) => !prev)
                  }
                  onDownloadAll={downloadAllImages}
                  onDownloadSingle={downloadImage}
                  onPreviewImage={handlePreviewImage}
                />
              )}
            </div>
          </section>
        </div>
      </div>

      <ImageModal
        selectedImage={selectedImage}
        onClose={() => setSelectedImage(null)}
        onDownload={downloadImage}
      />
    </main>
  );
}

export default App;