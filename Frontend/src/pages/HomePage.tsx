import {
  useEffect,
  useMemo,
  useState,
  type ChangeEvent,
  type FormEvent,
} from "react";
import UploadPanel from "../components/UploadPanel";
import ResultsSummary from "../components/ResultsSummary";
import ModelPredictions from "../components/ModelPredictions";
import CsvModelTrace from "../components/CsvModelTrace";
import ImageModelTrace from "../components/ImageModelTrace";
import ExplanatoryImages from "../components/ExplanatoryImages";
import ImageModal from "../components/ImageModal";
import type { ApiResponse, SelectedImage } from "../types/api";
import type { RunHistoryItem } from "../types/history";
import { saveRunToHistory } from "../utils/historyStorage";
import { downloadAllImages, downloadImage } from "../utils/imageDownloads";
import {
  buildSuspiciousResultWarnings,
  validateUploadedImages,
  type ImageValidationIssue,
} from "../utils/imageValidation";

const API_BASE_URL = "http://127.0.0.1:8000";

function HomePage() {
  const [personId, setPersonId] = useState("");
  const [csvFiles, setCsvFiles] = useState<FileList | null>(null);
  const [imageFiles, setImageFiles] = useState<FileList | null>(null);

  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const [result, setResult] = useState<ApiResponse | null>(null);

  const [selectedImage, setSelectedImage] = useState<SelectedImage | null>(null);

  const [showUploadSection, setShowUploadSection] = useState(true);
  const [showPredictionsSection, setShowPredictionsSection] = useState(true);
  const [showCsvTraceSection, setShowCsvTraceSection] = useState(true);
  const [showImageTraceSection, setShowImageTraceSection] = useState(true);
  const [showImagesSection, setShowImagesSection] = useState(true);

  const [imageConfirmationChecked, setImageConfirmationChecked] =
    useState(false);
  const [validationMessages, setValidationMessages] = useState<
    ImageValidationIssue[]
  >([]);

  const handleCsvChange = (e: ChangeEvent<HTMLInputElement>) => {
    setCsvFiles(e.target.files);
  };

  const handleImageChange = (e: ChangeEvent<HTMLInputElement>) => {
    setImageFiles(e.target.files);
  };

  const csvFileNames = csvFiles
    ? Array.from(csvFiles).map((file) => file.name)
    : [];
  const imageFileNames = imageFiles
    ? Array.from(imageFiles).map((file) => file.name)
    : [];

  const imageWarningsByFile = useMemo(() => {
    const warningMap = new Map<string, string[]>();

    for (const issue of validationMessages) {
      if (issue.level !== "warning" || !issue.fileName) continue;

      const existing = warningMap.get(issue.fileName) ?? [];
      existing.push(issue.message);
      warningMap.set(issue.fileName, existing);
    }

    return warningMap;
  }, [validationMessages]);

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
      warnings: imageWarningsByFile.get(file.name) ?? [],
    }));
  }, [imageFiles, imageWarningsByFile]);

  useEffect(() => {
    return () => {
      for (const item of imagePreviewItems) {
        URL.revokeObjectURL(item.url);
      }
    };
  }, [imagePreviewItems]);

  useEffect(() => {
    const runValidation = async () => {
      if (!imageFiles || imageFiles.length === 0) {
        setValidationMessages([]);
        setImageConfirmationChecked(false);
        return;
      }

      const files = Array.from(imageFiles);
      const result = await validateUploadedImages(files);
      setValidationMessages(result.issues);
    };

    void runValidation();
  }, [imageFiles]);

  const resultWarnings = useMemo(() => {
    if (!result) return [];

    return buildSuspiciousResultWarnings({
      modelPredictionCount: result.model_predictions.length,
      explanatoryImageCount: Object.keys(result.explanatory_images).length,
      diagnosisSource: result.diagnosis.source,
      predictions: result.model_predictions,
    });
  }, [result]);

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

    const validationErrors = validationMessages.filter(
      (msg) => msg.level === "error"
    );

    if (validationErrors.length > 0) {
      setError("Please resolve the upload validation errors before submitting.");
      return;
    }

    if (hasImages && !imageConfirmationChecked) {
      setError(
        "Please confirm that the uploaded images are intended brain scan / MRI-related inputs."
      );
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

      const historyItem: RunHistoryItem = {
        id: crypto.randomUUID(),
        createdAt: new Date().toISOString(),
        personIdInput: personId.trim(),
        csvFileNames,
        imageFileNames,
        result: data,
      };

      saveRunToHistory(historyItem);
    } catch (err) {
      const message =
        err instanceof Error ? err.message : "Something went wrong.";
      setError(message);
    } finally {
      setLoading(false);
    }
  };

  return (
    <>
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
            imageConfirmationChecked={imageConfirmationChecked}
            validationMessages={validationMessages}
            onToggleSection={() => setShowUploadSection((prev) => !prev)}
            onPersonIdChange={setPersonId}
            onCsvChange={handleCsvChange}
            onImageChange={handleImageChange}
            onSubmit={handleSubmit}
            onPreviewImage={(key, url, warnings) =>
              setSelectedImage({ key, url, warnings })
            }
            onImageConfirmationChange={setImageConfirmationChecked}
          />
        </section>

        <section className="lg:col-span-7">
          <div className="space-y-6">
            <ResultsSummary
              result={result}
              loading={loading}
              resultWarnings={resultWarnings}
            />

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
              <CsvModelTrace
                traces={result.csv_model_trace ?? []}
                showCsvTraceSection={showCsvTraceSection}
                onToggleSection={() =>
                  setShowCsvTraceSection((prev) => !prev)
                }
              />
            )}

            {result && (
              <ImageModelTrace
                traces={result.image_model_trace ?? []}
                showImageTraceSection={showImageTraceSection}
                onToggleSection={() =>
                  setShowImageTraceSection((prev) => !prev)
                }
                onPreviewImage={(key, url) =>
                  setSelectedImage({ key, url, warnings: [] })
                }
              />
            )}

            {result && (
              <ExplanatoryImages
                images={result.explanatory_images}
                showImagesSection={showImagesSection}
                onToggleSection={() => setShowImagesSection((prev) => !prev)}
                onDownloadAll={() =>
                  downloadAllImages(result.explanatory_images, setError)
                }
                onDownloadSingle={(url, filename) =>
                  downloadImage(url, filename, setError)
                }
                onPreviewImage={(key, url) =>
                  setSelectedImage({ key, url, warnings: [] })
                }
              />
            )}
          </div>
        </section>
      </div>

      <ImageModal
        selectedImage={selectedImage}
        onClose={() => setSelectedImage(null)}
        onDownload={(url, filename) => downloadImage(url, filename, setError)}
      />
    </>
  );
}

export default HomePage;
