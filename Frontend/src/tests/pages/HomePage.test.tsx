import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";
import HomePage from "../../pages/HomePage";
import { sampleApiResponse } from "../support/testData";

const {
  saveRunToHistory,
  downloadAllImages,
  downloadImage,
  validateUploadedImages,
  buildSuspiciousResultWarnings,
} = vi.hoisted(() => ({
  saveRunToHistory: vi.fn(),
  downloadAllImages: vi.fn(),
  downloadImage: vi.fn(),
  validateUploadedImages: vi.fn(),
  buildSuspiciousResultWarnings: vi.fn(() => ["Suspicious result"]),
}));

function makeFileList(files: File[]): FileList {
  const fileList = {
    item: (index: number) => files[index] ?? null,
  } as FileList;

  Object.defineProperty(fileList, "length", {
    value: files.length,
    enumerable: true,
  });

  files.forEach((file, index) => {
    Object.defineProperty(fileList, index, {
      value: file,
      enumerable: true,
    });
  });

  return fileList;
}

vi.mock("../../utils/historyStorage", () => ({
  saveRunToHistory,
}));

vi.mock("../../utils/imageDownloads", () => ({
  downloadAllImages,
  downloadImage,
}));

vi.mock("../../utils/imageValidation", () => ({
  validateUploadedImages,
  buildSuspiciousResultWarnings,
}));

vi.mock("../../components/UploadPanel", () => ({
  default: ({
    personId,
    imagePreviewItems,
    loading,
    error,
    validationMessages,
    imageConfirmationChecked,
    onToggleSection,
    onPersonIdChange,
    onCsvChange,
    onImageChange,
    onSubmit,
    onPreviewImage,
    onImageConfirmationChange,
  }: {
    personId: string;
    imagePreviewItems: Array<{ isPreviewable: boolean; warnings?: string[] }>;
    loading: boolean;
    error: string;
    validationMessages: Array<{ message: string }>;
    imageConfirmationChecked: boolean;
    onToggleSection: () => void;
    onPersonIdChange: (value: string) => void;
    onCsvChange: (event: React.ChangeEvent<HTMLInputElement>) => void;
    onImageChange: (event: React.ChangeEvent<HTMLInputElement>) => void;
    onSubmit: (event: React.FormEvent) => void;
    onPreviewImage: (key: string, url: string, warnings?: string[]) => void;
    onImageConfirmationChange: (checked: boolean) => void;
  }) => (
    <div>
      <span>Upload Loading: {String(loading)}</span>
      <span>Upload Error: {error}</span>
      <span>Validation Count: {validationMessages.length}</span>
      <span>
        Previewable Count: {imagePreviewItems.filter((item) => item.isPreviewable).length}
      </span>
      <span>
        Preview Warnings: {imagePreviewItems.flatMap((item) => item.warnings ?? []).length}
      </span>
      <span>Person ID Value: {personId}</span>
      <span>Image Confirmed: {String(imageConfirmationChecked)}</span>
      <button onClick={onToggleSection}>Toggle Upload</button>
      <button onClick={() => onPersonIdChange("  person-42  ")}>Set Person ID</button>
      <button
        onClick={() =>
          onCsvChange({
            target: {
              files: makeFileList([new File(["csv"], "labs.csv", { type: "text/csv" })]),
            },
          } as React.ChangeEvent<HTMLInputElement>)
        }
      >
        Set CSV
      </button>
      <button
        onClick={() =>
          onImageChange({
            target: {
              files: makeFileList([new File(["img"], "scan.png", { type: "image/png" })]),
            },
          } as React.ChangeEvent<HTMLInputElement>)
        }
      >
        Set Image
      </button>
      <button
        onClick={() =>
          onImageChange({
            target: {
              files: makeFileList([
                new File(["img"], "scan.JPG", { type: "application/octet-stream" }),
              ]),
            },
          } as React.ChangeEvent<HTMLInputElement>)
        }
      >
        Set Extension Image
      </button>
      <button
        onClick={() =>
          onPreviewImage("upload-preview", "blob:upload-preview", ["Review upload"])
        }
      >
        Preview Upload Image
      </button>
      <button onClick={() => onImageConfirmationChange(true)}>Confirm Images</button>
      <button
        onClick={() =>
          onSubmit({ preventDefault: vi.fn() } as unknown as React.FormEvent)
        }
      >
        Submit Form
      </button>
    </div>
  ),
}));

vi.mock("../../components/ResultsSummary", () => ({
  default: ({
    result,
    loading,
    resultWarnings,
  }: {
    result: { person_id?: string } | null;
    loading: boolean;
    resultWarnings: string[];
  }) => (
    <div>
      <span>Results Loading: {String(loading)}</span>
      <span>Result Person: {result?.person_id ?? "none"}</span>
      <span>Warnings Count: {resultWarnings.length}</span>
    </div>
  ),
}));

vi.mock("../../components/ModelPredictions", () => ({
  default: ({
    predictions,
    onToggleSection,
  }: {
    predictions: unknown[];
    onToggleSection: () => void;
  }) => (
    <div>
      <span>Predictions Count: {predictions.length}</span>
      <button onClick={onToggleSection}>Toggle Prediction Section</button>
    </div>
  ),
}));

vi.mock("../../components/CsvModelTrace", () => ({
  default: ({
    traces,
    onToggleSection,
  }: {
    traces: Array<{ input_csv: string }>;
    onToggleSection: () => void;
  }) => (
    <div>
      <span>CSV Trace Count: {traces.length}</span>
      <button onClick={onToggleSection}>Toggle CSV Trace Section</button>
    </div>
  ),
}));

vi.mock("../../components/ImageModelTrace", () => ({
  default: ({
    traces,
    onToggleSection,
    onPreviewImage,
  }: {
    traces: Array<{ input_image: string }>;
    onToggleSection: () => void;
    onPreviewImage: (key: string, url: string) => void;
  }) => (
    <div>
      <span>Image Trace Count: {traces.length}</span>
      <button onClick={onToggleSection}>Toggle Image Trace Section</button>
      <button
        onClick={() =>
          onPreviewImage("trace-preview", "https://example.com/uploads/scan.png")
        }
      >
        Preview Trace Image
      </button>
    </div>
  ),
}));

vi.mock("../../components/ExplanatoryImages", () => ({
  default: ({
    images,
    onToggleSection,
    onDownloadAll,
    onDownloadSingle,
    onPreviewImage,
  }: {
    images: Record<string, string>;
    onToggleSection: () => void;
    onDownloadAll: () => void;
    onDownloadSingle: (url: string, filename: string) => void;
    onPreviewImage: (key: string, url: string) => void;
  }) => (
    <div>
      <span>Images Count: {Object.keys(images).length}</span>
      <button onClick={onToggleSection}>Toggle Image Section</button>
      <button onClick={onDownloadAll}>Download All From Result</button>
      <button
        onClick={() => onDownloadSingle("https://example.com/one.png", "one.png")}
      >
        Download Single From Result
      </button>
      <button
        onClick={() => onPreviewImage("result-preview", "https://example.com/preview.png")}
      >
        Preview Result Image
      </button>
    </div>
  ),
}));

vi.mock("../../components/ImageModal", () => ({
  default: ({
    selectedImage,
    onClose,
    onDownload,
  }: {
    selectedImage: { key: string; url: string } | null;
    onClose: () => void;
    onDownload: (url: string, filename: string) => void;
  }) => (
    <div>
      <span>Modal Selected: {selectedImage?.key ?? "none"}</span>
      <button onClick={onClose}>Close Image Modal</button>
      <button onClick={() => onDownload("https://example.com/modal.png", "modal.png")}>
        Download From Modal
      </button>
    </div>
  ),
}));

describe("HomePage", () => {
  it("shows validation and missing-input submission errors", async () => {
    render(<HomePage />);

    fireEvent.click(screen.getByText("Submit Form"));
    expect(screen.getByText(/Please select at least one CSV or image file/)).toBeInTheDocument();

    validateUploadedImages.mockResolvedValueOnce({
      issues: [{ level: "error", message: "Bad image" }],
      previewableCount: 1,
      suspiciousCount: 0,
    });

    fireEvent.click(screen.getByText("Set Image"));
    await waitFor(() => expect(validateUploadedImages).toHaveBeenCalledTimes(1));
    fireEvent.click(screen.getByText("Submit Form"));

    expect(screen.getByText(/Please resolve the upload validation errors/)).toBeInTheDocument();
  });

  it("blocks image submission until confirmation is checked", async () => {
    validateUploadedImages.mockResolvedValueOnce({
      issues: [],
      previewableCount: 1,
      suspiciousCount: 0,
    });

    render(<HomePage />);

    fireEvent.click(screen.getByText("Set Image"));

    await waitFor(() => expect(screen.getByText("Validation Count: 0")).toBeInTheDocument());
    fireEvent.click(screen.getByText("Submit Form"));

    expect(
      screen.getByText(/Please confirm that the uploaded images are intended/)
    ).toBeInTheDocument();
  });

  it("marks extension-based images as previewable and carries warning messages", async () => {
    validateUploadedImages.mockResolvedValueOnce({
      issues: [{ level: "warning", message: "Odd upload", fileName: "scan.JPG" }],
      previewableCount: 1,
      suspiciousCount: 1,
    });

    render(<HomePage />);

    fireEvent.click(screen.getByText("Set Extension Image"));

    await waitFor(() =>
      expect(screen.getByText("Previewable Count: 1")).toBeInTheDocument()
    );
    expect(screen.getByText("Preview Warnings: 1")).toBeInTheDocument();
  });

  it("submits successfully and wires result interactions", async () => {
    validateUploadedImages.mockResolvedValueOnce({
      issues: [{ level: "warning", message: "Check file", fileName: "scan.png" }],
      previewableCount: 1,
      suspiciousCount: 1,
    });
    vi.mocked(fetch).mockResolvedValueOnce({
      ok: true,
      json: async () => sampleApiResponse,
    } as Response);

    render(<HomePage />);

    fireEvent.click(screen.getByText("Set Person ID"));
    fireEvent.click(screen.getByText("Set CSV"));
    fireEvent.click(screen.getByText("Set Image"));

    await waitFor(() => expect(screen.getByText("Validation Count: 1")).toBeInTheDocument());

    fireEvent.click(screen.getByText("Preview Upload Image"));
    expect(screen.getByText("Modal Selected: upload-preview")).toBeInTheDocument();

    fireEvent.click(screen.getByText("Confirm Images"));
    fireEvent.click(screen.getByText("Submit Form"));

    await waitFor(() => expect(saveRunToHistory).toHaveBeenCalledTimes(1));

    const fetchCall = vi.mocked(fetch).mock.calls[0];
    const formData = fetchCall[1]?.body as FormData;

    fireEvent.click(screen.getByText("Download All From Result"));
    fireEvent.click(screen.getByText("Download Single From Result"));
    fireEvent.click(screen.getByText("Preview Result Image"));
    fireEvent.click(screen.getByText("Download From Modal"));
    fireEvent.click(screen.getByText("Close Image Modal"));
    fireEvent.click(screen.getByText("Toggle Prediction Section"));
    fireEvent.click(screen.getByText("Toggle CSV Trace Section"));
    fireEvent.click(screen.getByText("Toggle Image Trace Section"));
    fireEvent.click(screen.getByText("Toggle Image Section"));
    fireEvent.click(screen.getByText("Toggle Upload"));
    fireEvent.click(screen.getByText("Preview Trace Image"));

    expect(fetchCall[0]).toBe("http://127.0.0.1:8000/infer/upload");
    expect(formData.get("person_id")).toBe("person-42");
    expect(formData.getAll("csv")).toHaveLength(1);
    expect(formData.getAll("img")).toHaveLength(1);
    expect(screen.getByText("Result Person: person-123")).toBeInTheDocument();
    expect(screen.getByText("Warnings Count: 1")).toBeInTheDocument();
    expect(screen.getByText("CSV Trace Count: 1")).toBeInTheDocument();
    expect(screen.getByText("Image Trace Count: 1")).toBeInTheDocument();
    expect(downloadAllImages).toHaveBeenCalledWith(
      sampleApiResponse.explanatory_images,
      expect.any(Function)
    );
    expect(downloadImage).toHaveBeenCalledWith(
      "https://example.com/one.png",
      "one.png",
      expect.any(Function)
    );
    expect(downloadImage).toHaveBeenCalledWith(
      "https://example.com/modal.png",
      "modal.png",
      expect.any(Function)
    );
  });

  it("surfaces API failures", async () => {
    validateUploadedImages.mockResolvedValueOnce({
      issues: [],
      previewableCount: 0,
      suspiciousCount: 0,
    });
    vi.mocked(fetch).mockResolvedValueOnce({
      ok: false,
      json: async () => ({ detail: "Backend rejected request" }),
    } as Response);

    render(<HomePage />);

    fireEvent.click(screen.getByText("Set CSV"));
    fireEvent.click(screen.getByText("Submit Form"));

    await waitFor(() =>
      expect(screen.getByText("Upload Error: Backend rejected request")).toBeInTheDocument()
    );
  });
});

