import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";
import HistoryRunCard from "../../components/HistoryRunCard";
import { sampleHistoryItem } from "../support/testData";

const { downloadRunAsPdf, downloadAllImages, downloadImage } = vi.hoisted(
  () => ({
    downloadRunAsPdf: vi.fn(),
    downloadAllImages: vi.fn(),
    downloadImage: vi.fn(),
  })
);

vi.mock("../../utils/pdfExports", () => ({
  downloadRunAsPdf,
}));

vi.mock("../../utils/imageDownloads", () => ({
  downloadAllImages,
  downloadImage,
}));

vi.mock("../../components/ModelPredictions", () => ({
  default: ({
    predictions,
    onToggleSection,
  }: {
    predictions: Array<{ model_name?: string }>;
    onToggleSection: () => void;
  }) => (
    <div>
      <span>Predictions: {predictions.length}</span>
      <button onClick={onToggleSection}>Toggle Predictions</button>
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
      <span>Images: {Object.keys(images).length}</span>
      <button onClick={onToggleSection}>Toggle Images</button>
      <button onClick={onDownloadAll}>Download All Images</button>
      <button
        onClick={() => onDownloadSingle("https://example.com/overlay.png", "overlay.png")}
      >
        Download One Image
      </button>
      <button
        onClick={() => onPreviewImage("preview-key", "https://example.com/overlay.png")}
      >
        Preview One Image
      </button>
    </div>
  ),
}));

describe("HistoryRunCard", () => {
  it("renders summary data and expanded actions", async () => {
    const onDelete = vi.fn();
    const onPreviewImage = vi.fn();
    const onError = vi.fn();

    render(
      <HistoryRunCard
        item={sampleHistoryItem}
        onDelete={onDelete}
        onPreviewImage={onPreviewImage}
        onError={onError}
      />
    );

    fireEvent.click(screen.getByRole("button", { name: "View Details" }));
    fireEvent.click(screen.getByRole("button", { name: "Download PDF" }));
    await waitFor(() => expect(downloadRunAsPdf).toHaveBeenCalledWith(sampleHistoryItem));
    fireEvent.click(screen.getByRole("button", { name: "Delete" }));
    fireEvent.click(screen.getByText("Toggle Predictions"));
    fireEvent.click(screen.getByText("Toggle Images"));
    fireEvent.click(screen.getByText("Download All Images"));
    fireEvent.click(screen.getByText("Download One Image"));
    fireEvent.click(screen.getByText("Preview One Image"));

    expect(screen.getByText("clinical.csv")).toBeInTheDocument();
    expect(screen.getByText("scan.png")).toBeInTheDocument();
    expect(onDelete).toHaveBeenCalledWith("run-1");
    expect(downloadAllImages).toHaveBeenCalledWith(
      sampleHistoryItem.result.explanatory_images,
      onError
    );
    expect(downloadImage).toHaveBeenCalledWith(
      "https://example.com/overlay.png",
      "overlay.png",
      onError
    );
    expect(onPreviewImage).toHaveBeenCalledWith({
      key: "preview-key",
      url: "https://example.com/overlay.png",
    });
  });

  it("reports pdf generation errors and supports collapsing", async () => {
    const onError = vi.fn();
    downloadRunAsPdf.mockRejectedValueOnce(new Error("PDF exploded"));

    render(
      <HistoryRunCard
        item={{
          ...sampleHistoryItem,
          csvFileNames: [],
          imageFileNames: [],
          result: {
            ...sampleHistoryItem.result,
            diagnosis: {
              alzheimers_yes_no: null,
              alzheimers_binary: null,
              source: null,
            },
          },
        }}
        onDelete={() => {}}
        onPreviewImage={() => {}}
        onError={onError}
      />
    );

    fireEvent.click(screen.getByRole("button", { name: "View Details" }));
    fireEvent.click(screen.getByRole("button", { name: "Download PDF" }));
    await waitFor(() =>
      expect(onError).toHaveBeenCalledWith("PDF exploded")
    );

    fireEvent.click(screen.getByRole("button", { name: "Hide Details" }));
    expect(screen.queryByText("None recorded.")).not.toBeInTheDocument();
  });

  it("shows empty-state file lists when no uploads were stored", () => {
    render(
      <HistoryRunCard
        item={{
          ...sampleHistoryItem,
          csvFileNames: [],
          imageFileNames: [],
        }}
        onDelete={() => {}}
        onPreviewImage={() => {}}
        onError={() => {}}
      />
    );

    fireEvent.click(screen.getByRole("button", { name: "View Details" }));
    expect(screen.getAllByText("None recorded.")).toHaveLength(2);
  });
});

