import { fireEvent, render, screen } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";
import HistoryPage from "../../pages/HistoryPage";
import { sampleHistoryItem } from "../support/testData";

const { clearRunHistory, deleteRunFromHistory, getRunHistory, downloadImage } =
  vi.hoisted(() => ({
    clearRunHistory: vi.fn(),
    deleteRunFromHistory: vi.fn(),
    getRunHistory: vi.fn(),
    downloadImage: vi.fn(),
  }));

vi.mock("../../utils/historyStorage", () => ({
  clearRunHistory,
  deleteRunFromHistory,
  getRunHistory,
}));

vi.mock("../../utils/imageDownloads", () => ({
  downloadImage,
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
      <span>Modal: {selectedImage?.key ?? "none"}</span>
      <button onClick={onClose}>Close Modal</button>
      <button onClick={() => onDownload("https://example.com/modal.png", "modal.png")}>
        Download Modal
      </button>
    </div>
  ),
}));

vi.mock("../../components/HistoryRunCard", () => ({
  default: ({
    item,
    onDelete,
    onPreviewImage,
    onError,
  }: {
    item: { id: string };
    onDelete: (id: string) => void;
    onPreviewImage: (image: { key: string; url: string }) => void;
    onError: (message: string) => void;
  }) => (
    <div>
      <span>History Item: {item.id}</span>
      <button onClick={() => onDelete(item.id)}>Delete Card</button>
      <button
        onClick={() => onPreviewImage({ key: "preview", url: "https://example.com/preview.png" })}
      >
        Preview Card Image
      </button>
      <button onClick={() => onError("Card error")}>Emit Card Error</button>
    </div>
  ),
}));

describe("HistoryPage", () => {
  it("renders the empty history state", () => {
    getRunHistory.mockReturnValueOnce([]);

    render(<HistoryPage />);

    expect(screen.getByText(/No saved runs yet/i)).toBeInTheDocument();
    expect(
      screen.queryByRole("button", { name: "Clear All History" })
    ).not.toBeInTheDocument();
  });

  it("renders saved runs and handles card actions", () => {
    getRunHistory.mockReturnValueOnce([sampleHistoryItem]).mockReturnValueOnce([]);

    render(<HistoryPage />);

    fireEvent.click(screen.getByText("Emit Card Error"));
    fireEvent.click(screen.getByText("Preview Card Image"));
    expect(screen.getByText(/Modal:\s*preview/)).toBeInTheDocument();
    fireEvent.click(screen.getByText("Download Modal"));
    fireEvent.click(screen.getByText("Close Modal"));
    fireEvent.click(screen.getByText("Delete Card"));

    expect(deleteRunFromHistory).toHaveBeenCalledWith("run-1");
    expect(screen.getByText("Card error")).toBeInTheDocument();
    expect(downloadImage).toHaveBeenCalledWith(
      "https://example.com/modal.png",
      "modal.png",
      expect.any(Function)
    );
  });

  it("clears all history", () => {
    getRunHistory.mockReturnValue([sampleHistoryItem]);

    render(<HistoryPage />);

    fireEvent.click(screen.getByRole("button", { name: "Clear All History" }));
    expect(clearRunHistory).toHaveBeenCalledTimes(1);
    expect(screen.getByText(/No saved runs yet/i)).toBeInTheDocument();
  });
});

