import { beforeEach, describe, expect, it, vi } from "vitest";
import { downloadRunAsPdf } from "../../utils/pdfExports";
import { sampleHistoryItem } from "../support/testData";

const docState = {
  text: vi.fn(),
  addPage: vi.fn(),
  addImage: vi.fn(),
  save: vi.fn(),
  setFont: vi.fn(),
  setFontSize: vi.fn(),
  splitTextToSize: vi.fn((text: string) => [text]),
  getImageProperties: vi.fn(() => ({ width: 400, height: 200 })),
  internal: {
    pageSize: {
      getWidth: vi.fn(() => 210),
      getHeight: vi.fn(() => 297),
    },
  },
};

vi.mock("jspdf", () => ({
  jsPDF: vi.fn(() => docState),
}));

class MockFileReader {
  result: string | ArrayBuffer | null = "data:image/png;base64,abc";
  onloadend: null | (() => void) = null;
  onerror: null | (() => void) = null;

  readAsDataURL() {
    queueMicrotask(() => this.onloadend?.());
  }
}

class FailingFileReader {
  result: string | ArrayBuffer | null = null;
  onloadend: null | (() => void) = null;
  onerror: null | (() => void) = null;

  readAsDataURL() {
    queueMicrotask(() => this.onerror?.());
  }
}

describe("pdfExports", () => {
  beforeEach(() => {
    docState.internal.pageSize.getHeight.mockReturnValue(297);
  });

  it("creates a pdf report with embedded images", async () => {
    vi.stubGlobal("FileReader", MockFileReader);
    docState.internal.pageSize.getHeight.mockReturnValue(20);
    vi.mocked(fetch)
      .mockResolvedValueOnce({
        ok: true,
        blob: async () => new Blob(["image"]),
      } as Response)
      .mockResolvedValueOnce({
        ok: true,
        blob: async () => new Blob(["image"]),
      } as Response);

    await downloadRunAsPdf({
      ...sampleHistoryItem,
      result: {
        ...sampleHistoryItem.result,
        explanatory_images: {
          png_image: "https://example.com/image.png",
          jpeg_image: "https://example.com/image.jpeg",
        },
      },
    });

    expect(docState.addPage).toHaveBeenCalled();
    expect(docState.addImage).toHaveBeenCalledTimes(2);
    expect(docState.save).toHaveBeenCalledWith(
      "inference_report_person-123_2026-04-10T15-20-30.000Z.pdf"
    );
  });

  it("handles missing predictions and unembeddable images", async () => {
    vi.mocked(fetch).mockResolvedValueOnce({
      ok: false,
      blob: async () => new Blob(["image"]),
    } as Response);

    await downloadRunAsPdf({
      ...sampleHistoryItem,
      createdAt: "",
      personIdInput: "",
      csvFileNames: [],
      imageFileNames: [],
      result: {
        ...sampleHistoryItem.result,
        person_id: "",
        model_predictions: [],
        explanatory_images: {
          image_without_embed: "https://example.com/missing.png",
        },
      },
    });

    expect(docState.text).toHaveBeenCalledWith(
      "No model predictions returned.",
      14,
      expect.any(Number)
    );
    expect(docState.save).toHaveBeenCalledWith("inference_report_unknown_.pdf");
  });

  it("falls back when file reading fails after a successful fetch", async () => {
    vi.stubGlobal("FileReader", FailingFileReader);
    vi.mocked(fetch).mockResolvedValueOnce({
      ok: true,
      blob: async () => new Blob(["image"]),
    } as Response);

    await downloadRunAsPdf({
      ...sampleHistoryItem,
      result: {
        ...sampleHistoryItem.result,
        explanatory_images: {
          fetches_but_reader_fails: "https://example.com/fail.png",
        },
      },
    });

    expect(docState.text).toHaveBeenCalledWith(
      "fetches_but_reader_fails",
      14,
      expect.any(Number)
    );
  });
});

