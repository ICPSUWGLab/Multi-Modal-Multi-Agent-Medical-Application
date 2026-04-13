import { beforeEach, describe, expect, it, vi } from "vitest";
import {
  buildSuspiciousResultWarnings,
  validateUploadedImages,
} from "../../utils/imageValidation";

const imageStates: Array<{ width?: number; height?: number; fail?: boolean }> =
  [];

class MockImage {
  onload: null | (() => void) = null;
  onerror: null | (() => void) = null;
  naturalWidth = 0;
  naturalHeight = 0;

  set src(_value: string) {
    const state = imageStates.shift() ?? {};
    if (state.fail) {
      queueMicrotask(() => this.onerror?.());
      return;
    }

    this.naturalWidth = state.width ?? 256;
    this.naturalHeight = state.height ?? 256;
    queueMicrotask(() => this.onload?.());
  }
}

function createFile(name: string, type: string, size = 10): File {
  return new File([new Uint8Array(size)], name, { type });
}

describe("imageValidation", () => {
  beforeEach(() => {
    vi.stubGlobal("Image", MockImage);
    imageStates.length = 0;
  });

  it("validates supported images and tracks previewable counts", async () => {
    imageStates.push({ width: 256, height: 256 });

    const result = await validateUploadedImages([
      createFile("scan.png", "image/png"),
    ]);

    expect(result).toEqual({
      issues: [],
      previewableCount: 1,
      suspiciousCount: 0,
    });
  });

  it("flags unsupported extensions and empty zip files", async () => {
    const result = await validateUploadedImages([
      createFile("notes.txt", "image/png"),
      createFile("archive.zip", "application/zip", 0),
    ]);

    expect(result.issues).toEqual([
      {
        level: "error",
        fileName: "notes.txt",
        message: "Unsupported file extension.",
      },
      {
        level: "error",
        fileName: "archive.zip",
        message: "ZIP file is empty.",
      },
    ]);
  });

  it("flags zip files whose extensions are not allowed", async () => {
    const result = await validateUploadedImages([
      createFile("archive.rar", "application/zip", 50),
    ]);

    expect(result.issues).toEqual([
      {
        level: "error",
        fileName: "archive.rar",
        message: "ZIP file extension is not allowed.",
      },
    ]);
  });

  it("flags empty files, oversized files, small resolutions, and odd aspect ratios", async () => {
    imageStates.push(
      { width: 256, height: 256 },
      { width: 32, height: 32 },
      { width: 2000, height: 200 }
    );

    const result = await validateUploadedImages([
      createFile("empty.png", "image/png", 0),
      createFile("large.png", "image/png", 26 * 1024 * 1024),
      createFile("small.png", "image/png"),
      createFile("wide.png", "image/png"),
    ]);

    expect(result.issues.some((issue) => issue.message === "File is empty.")).toBe(true);
    expect(
      result.issues.some((issue) => issue.message.includes("unusually large"))
    ).toBe(true);
    expect(
      result.issues.some((issue) =>
        issue.message.includes("Image resolution is very small")
      )
    ).toBe(true);
    expect(
      result.issues.some((issue) => issue.message.includes("aspect ratio"))
    ).toBe(true);
    expect(result.suspiciousCount).toBeGreaterThan(0);
  });

  it("flags unreadable image files and oversized zip files", async () => {
    imageStates.push({ fail: true });

    const result = await validateUploadedImages([
      createFile("broken.png", "image/png"),
      createFile("archive.zip", "application/zip", 26 * 1024 * 1024),
    ]);

    expect(result.issues).toEqual([
      {
        level: "error",
        fileName: "broken.png",
        message: "The browser could not read this as a valid image.",
      },
      {
        level: "warning",
        fileName: "archive.zip",
        message:
          "ZIP file is unusually large. Please confirm it contains the intended scan images.",
      },
    ]);
  });

  it("builds suspicious result warnings for each warning condition", () => {
    const warnings = buildSuspiciousResultWarnings({
      modelPredictionCount: 0,
      explanatoryImageCount: 0,
      diagnosisSource: "bn_inference.pred_state",
      predictions: [
        {
          model_type: "image",
          confidence: 0.2,
          alzheimers_yes_no: "",
          pred_label: "Unknown",
        },
      ],
    });

    expect(warnings).toHaveLength(5);
  });

  it("returns no suspicious warnings when nothing is concerning", () => {
    expect(
      buildSuspiciousResultWarnings({
        modelPredictionCount: 1,
        explanatoryImageCount: 1,
        diagnosisSource: "ensemble",
        predictions: [{ model_type: "tabular", confidence: 0.9 }],
      })
    ).toEqual([]);
  });
});

