import { describe, expect, it, vi } from "vitest";
import {
  downloadRunAsJson,
  downloadRunSummaryReport,
} from "../../utils/runExports";
import { sampleHistoryItem } from "../support/testData";

describe("runExports", () => {
  it("downloads a json export with a sanitized filename", () => {
    const appendChildSpy = vi.spyOn(document.body, "appendChild");
    const originalCreateElement = document.createElement.bind(document);
    const link = originalCreateElement("a");
    const clickSpy = vi.spyOn(link, "click").mockImplementation(() => {});
    const removeSpy = vi.spyOn(link, "remove");

    vi.spyOn(document, "createElement").mockImplementation(((tagName: string) =>
      tagName === "a" ? link : originalCreateElement(tagName)) as typeof document.createElement);

    downloadRunAsJson(sampleHistoryItem);

    expect(appendChildSpy).toHaveBeenCalledTimes(1);
    expect(clickSpy).toHaveBeenCalledTimes(1);
    expect(removeSpy).toHaveBeenCalledTimes(1);
  });

  it("includes detailed run data in the json and text report payloads", async () => {
    class InspectableBlob {
      parts: unknown[];

      constructor(parts: unknown[]) {
        this.parts = parts;
      }
    }

    vi.stubGlobal("Blob", InspectableBlob);

    downloadRunAsJson(sampleHistoryItem);
    downloadRunSummaryReport(sampleHistoryItem);

    const jsonBlob = vi.mocked(URL.createObjectURL).mock.calls[0][0] as unknown as InspectableBlob;
    const textBlob = vi.mocked(URL.createObjectURL).mock.calls[1][0] as unknown as InspectableBlob;

    const jsonText = String(jsonBlob.parts[0]);
    const reportText = String(textBlob.parts[0]);

    expect(jsonText).toContain('"export_type": "saved_inference_run"');
    expect(jsonText).toContain('"person_id": "person-123"');
    expect(reportText).toContain("Model 1");
    expect(reportText).toContain("clinical.csv");
    expect(reportText).toContain("scan.png");
    expect(reportText).toContain("- bn_overlay_png");
  });

  it("downloads a text summary report with fallbacks", () => {
    const originalCreateElement = document.createElement.bind(document);
    const link = originalCreateElement("a");
    const createElementSpy = vi
      .spyOn(document, "createElement")
      .mockImplementation(((tagName: string) =>
        tagName === "a" ? link : originalCreateElement(tagName)) as typeof document.createElement);

    downloadRunSummaryReport({
      ...sampleHistoryItem,
      createdAt: "",
      personIdInput: "",
      csvFileNames: [],
      imageFileNames: [],
      result: {
        ...sampleHistoryItem.result,
        person_id: "",
        diagnosis: {
          alzheimers_yes_no: null,
          alzheimers_binary: null,
          source: null,
        },
        model_predictions: [],
        explanatory_images: {},
      },
    });

    expect(createElementSpy).toHaveBeenCalledWith("a");
  });
});

