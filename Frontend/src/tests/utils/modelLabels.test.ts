import { describe, expect, it } from "vitest";
import { getModelPresentation } from "../../utils/modelLabels";

describe("modelLabels", () => {
  it("returns known presentation details from the slug", () => {
    expect(getModelPresentation("alzheimer_mri_4_classes_dataset")).toEqual({
      label: "MRI Classification Model",
      description:
        "Analyzes uploaded brain scan images using a multiclass MRI model.",
    });
  });

  it("returns known presentation details from a normalized model name", () => {
    expect(
      getModelPresentation(undefined, "alzheimer_s_disease_dataset.pkl")
    ).toEqual({
      label: "Clinical Risk Model",
      description:
        "Evaluates structured clinical and health-related factors from tabular input.",
    });
  });

  it("falls back to the supplied name or slug", () => {
    expect(getModelPresentation(undefined, "Custom Model")).toEqual({
      label: "Custom Model",
      description: "Model output returned by the backend.",
    });
    expect(getModelPresentation("custom-slug")).toEqual({
      label: "custom-slug",
      description: "Model output returned by the backend.",
    });
    expect(getModelPresentation()).toEqual({
      label: "Unknown Model",
      description: "Model output returned by the backend.",
    });
  });
});

