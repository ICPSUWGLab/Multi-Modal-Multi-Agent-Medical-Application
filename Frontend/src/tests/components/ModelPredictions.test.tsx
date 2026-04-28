import { fireEvent, render, screen } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";
import ModelPredictions from "../../components/ModelPredictions";

describe("ModelPredictions", () => {
  it("renders the empty state", () => {
    render(
      <ModelPredictions
        predictions={[]}
        showPredictionsSection
        onToggleSection={() => {}}
      />
    );

    expect(screen.getByText("No model predictions returned.")).toBeInTheDocument();
  });

  it("hides predictions when collapsed", () => {
    render(
      <ModelPredictions
        predictions={[
          {
            model_slug: "slug-only-model",
            pred_label: "Positive",
          },
        ]}
        showPredictionsSection={false}
        onToggleSection={() => {}}
      />
    );

    expect(screen.queryByText("slug-only-model")).not.toBeInTheDocument();
  });

  it("renders model cards and toggles the section", () => {
    const onToggleSection = vi.fn();

    render(
      <ModelPredictions
        predictions={[
          {
            model_slug: "alzheimer_mri_4_classes_dataset",
            model_name: "MRI Model.pkl",
            model_type: "image",
            pred_label: "Positive",
            confidence: 0.9,
            alzheimers_yes_no: "Yes",
          },
          {
            model_slug: "alzheimer_mri_4_classes_dataset",
            model_name: "MRI Model.pkl",
            model_type: "image",
            pred_label: "Less confident duplicate",
            confidence: 0.4,
            alzheimers_yes_no: "Yes",
            input_path: "https://example.com/uploads/scan-2.png",
          },
          {
            model_name: "FallbackModel",
            pred_label: null,
            confidence: null,
          },
        ]}
        showPredictionsSection
        onToggleSection={onToggleSection}
      />
    );

    expect(screen.getByText("MRI Classification Model")).toBeInTheDocument();
    expect(screen.getByText("Positive")).toBeInTheDocument();
    expect(
      screen.queryByText("Less confident duplicate")
    ).not.toBeInTheDocument();
    expect(screen.getAllByText("FallbackModel")).toHaveLength(2);
    expect(screen.getAllByText("Unavailable")).toHaveLength(3);
    expect(screen.getByText("Unknown")).toBeInTheDocument();

    fireEvent.click(screen.getByRole("button", { name: "Collapse" }));
    expect(onToggleSection).toHaveBeenCalledTimes(1);
  });
});

