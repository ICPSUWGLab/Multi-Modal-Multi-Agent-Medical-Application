import { fireEvent, render, screen } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";
import ImageModelTrace from "../../components/ImageModelTrace";

describe("ImageModelTrace", () => {
  it("renders the empty state", () => {
    render(
      <ImageModelTrace
        traces={[]}
        showImageTraceSection
        onToggleSection={() => {}}
        onPreviewImage={() => {}}
      />
    );

    expect(
      screen.getByText("No image-specific test results returned.")
    ).toBeInTheDocument();
  });

  it("hides content when collapsed", () => {
    render(
      <ImageModelTrace
        traces={[
          {
            input_image: "https://example.com/uploads/scan.png",
            predictions: [],
          },
        ]}
        showImageTraceSection={false}
        onToggleSection={() => {}}
        onPreviewImage={() => {}}
      />
    );

    expect(screen.queryByText("scan.png")).not.toBeInTheDocument();
  });

  it("renders image cards and prediction details", () => {
    const onToggleSection = vi.fn();
    const onPreviewImage = vi.fn();

    render(
      <ImageModelTrace
        traces={[
          {
            input_image: "https://example.com/uploads/scan.png",
            predictions: [
              {
                model_slug: "alzheimer_mri_4_classes_dataset",
                model_name: "mri_model.pt",
                pred_label: 1,
                pred_class: "MildDemented",
                confidence: 0.8123,
                alzheimers_yes_no: "yes",
              },
            ],
          },
        ]}
        showImageTraceSection
        onToggleSection={onToggleSection}
        onPreviewImage={onPreviewImage}
      />
    );

    expect(screen.getByText("scan.png")).toBeInTheDocument();
    expect(screen.getByText("MRI Classification Model")).toBeInTheDocument();
    expect(screen.getByText("MildDemented")).toBeInTheDocument();
    expect(screen.getByText("0.8123")).toBeInTheDocument();

    fireEvent.click(screen.getByRole("button", { name: "Collapse" }));
    expect(onToggleSection).toHaveBeenCalledTimes(1);

    fireEvent.click(screen.getByRole("button", { name: "scan.png" }));
    expect(onPreviewImage).toHaveBeenCalledWith(
      "scan.png",
      "https://example.com/uploads/scan.png"
    );
  });
});
