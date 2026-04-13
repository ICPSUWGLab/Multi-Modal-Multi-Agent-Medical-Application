import { fireEvent, render, screen } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";
import UploadedInputsSummary from "../../components/UploadedInputsSummary";

describe("UploadedInputsSummary", () => {
  it("renders the empty state when no files were uploaded", () => {
    render(
      <UploadedInputsSummary
        csvFileNames={[]}
        uploadedImages={[]}
        onPreviewImage={() => {}}
      />
    );

    expect(screen.getByText(/No uploaded file summary is available/)).toBeInTheDocument();
  });

  it("renders uploaded csv and image summaries", () => {
    const onPreviewImage = vi.fn();

    render(
      <UploadedInputsSummary
        csvFileNames={["labs.csv"]}
        uploadedImages={[
          {
            name: "scan.png",
            previewUrl: "blob:scan",
            warnings: ["Review this scan"],
          },
          {
            name: "archive.zip",
          },
        ]}
        onPreviewImage={onPreviewImage}
      />
    );

    fireEvent.click(screen.getByAltText("scan.png"));

    expect(screen.getByText("labs.csv")).toBeInTheDocument();
    expect(screen.getByText("Warning")).toBeInTheDocument();
    expect(screen.getByText("Preview not available")).toBeInTheDocument();
    expect(onPreviewImage).toHaveBeenCalledWith(
      "scan.png",
      "blob:scan",
      ["Review this scan"]
    );
  });

  it("renders per-section empty states when only one input type exists", () => {
    render(
      <>
        <UploadedInputsSummary
          csvFileNames={[]}
          uploadedImages={[{ name: "scan.png", previewUrl: "blob:scan" }]}
          onPreviewImage={() => {}}
        />
        <UploadedInputsSummary
          csvFileNames={["labs.csv"]}
          uploadedImages={[]}
          onPreviewImage={() => {}}
        />
      </>
    );

    expect(screen.getByText("No CSV files were included.")).toBeInTheDocument();
    expect(screen.getByText("No image files were included.")).toBeInTheDocument();
  });
});

