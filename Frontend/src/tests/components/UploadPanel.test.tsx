import { fireEvent, render, screen } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";
import UploadPanel from "../../components/UploadPanel";

describe("UploadPanel", () => {
  it("renders the collapsed state with a standalone error", () => {
    render(
      <UploadPanel
        personId=""
        csvFileNames={[]}
        imageFileNames={[]}
        imagePreviewItems={[]}
        loading={false}
        error="Top-level error"
        showUploadSection={false}
        imageConfirmationChecked={false}
        validationMessages={[]}
        onToggleSection={() => {}}
        onPersonIdChange={() => {}}
        onCsvChange={() => {}}
        onImageChange={() => {}}
        onSubmit={() => {}}
        onPreviewImage={() => {}}
        onImageConfirmationChange={() => {}}
      />
    );

    expect(screen.queryByRole("button", { name: /Upload and Run Inference/i })).not.toBeInTheDocument();
    expect(screen.getByText("Top-level error")).toBeInTheDocument();
  });

  it("renders files, validation states, and callback wiring", () => {
    const onToggleSection = vi.fn();
    const onPersonIdChange = vi.fn();
    const onCsvChange = vi.fn();
    const onImageChange = vi.fn();
    const onSubmit = vi.fn((event: React.FormEvent) => event.preventDefault());
    const onPreviewImage = vi.fn();
    const onImageConfirmationChange = vi.fn();

    render(
      <UploadPanel
        personId="abc"
        csvFileNames={["labs.csv"]}
        imageFileNames={["scan.png"]}
        imagePreviewItems={[
          {
            id: "1",
            name: "scan.png",
            type: "image/png",
            isPreviewable: true,
            url: "blob:scan",
            warnings: ["Review scan"],
          },
          {
            id: "2",
            name: "archive.zip",
            type: "application/zip",
            isPreviewable: false,
            url: "blob:zip",
            warnings: ["Zip looks unusual"],
          },
        ]}
        loading
        error=""
        showUploadSection
        imageConfirmationChecked
        validationMessages={[
          { level: "warning", message: "Warning only", fileName: "scan.png" },
          { level: "error", message: "Broken file", fileName: "scan.png" },
        ]}
        onToggleSection={onToggleSection}
        onPersonIdChange={onPersonIdChange}
        onCsvChange={onCsvChange}
        onImageChange={onImageChange}
        onSubmit={onSubmit}
        onPreviewImage={onPreviewImage}
        onImageConfirmationChange={onImageConfirmationChange}
      />
    );

    fireEvent.click(screen.getByRole("button", { name: "Collapse" }));
    fireEvent.change(screen.getByLabelText("Person ID"), {
      target: { value: "next-id" },
    });
    fireEvent.change(screen.getByLabelText("CSV Files"), {
      target: { files: [] },
    });
    fireEvent.change(screen.getByLabelText("Image Files"), {
      target: { files: [] },
    });
    fireEvent.click(screen.getByAltText("scan.png"));
    fireEvent.click(screen.getByLabelText(/I confirm that the uploaded images/i));
    fireEvent.submit(screen.getByRole("button", { name: "Analyzing..." }).closest("form")!);

    expect(screen.getByText(/Broken file/)).toBeInTheDocument();
    expect(screen.getByText("Preview not available")).toBeInTheDocument();
    expect(screen.getAllByText("Warning")).toHaveLength(2);
    expect(screen.getByRole("button", { name: "Analyzing..." })).toBeDisabled();
    expect(onToggleSection).toHaveBeenCalledTimes(1);
    expect(onPersonIdChange).toHaveBeenCalledWith("next-id");
    expect(onCsvChange).toHaveBeenCalledTimes(1);
    expect(onImageChange).toHaveBeenCalledTimes(1);
    expect(onPreviewImage).toHaveBeenCalledWith(
      "scan.png",
      "blob:scan",
      ["Review scan"]
    );
    expect(onImageConfirmationChange).toHaveBeenCalledWith(false);
    expect(onSubmit).toHaveBeenCalledTimes(1);
  });

  it("renders an enabled submit button when there are no validation errors", () => {
    render(
      <UploadPanel
        personId=""
        csvFileNames={[]}
        imageFileNames={[]}
        imagePreviewItems={[]}
        loading={false}
        error=""
        showUploadSection
        imageConfirmationChecked={false}
        validationMessages={[{ level: "warning", message: "Heads up" }]}
        onToggleSection={() => {}}
        onPersonIdChange={() => {}}
        onCsvChange={() => {}}
        onImageChange={() => {}}
        onSubmit={() => {}}
        onPreviewImage={() => {}}
        onImageConfirmationChange={() => {}}
      />
    );

    expect(
      screen.getByRole("button", { name: "Upload and Run Inference" })
    ).toBeEnabled();
  });
});

