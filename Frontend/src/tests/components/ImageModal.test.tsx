import { fireEvent, render, screen } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";
import ImageModal from "../../components/ImageModal";

describe("ImageModal", () => {
  it("returns null when there is no selected image", () => {
    const { container } = render(
      <ImageModal selectedImage={null} onClose={() => {}} onDownload={() => {}} />
    );

    expect(container).toBeEmptyDOMElement();
  });

  it("renders warnings and download controls", () => {
    const onClose = vi.fn();
    const onDownload = vi.fn();

    render(
      <ImageModal
        selectedImage={{
          key: "scan-1",
          url: "https://example.com/scan.png",
          warnings: ["This image looks suspicious."],
        }}
        onClose={onClose}
        onDownload={onDownload}
      />
    );

    fireEvent.click(screen.getByRole("button", { name: "Download" }));
    fireEvent.click(screen.getByRole("button", { name: "Close" }));

    expect(screen.getByText("Suspicious upload warning")).toBeInTheDocument();
    expect(screen.getByText(/Please double-check/)).toBeInTheDocument();
    expect(onDownload).toHaveBeenCalledWith(
      "https://example.com/scan.png",
      "scan-1.png"
    );
    expect(onClose).toHaveBeenCalledTimes(1);
  });
});

