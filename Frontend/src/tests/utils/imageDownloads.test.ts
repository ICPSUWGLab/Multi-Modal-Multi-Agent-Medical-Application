import { describe, expect, it, vi } from "vitest";
import { downloadAllImages, downloadImage } from "../../utils/imageDownloads";

describe("imageDownloads", () => {
  it("downloads a single image", async () => {
    const appendChildSpy = vi.spyOn(document.body, "appendChild");
    const originalCreateElement = document.createElement.bind(document);
    const link = originalCreateElement("a");
    const clickSpy = vi.spyOn(link, "click").mockImplementation(() => {});
    const removeSpy = vi.spyOn(link, "remove");

    vi.spyOn(document, "createElement").mockImplementation(((tagName: string) =>
      tagName === "a" ? link : originalCreateElement(tagName)) as typeof document.createElement);

    vi.mocked(fetch).mockResolvedValueOnce({
      blob: async () => new Blob(["image"]),
    } as Response);

    await downloadImage("https://example.com/image.png", "image.png");

    expect(appendChildSpy).toHaveBeenCalledTimes(1);
    expect(clickSpy).toHaveBeenCalledTimes(1);
    expect(removeSpy).toHaveBeenCalledTimes(1);
    expect(URL.revokeObjectURL).toHaveBeenCalledWith("blob:mock-url");
  });

  it("reports errors from failed image downloads", async () => {
    const onError = vi.fn();
    vi.mocked(fetch).mockRejectedValueOnce(new Error("network"));

    await downloadImage("https://example.com/image.png", "broken.png", onError);

    expect(onError).toHaveBeenCalledWith("Failed to download broken.png");
  });

  it("downloads all images sequentially", async () => {
    vi.mocked(fetch)
      .mockResolvedValueOnce({ blob: async () => new Blob(["one"]) } as Response)
      .mockResolvedValueOnce({ blob: async () => new Blob(["two"]) } as Response);

    await downloadAllImages({
      first: "https://example.com/1.png",
      second: "https://example.com/2.png",
    });

    expect(fetch).toHaveBeenNthCalledWith(1, "https://example.com/1.png");
    expect(fetch).toHaveBeenNthCalledWith(2, "https://example.com/2.png");
  });
});

