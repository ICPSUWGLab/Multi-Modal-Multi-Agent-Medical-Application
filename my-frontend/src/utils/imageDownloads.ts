export async function downloadImage(
  url: string,
  filename: string,
  onError?: (message: string) => void
): Promise<void> {
  try {
    const response = await fetch(url);
    const blob = await response.blob();
    const blobUrl = window.URL.createObjectURL(blob);

    const link = document.createElement("a");
    link.href = blobUrl;
    link.download = filename;
    document.body.appendChild(link);
    link.click();
    link.remove();

    window.URL.revokeObjectURL(blobUrl);
  } catch {
    onError?.(`Failed to download ${filename}`);
  }
}

export async function downloadAllImages(
  images: Record<string, string>,
  onError?: (message: string) => void
): Promise<void> {
  const entries = Object.entries(images);
  for (const [key, url] of entries) {
    await downloadImage(url, `${key}.png`, onError);
  }
}