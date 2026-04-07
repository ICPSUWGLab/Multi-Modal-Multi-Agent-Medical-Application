export type ImageValidationIssue = {
  level: "error" | "warning";
  message: string;
  fileName?: string;
};

export type ImageValidationResult = {
  issues: ImageValidationIssue[];
  previewableCount: number;
  suspiciousCount: number;
};

const ALLOWED_IMAGE_EXTENSIONS = [
  ".jpg",
  ".jpeg",
  ".png",
  ".bmp",
  ".gif",
  ".tif",
  ".tiff",
  ".webp",
  ".zip",
];

const MAX_FILE_SIZE_BYTES = 25 * 1024 * 1024; // 25 MB
const MIN_REASONABLE_WIDTH = 96;
const MIN_REASONABLE_HEIGHT = 96;

function hasAllowedExtension(fileName: string): boolean {
  const lower = fileName.toLowerCase();
  return ALLOWED_IMAGE_EXTENSIONS.some((ext) => lower.endsWith(ext));
}

function isZipFile(file: File): boolean {
  return (
    file.name.toLowerCase().endsWith(".zip") ||
    file.type === "application/zip" ||
    file.type === "application/x-zip-compressed"
  );
}

function isImageLike(file: File): boolean {
  return file.type.startsWith("image/") || hasAllowedExtension(file.name);
}

function loadImageDimensions(file: File): Promise<{
  width: number;
  height: number;
}> {
  return new Promise((resolve, reject) => {
    const objectUrl = URL.createObjectURL(file);
    const img = new Image();

    img.onload = () => {
      const width = img.naturalWidth;
      const height = img.naturalHeight;
      URL.revokeObjectURL(objectUrl);
      resolve({ width, height });
    };

    img.onerror = () => {
      URL.revokeObjectURL(objectUrl);
      reject(new Error(`Failed to load image: ${file.name}`));
    };

    img.src = objectUrl;
  });
}

async function analyzeImageFile(file: File): Promise<ImageValidationIssue[]> {
  const issues: ImageValidationIssue[] = [];

  if (!hasAllowedExtension(file.name)) {
    issues.push({
      level: "error",
      fileName: file.name,
      message: "Unsupported file extension.",
    });
    return issues;
  }

  if (!isImageLike(file)) {
    issues.push({
      level: "error",
      fileName: file.name,
      message: "File does not appear to be an image.",
    });
    return issues;
  }

  if (file.size <= 0) {
    issues.push({
      level: "error",
      fileName: file.name,
      message: "File is empty.",
    });
    return issues;
  }

  if (file.size > MAX_FILE_SIZE_BYTES) {
    issues.push({
      level: "warning",
      fileName: file.name,
      message:
        "File is unusually large. Please confirm this is the intended scan.",
    });
  }

  try {
    const { width, height } = await loadImageDimensions(file);

    if (width < MIN_REASONABLE_WIDTH || height < MIN_REASONABLE_HEIGHT) {
      issues.push({
        level: "warning",
        fileName: file.name,
        message: `Image resolution is very small (${width}×${height}). This may not be a usable scan.`,
      });
    }

    const aspectRatio = width / height;
    if (aspectRatio > 3 || aspectRatio < 0.33) {
      issues.push({
        level: "warning",
        fileName: file.name,
        message:
          "Image aspect ratio looks unusual for a scan. Please double-check the upload.",
      });
    }
  } catch {
    issues.push({
      level: "error",
      fileName: file.name,
      message: "The browser could not read this as a valid image.",
    });
  }

  return issues;
}

export async function validateUploadedImages(
  files: File[]
): Promise<ImageValidationResult> {
  const issues: ImageValidationIssue[] = [];
  let previewableCount = 0;
  let suspiciousCount = 0;

  for (const file of files) {
    if (isZipFile(file)) {
      if (!hasAllowedExtension(file.name)) {
        issues.push({
          level: "error",
          fileName: file.name,
          message: "ZIP file extension is not allowed.",
        });
      } else if (file.size <= 0) {
        issues.push({
          level: "error",
          fileName: file.name,
          message: "ZIP file is empty.",
        });
      } else if (file.size > MAX_FILE_SIZE_BYTES) {
        issues.push({
          level: "warning",
          fileName: file.name,
          message:
            "ZIP file is unusually large. Please confirm it contains the intended scan images.",
        });
        suspiciousCount += 1;
      }
      continue;
    }

    if (isImageLike(file)) {
      previewableCount += 1;
    }

    const fileIssues = await analyzeImageFile(file);
    issues.push(...fileIssues);

    if (fileIssues.some((issue) => issue.level === "warning")) {
      suspiciousCount += 1;
    }
  }

  return {
    issues,
    previewableCount,
    suspiciousCount,
  };
}

export function buildSuspiciousResultWarnings(args: {
  modelPredictionCount: number;
  explanatoryImageCount: number;
  diagnosisSource: string | null | undefined;
  predictions: Array<{
    model_type?: string;
    confidence?: number | null;
    alzheimers_yes_no?: string;
    pred_label?: string | number | null;
  }>;
}): string[] {
  const warnings: string[] = [];

  const {
    modelPredictionCount,
    explanatoryImageCount,
    diagnosisSource,
    predictions,
  } = args;

  if (modelPredictionCount === 0) {
    warnings.push(
      "No model predictions were returned. Please double-check the uploaded files and try again."
    );
  }

  const lowConfidencePredictions = predictions.filter(
    (pred) => typeof pred.confidence === "number" && pred.confidence < 0.55
  );

  if (lowConfidencePredictions.length > 0) {
    warnings.push(
      "One or more predictions returned low confidence. Please review the uploaded inputs carefully."
    );
  }

  const imagePredictions = predictions.filter(
    (pred) => pred.model_type === "image"
  );

  const imagePredictionsWithoutYesNo = imagePredictions.filter(
    (pred) => !pred.alzheimers_yes_no
  );

  if (
    imagePredictions.length > 0 &&
    imagePredictionsWithoutYesNo.length === imagePredictions.length
  ) {
    warnings.push(
      "Image model outputs did not map cleanly to a yes/no interpretation. Please verify that the uploaded images are appropriate brain scans."
    );
  }

  if (diagnosisSource === "bn_inference.pred_state") {
    warnings.push(
      "The final diagnosis was derived from Bayesian Network fallback logic rather than a stronger tabular majority. Consider double-checking the uploaded data."
    );
  }

  if (explanatoryImageCount === 0) {
    warnings.push(
      "No explanatory images were returned. This may indicate incomplete or limited model output."
    );
  }

  return warnings;
}