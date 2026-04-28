import { jsPDF } from "jspdf";
import type { RunHistoryItem } from "../types/history";

function sanitizeFilePart(value: string): string {
  return value.replace(/[^\w.-]+/g, "_");
}

function formatConfidence(value: number | null | undefined): string {
  return typeof value === "number" ? value.toFixed(4) : "Unavailable";
}

function getImageFormatFromUrl(url: string): "PNG" | "JPEG" {
  const lower = url.toLowerCase();
  if (
    lower.endsWith(".jpg") ||
    lower.endsWith(".jpeg") ||
    lower.includes("jpeg")
  ) {
    return "JPEG";
  }
  return "PNG";
}

async function fetchImageAsDataUrl(url: string): Promise<string | null> {
  try {
    const response = await fetch(url);
    if (!response.ok) return null;

    const blob = await response.blob();

    return await new Promise((resolve, reject) => {
      const reader = new FileReader();
      reader.onloadend = () => {
        resolve(typeof reader.result === "string" ? reader.result : null);
      };
      reader.onerror = () => reject(new Error("Failed to read image blob."));
      reader.readAsDataURL(blob);
    });
  } catch {
    return null;
  }
}

function addWrappedText(
  doc: jsPDF,
  text: string,
  x: number,
  y: number,
  maxWidth: number,
  lineHeight = 6
): number {
  const lines = doc.splitTextToSize(text, maxWidth);
  doc.text(lines, x, y);
  return y + lines.length * lineHeight;
}

function ensurePageSpace(
  doc: jsPDF,
  currentY: number,
  neededHeight: number,
  margin = 14
): number {
  const pageHeight = doc.internal.pageSize.getHeight();
  if (currentY + neededHeight > pageHeight - margin) {
    doc.addPage();
    return margin;
  }
  return currentY;
}

export async function downloadRunAsPdf(item: RunHistoryItem): Promise<void> {
  const doc = new jsPDF({
    orientation: "p",
    unit: "mm",
    format: "a4",
  });

  const pageWidth = doc.internal.pageSize.getWidth();
  const margin = 14;
  const contentWidth = pageWidth - margin * 2;

  let y = margin;

  doc.setFont("helvetica", "bold");
  doc.setFontSize(18);
  doc.text("Alzheimer's Inference Report", margin, y);
  y += 10;

  doc.setFont("helvetica", "normal");
  doc.setFontSize(10);
  doc.text(`Generated: ${new Date().toLocaleString()}`, margin, y);
  y += 6;
  doc.text(`Saved Run Timestamp: ${new Date(item.createdAt).toLocaleString()}`, margin, y);
  y += 10;

  doc.setFont("helvetica", "bold");
  doc.setFontSize(13);
  doc.text("Diagnosis Summary", margin, y);
  y += 7;

  doc.setFont("helvetica", "normal");
  doc.setFontSize(11);
  doc.text(`Entered Person ID: ${item.personIdInput || "Not provided"}`, margin, y);
  y += 6;
  doc.text(`Resolved Person ID: ${item.result.person_id}`, margin, y);
  y += 6;
  doc.text(
    `Alzheimer's Yes/No: ${item.result.diagnosis.alzheimers_yes_no ?? "Unavailable"}`,
    margin,
    y
  );
  y += 6;
  doc.text(
    `Alzheimer's Binary: ${item.result.diagnosis.alzheimers_binary ?? "Unavailable"}`,
    margin,
    y
  );
  y += 6;
  y = addWrappedText(
    doc,
    `Diagnosis Source: ${item.result.diagnosis.source ?? "Unavailable"}`,
    margin,
    y,
    contentWidth
  );
  y += 4;

  y = ensurePageSpace(doc, y, 30, margin);

  doc.setFont("helvetica", "bold");
  doc.setFontSize(13);
  doc.text("Uploaded Input Files", margin, y);
  y += 7;

  doc.setFont("helvetica", "normal");
  doc.setFontSize(11);
  doc.text("CSV Files:", margin, y);
  y += 6;
  if (item.csvFileNames.length === 0) {
    doc.text("- None", margin + 4, y);
    y += 6;
  } else {
    for (const name of item.csvFileNames) {
      y = ensurePageSpace(doc, y, 8, margin);
      y = addWrappedText(doc, `- ${name}`, margin + 4, y, contentWidth - 4);
    }
  }

  y += 2;
  doc.text("Image Files:", margin, y);
  y += 6;
  if (item.imageFileNames.length === 0) {
    doc.text("- None", margin + 4, y);
    y += 6;
  } else {
    for (const name of item.imageFileNames) {
      y = ensurePageSpace(doc, y, 8, margin);
      y = addWrappedText(doc, `- ${name}`, margin + 4, y, contentWidth - 4);
    }
  }

  y += 4;
  y = ensurePageSpace(doc, y, 30, margin);

  doc.setFont("helvetica", "bold");
  doc.setFontSize(13);
  doc.text("Model Predictions", margin, y);
  y += 8;

  if (item.result.model_predictions.length === 0) {
    doc.setFont("helvetica", "normal");
    doc.setFontSize(11);
    doc.text("No model predictions returned.", margin, y);
    y += 6;
  } else {
    for (const [index, pred] of item.result.model_predictions.entries()) {
      y = ensurePageSpace(doc, y, 34, margin);

      doc.setFont("helvetica", "bold");
      doc.setFontSize(11);
      doc.text(`Model ${index + 1}`, margin, y);
      y += 6;

      doc.setFont("helvetica", "normal");
      doc.setFontSize(10);
      y = addWrappedText(
        doc,
        `Name: ${pred.model_name ?? pred.model_slug ?? "Unknown model"}`,
        margin + 4,
        y,
        contentWidth - 4
      );
      y = addWrappedText(
        doc,
        `Slug: ${pred.model_slug ?? "Unavailable"}`,
        margin + 4,
        y,
        contentWidth - 4
      );
      doc.text(`Type: ${pred.model_type ?? "Unavailable"}`, margin + 4, y);
      y += 5;
      doc.text(
        `Predicted Label: ${String(pred.pred_label ?? "Unavailable")}`,
        margin + 4,
        y
      );
      y += 5;
      doc.text(
        `Confidence: ${formatConfidence(pred.confidence)}`,
        margin + 4,
        y
      );
      y += 5;
      doc.text(
        `Alzheimer's Yes/No: ${pred.alzheimers_yes_no ?? "Unavailable"}`,
        margin + 4,
        y
      );
      y += 8;
    }
  }

  y = ensurePageSpace(doc, y, 30, margin);

  doc.setFont("helvetica", "bold");
  doc.setFontSize(13);
  doc.text("CSV Test Results", margin, y);
  y += 8;

  const csvModelTrace = item.result.csv_model_trace ?? [];
  if (csvModelTrace.length === 0) {
    doc.setFont("helvetica", "normal");
    doc.setFontSize(11);
    doc.text("No CSV-specific test results returned.", margin, y);
    y += 6;
  } else {
    for (const [index, trace] of csvModelTrace.entries()) {
      y = ensurePageSpace(doc, y, 24, margin);

      doc.setFont("helvetica", "bold");
      doc.setFontSize(11);
      y = addWrappedText(
        doc,
        `CSV ${index + 1}: ${trace.input_csv}`,
        margin,
        y,
        contentWidth
      );

      doc.setFont("helvetica", "normal");
      doc.setFontSize(10);

      if (trace.predictions.length === 0) {
        doc.text("No predictions returned.", margin + 4, y);
        y += 6;
      } else {
        for (const pred of trace.predictions) {
          y = ensurePageSpace(doc, y, 20, margin);
          y = addWrappedText(
            doc,
            `Model: ${pred.model_name ?? pred.model_slug ?? "Unknown model"}`,
            margin + 4,
            y,
            contentWidth - 4
          );
          doc.text(
            `Predicted Label: ${String(pred.pred_label ?? "Unavailable")}`,
            margin + 4,
            y
          );
          y += 5;
          doc.text(
            `Predicted Class: ${pred.pred_class ?? "Unavailable"}`,
            margin + 4,
            y
          );
          y += 5;
          doc.text(
            `True Label: ${String(pred.true_label ?? "Unavailable")}`,
            margin + 4,
            y
          );
          y += 5;
          doc.text(
            `Confidence: ${formatConfidence(pred.confidence)}`,
            margin + 4,
            y
          );
          y += 7;
        }
      }
    }
  }

  y = ensurePageSpace(doc, y, 30, margin);

  doc.setFont("helvetica", "bold");
  doc.setFontSize(13);
  doc.text("Image Test Results", margin, y);
  y += 8;

  const imageModelTrace = item.result.image_model_trace ?? [];
  if (imageModelTrace.length === 0) {
    doc.setFont("helvetica", "normal");
    doc.setFontSize(11);
    doc.text("No image-specific test results returned.", margin, y);
    y += 6;
  } else {
    for (const [index, trace] of imageModelTrace.entries()) {
      y = ensurePageSpace(doc, y, 24, margin);

      doc.setFont("helvetica", "bold");
      doc.setFontSize(11);
      y = addWrappedText(
        doc,
        `Image ${index + 1}: ${trace.input_image}`,
        margin,
        y,
        contentWidth
      );

      doc.setFont("helvetica", "normal");
      doc.setFontSize(10);

      if (trace.predictions.length === 0) {
        doc.text("No predictions returned.", margin + 4, y);
        y += 6;
      } else {
        for (const pred of trace.predictions) {
          y = ensurePageSpace(doc, y, 16, margin);
          y = addWrappedText(
            doc,
            `Model: ${pred.model_name ?? pred.model_slug ?? "Unknown model"}`,
            margin + 4,
            y,
            contentWidth - 4
          );
          doc.text(
            `Label: ${String(pred.pred_label ?? "Unavailable")}`,
            margin + 4,
            y
          );
          y += 5;
          doc.text(
            `Class: ${pred.pred_class ?? "Unavailable"}`,
            margin + 4,
            y
          );
          y += 5;
          doc.text(
            `Confidence: ${formatConfidence(pred.confidence)}`,
            margin + 4,
            y
          );
          y += 7;
        }
      }
    }
  }

  const imageEntries = Object.entries(item.result.explanatory_images);

  if (imageEntries.length > 0) {
    doc.addPage();
    y = margin;

    doc.setFont("helvetica", "bold");
    doc.setFontSize(13);
    doc.text("Explanatory Images", margin, y);
    y += 8;

    for (const [key, url] of imageEntries) {
      const dataUrl = await fetchImageAsDataUrl(url);

      y = ensurePageSpace(doc, y, 20, margin);

      doc.setFont("helvetica", "bold");
      doc.setFontSize(11);
      doc.text(key, margin, y);
      y += 6;

      if (!dataUrl) {
        doc.setFont("helvetica", "normal");
        doc.setFontSize(10);
        y = addWrappedText(
          doc,
          "Image could not be embedded in the PDF, but it was included in the saved run.",
          margin,
          y,
          contentWidth
        );
        y = addWrappedText(doc, `URL: ${url}`, margin, y + 2, contentWidth);
        y += 6;
        continue;
      }

      const imgProps = doc.getImageProperties(dataUrl);
      const maxWidth = contentWidth;
      const maxHeight = 90;

      let renderWidth = maxWidth;
      let renderHeight = (imgProps.height * renderWidth) / imgProps.width;

      if (renderHeight > maxHeight) {
        renderHeight = maxHeight;
        renderWidth = (imgProps.width * renderHeight) / imgProps.height;
      }

      y = ensurePageSpace(doc, y, renderHeight + 8, margin);

      doc.addImage(
        dataUrl,
        getImageFormatFromUrl(url),
        margin,
        y,
        renderWidth,
        renderHeight
      );

      y += renderHeight + 8;
    }
  }

  const createdAt = item.createdAt ?? new Date().toISOString();
  const safeDate = sanitizeFilePart(createdAt.replace(/[:]/g, "-"));
  const safePersonId = sanitizeFilePart(
    item.result.person_id || item.personIdInput || "unknown"
  );

  doc.save(`inference_report_${safePersonId}_${safeDate}.pdf`);
}
