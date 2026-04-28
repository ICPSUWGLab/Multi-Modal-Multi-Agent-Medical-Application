import type { RunHistoryItem } from "../types/history";

function downloadBlob(blob: Blob, fileName: string): void {
  const url = window.URL.createObjectURL(blob);

  const link = document.createElement("a");
  link.href = url;
  link.download = fileName;
  document.body.appendChild(link);
  link.click();
  link.remove();

  window.URL.revokeObjectURL(url);
}

function sanitizeFilePart(value: string): string {
  return value.replace(/[^\w.-]+/g, "_");
}

function formatConfidence(value: number | null | undefined): string {
  return typeof value === "number" ? value.toFixed(4) : "Unavailable";
}

function buildRunSummaryReport(item: RunHistoryItem): string {
  const lines: string[] = [];

  lines.push("ALZHEIMER'S INFERENCE SUMMARY REPORT");
  lines.push("=".repeat(44));
  lines.push("");

  lines.push("RUN INFORMATION");
  lines.push("-".repeat(16));
  lines.push(`Saved Run ID: ${item.id}`);
  lines.push(`Run Timestamp: ${new Date(item.createdAt).toLocaleString()}`);
  lines.push(`Entered Person ID: ${item.personIdInput || "Not provided"}`);
  lines.push(`Resolved Person ID: ${item.result.person_id}`);
  lines.push("");

  lines.push("DIAGNOSIS SUMMARY");
  lines.push("-".repeat(17));
  lines.push(
    `Alzheimer's Yes/No: ${
      item.result.diagnosis.alzheimers_yes_no ?? "Unavailable"
    }`
  );
  lines.push(
    `Alzheimer's Binary: ${
      item.result.diagnosis.alzheimers_binary ?? "Unavailable"
    }`
  );
  lines.push(`Diagnosis Source: ${item.result.diagnosis.source ?? "Unavailable"}`);
  lines.push("");

  lines.push("UPLOADED INPUT FILES");
  lines.push("-".repeat(20));
  lines.push("CSV Files:");
  if (item.csvFileNames.length === 0) {
    lines.push("  - None");
  } else {
    for (const name of item.csvFileNames) {
      lines.push(`  - ${name}`);
    }
  }

  lines.push("");
  lines.push("Image Files:");
  if (item.imageFileNames.length === 0) {
    lines.push("  - None");
  } else {
    for (const name of item.imageFileNames) {
      lines.push(`  - ${name}`);
    }
  }

  lines.push("");
  lines.push("MODEL PREDICTIONS");
  lines.push("-".repeat(17));
  if (item.result.model_predictions.length === 0) {
    lines.push("No model predictions returned.");
  } else {
    item.result.model_predictions.forEach((pred, index) => {
      lines.push(`Model ${index + 1}`);
      lines.push(`  Name: ${pred.model_name ?? pred.model_slug ?? "Unknown model"}`);
      lines.push(`  Slug: ${pred.model_slug ?? "Unavailable"}`);
      lines.push(`  Type: ${pred.model_type ?? "Unavailable"}`);
      lines.push(`  Predicted Label: ${String(pred.pred_label ?? "Unavailable")}`);
      lines.push(`  Confidence: ${formatConfidence(pred.confidence)}`);
      lines.push(
        `  Alzheimer's Yes/No: ${pred.alzheimers_yes_no ?? "Unavailable"}`
      );
      lines.push("");
    });
  }

  lines.push("CSV TEST RESULTS");
  lines.push("-".repeat(16));
  const csvModelTrace = item.result.csv_model_trace ?? [];
  if (csvModelTrace.length === 0) {
    lines.push("No CSV-specific test results returned.");
  } else {
    csvModelTrace.forEach((trace, index) => {
      lines.push(`CSV ${index + 1}: ${trace.input_csv}`);
      if (trace.predictions.length === 0) {
        lines.push("  - No predictions returned.");
      } else {
        trace.predictions.forEach((pred) => {
          lines.push(
            `  - ${pred.model_name ?? pred.model_slug ?? "Unknown model"} | ` +
              `Label: ${String(pred.pred_label ?? "Unavailable")} | ` +
              `Class: ${pred.pred_class ?? "Unavailable"} | ` +
              `True: ${String(pred.true_label ?? "Unavailable")} | ` +
              `Confidence: ${formatConfidence(pred.confidence)}`
          );
        });
      }
      lines.push("");
    });
  }

  lines.push("IMAGE TEST RESULTS");
  lines.push("-".repeat(18));
  const imageModelTrace = item.result.image_model_trace ?? [];
  if (imageModelTrace.length === 0) {
    lines.push("No image-specific test results returned.");
  } else {
    imageModelTrace.forEach((trace, index) => {
      lines.push(`Image ${index + 1}: ${trace.input_image}`);
      if (trace.predictions.length === 0) {
        lines.push("  - No predictions returned.");
      } else {
        trace.predictions.forEach((pred) => {
          lines.push(
            `  - ${pred.model_name ?? pred.model_slug ?? "Unknown model"} | ` +
              `Label: ${String(pred.pred_label ?? "Unavailable")} | ` +
              `Class: ${pred.pred_class ?? "Unavailable"} | ` +
              `Confidence: ${formatConfidence(pred.confidence)}`
          );
        });
      }
      lines.push("");
    });
  }

  lines.push("EXPLANATORY IMAGES");
  lines.push("-".repeat(18));
  const imageEntries = Object.entries(item.result.explanatory_images);
  if (imageEntries.length === 0) {
    lines.push("No explanatory images returned.");
  } else {
    imageEntries.forEach(([key, url]) => {
      lines.push(`- ${key}`);
      lines.push(`  URL: ${url}`);
    });
  }

  lines.push("");
  lines.push("END OF REPORT");

  return lines.join("\n");
}

export function downloadRunAsJson(item: RunHistoryItem): void {
  const createdAt = item.createdAt ?? new Date().toISOString();
  const safeDate = sanitizeFilePart(createdAt.replace(/[:]/g, "-"));
  const safePersonId = sanitizeFilePart(
    item.result.person_id || item.personIdInput || "unknown"
  );

  const payload = {
    exported_at: new Date().toISOString(),
    export_type: "saved_inference_run",
    run: item,
  };

  const blob = new Blob([JSON.stringify(payload, null, 2)], {
    type: "application/json",
  });

  const fileName = `inference_run_${safePersonId}_${safeDate}.json`;
  downloadBlob(blob, fileName);
}

export function downloadRunSummaryReport(item: RunHistoryItem): void {
  const createdAt = item.createdAt ?? new Date().toISOString();
  const safeDate = sanitizeFilePart(createdAt.replace(/[:]/g, "-"));
  const safePersonId = sanitizeFilePart(
    item.result.person_id || item.personIdInput || "unknown"
  );

  const reportText = buildRunSummaryReport(item);
  const blob = new Blob([reportText], { type: "text/plain;charset=utf-8" });

  const fileName = `inference_summary_${safePersonId}_${safeDate}.txt`;
  downloadBlob(blob, fileName);
}
