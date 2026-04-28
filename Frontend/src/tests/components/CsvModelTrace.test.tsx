import { fireEvent, render, screen } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";
import CsvModelTrace from "../../components/CsvModelTrace";

describe("CsvModelTrace", () => {
  it("renders the empty state", () => {
    render(
      <CsvModelTrace
        traces={[]}
        showCsvTraceSection
        onToggleSection={() => {}}
      />
    );

    expect(
      screen.getByText("No CSV-specific test results returned.")
    ).toBeInTheDocument();
  });

  it("hides content when collapsed", () => {
    render(
      <CsvModelTrace
        traces={[
          {
            input_csv: "https://example.com/uploads/clinical.csv",
            predictions: [],
          },
        ]}
        showCsvTraceSection={false}
        onToggleSection={() => {}}
      />
    );

    expect(screen.queryByText("clinical.csv")).not.toBeInTheDocument();
  });

  it("renders CSV cards and tabular prediction details", () => {
    const onToggleSection = vi.fn();

    render(
      <CsvModelTrace
        traces={[
          {
            input_csv: "https://example.com/uploads/clinical.csv",
            predictions: [
              {
                model_slug: "alzheimer_s_disease_dataset",
                model_name: "clinical_model.pkl",
                pred_label: 1,
                pred_class: "Positive",
                true_label: 1,
                confidence: 0.9123,
                correct: 1,
                alzheimers_yes_no: "yes",
              },
            ],
          },
        ]}
        showCsvTraceSection
        onToggleSection={onToggleSection}
      />
    );

    expect(screen.getByText("clinical.csv")).toBeInTheDocument();
    expect(screen.getByText("Clinical Risk Model")).toBeInTheDocument();
    expect(screen.getByText("Positive")).toBeInTheDocument();
    expect(screen.getByText("0.9123")).toBeInTheDocument();
    expect(screen.getByRole("link", { name: "Open CSV" })).toHaveAttribute(
      "href",
      "https://example.com/uploads/clinical.csv"
    );

    fireEvent.click(screen.getByRole("button", { name: "Collapse" }));
    expect(onToggleSection).toHaveBeenCalledTimes(1);
  });
});
