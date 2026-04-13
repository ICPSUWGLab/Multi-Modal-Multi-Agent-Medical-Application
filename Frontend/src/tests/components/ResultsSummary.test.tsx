import { render, screen } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import ResultsSummary from "../../components/ResultsSummary";
import { sampleApiResponse } from "../support/testData";

describe("ResultsSummary", () => {
  it("renders the idle state when there is no result", () => {
    render(<ResultsSummary result={null} loading={false} />);

    expect(screen.getByText("Idle")).toBeInTheDocument();
    expect(screen.getByText(/No results yet/i)).toBeInTheDocument();
  });

  it("renders the loading state", () => {
    render(<ResultsSummary result={null} loading />);

    expect(screen.getByText("Processing")).toBeInTheDocument();
    expect(screen.getByText(/Running inference pipeline/i)).toBeInTheDocument();
  });

  it("renders a completed result with warnings", () => {
    render(
      <ResultsSummary
        result={sampleApiResponse}
        loading={false}
        resultWarnings={["Check uploaded inputs"]}
      />
    );

    expect(screen.getByText("Ready")).toBeInTheDocument();
    expect(screen.getByText("person-123")).toBeInTheDocument();
    expect(screen.getByText("Check uploaded inputs")).toBeInTheDocument();
  });

  it("renders unavailable fallback values when diagnosis fields are missing", () => {
    render(
      <ResultsSummary
        result={{
          ...sampleApiResponse,
          diagnosis: {
            alzheimers_yes_no: null,
            alzheimers_binary: null,
            source: null,
          },
        }}
        loading={false}
      />
    );

    expect(screen.getAllByText("Unavailable")).toHaveLength(3);
  });
});

