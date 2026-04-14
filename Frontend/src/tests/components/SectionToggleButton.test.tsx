import { fireEvent, render, screen } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";
import SectionToggleButton from "../../components/SectionToggleButton";

describe("SectionToggleButton", () => {
  it("renders collapse and handles clicks when open", () => {
    const onClick = vi.fn();
    render(<SectionToggleButton isOpen onClick={onClick} />);

    fireEvent.click(screen.getByRole("button", { name: "Collapse" }));
    expect(onClick).toHaveBeenCalledTimes(1);
  });

  it("renders expand when closed", () => {
    render(<SectionToggleButton isOpen={false} onClick={() => {}} />);
    expect(screen.getByRole("button", { name: "Expand" })).toBeInTheDocument();
  });
});

