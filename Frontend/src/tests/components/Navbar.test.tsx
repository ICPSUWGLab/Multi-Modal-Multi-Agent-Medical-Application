import { render, screen } from "@testing-library/react";
import { MemoryRouter } from "react-router-dom";
import { describe, expect, it } from "vitest";
import Navbar from "../../components/Navbar";

describe("Navbar", () => {
  it("marks the home link active on the home route", () => {
    render(
      <MemoryRouter initialEntries={["/"]}>
        <Navbar />
      </MemoryRouter>
    );

    expect(screen.getByRole("link", { name: "Home" })).toHaveClass(
      "bg-slate-900"
    );
    expect(screen.getByRole("link", { name: "History" })).toHaveClass(
      "text-slate-700"
    );
  });

  it("marks the history link active on the history route", () => {
    render(
      <MemoryRouter initialEntries={["/history"]}>
        <Navbar />
      </MemoryRouter>
    );

    expect(screen.getByRole("link", { name: "History" })).toHaveClass(
      "bg-slate-900"
    );
  });
});

