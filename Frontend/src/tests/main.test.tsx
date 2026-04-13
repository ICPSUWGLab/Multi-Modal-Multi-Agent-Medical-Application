import { describe, expect, it, vi } from "vitest";

const renderMock = vi.fn();
const createRootMock = vi.fn(() => ({ render: renderMock }));

vi.mock("react-dom/client", () => ({
  default: {
    createRoot: createRootMock,
  },
  createRoot: createRootMock,
}));

vi.mock("react-router-dom", () => ({
  BrowserRouter: ({ children }: { children: React.ReactNode }) => (
    <div data-testid="browser-router">{children}</div>
  ),
}));

vi.mock("../App", () => ({
  default: () => <div data-testid="app-root">App</div>,
}));

describe("main", () => {
  it("mounts the app into the root element", async () => {
    document.body.innerHTML = '<div id="root"></div>';

    await import("../main");

    expect(createRootMock).toHaveBeenCalledWith(
      document.getElementById("root")
    );
    expect(renderMock).toHaveBeenCalledTimes(1);
  });
});

