import { describe, expect, it } from "vitest";
import {
  clearRunHistory,
  deleteRunFromHistory,
  getRunHistory,
  saveRunToHistory,
} from "../../utils/historyStorage";
import { sampleHistoryItem } from "../support/testData";

describe("historyStorage", () => {
  it("returns an empty array when nothing is stored", () => {
    expect(getRunHistory()).toEqual([]);
  });

  it("returns an empty array for malformed data", () => {
    localStorage.setItem("alzheimers-inference-history", "{bad json");
    expect(getRunHistory()).toEqual([]);
  });

  it("returns an empty array when parsed storage is not an array", () => {
    localStorage.setItem(
      "alzheimers-inference-history",
      JSON.stringify({ id: "not-an-array" })
    );
    expect(getRunHistory()).toEqual([]);
  });

  it("saves, deletes, and clears history items", () => {
    saveRunToHistory(sampleHistoryItem);
    saveRunToHistory({ ...sampleHistoryItem, id: "run-2" });

    expect(getRunHistory().map((item) => item.id)).toEqual(["run-2", "run-1"]);

    deleteRunFromHistory("run-1");
    expect(getRunHistory().map((item) => item.id)).toEqual(["run-2"]);

    clearRunHistory();
    expect(getRunHistory()).toEqual([]);
  });
});

