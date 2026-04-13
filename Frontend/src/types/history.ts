import type { ApiResponse } from "./api";

export type RunHistoryItem = {
  id: string;
  createdAt: string;
  personIdInput: string;
  csvFileNames: string[];
  imageFileNames: string[];
  result: ApiResponse;
};