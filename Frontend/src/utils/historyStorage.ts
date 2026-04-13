import type { RunHistoryItem } from "../types/history";

const HISTORY_STORAGE_KEY = "alzheimers-inference-history";

export function getRunHistory(): RunHistoryItem[] {
  try {
    const raw = localStorage.getItem(HISTORY_STORAGE_KEY);
    if (!raw) return [];

    const parsed = JSON.parse(raw);
    return Array.isArray(parsed) ? parsed : [];
  } catch {
    return [];
  }
}

export function saveRunToHistory(item: RunHistoryItem): void {
  const existing = getRunHistory();
  const updated = [item, ...existing];
  localStorage.setItem(HISTORY_STORAGE_KEY, JSON.stringify(updated));
}

export function deleteRunFromHistory(id: string): void {
  const existing = getRunHistory();
  const updated = existing.filter((item) => item.id !== id);
  localStorage.setItem(HISTORY_STORAGE_KEY, JSON.stringify(updated));
}

export function clearRunHistory(): void {
  localStorage.removeItem(HISTORY_STORAGE_KEY);
}