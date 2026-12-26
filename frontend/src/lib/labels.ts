import type { PipelineStep } from "@/services/api";

export const MEMORY_MODES = [
  {
    id: "none" as const,
    title: "Full quality",
    hint: "Uses more memory, highest fidelity",
  },
  {
    id: "sq8" as const,
    title: "Compact",
    hint: "About 4× smaller",
  },
  {
    id: "bq" as const,
    title: "Tiny",
    hint: "About 32× smaller",
  },
];

export const SAMPLE_QUESTIONS = [
  "How do we find similar documents quickly?",
  "What happens if we save memory?",
  "How do computers stay in agreement during outages?",
];

export function memoryLabel(mode: string): string {
  if (mode === "sq8") return "Compact";
  if (mode === "bq") return "Tiny";
  return "Full quality";
}

export function libraryStatusLabel(status?: string | null, online?: boolean): string {
  if (online === false || status === "offline") return "Database offline";
  if (!status || status === "empty" || status === "uninitialized") return "No documents yet";
  if (status.toLowerCase() === "green") return "Ready";
  return status;
}

export const INGEST_STEPS: PipelineStep[] = [
  { id: "receive", title: "Receive documents", detail: "Collecting the text you provided.", status: "pending" },
  { id: "prepare", title: "Prepare the library", detail: "Make a clean place to store snippets.", status: "pending" },
  { id: "chunk", title: "Split into snippets", detail: "Break long text into overlapping pieces.", status: "pending" },
  { id: "embed", title: "Turn text into meaning", detail: "Convert each snippet into a fingerprint.", status: "pending" },
  { id: "store", title: "Save in the library", detail: "Write fingerprints so they can be searched.", status: "pending" },
  { id: "ready", title: "Ready to explore", detail: "Ask a question or run a speed test.", status: "pending" },
];

export const BENCH_STEPS: PipelineStep[] = [
  { id: "configure", title: "Apply your settings", detail: "Use the graph density and memory mode you chose.", status: "pending" },
  { id: "rebuild", title: "Rebuild the search map", detail: "Connect similar snippets so lookups stay fast.", status: "pending" },
  { id: "questions", title: "Prepare test questions", detail: "Turn sample questions into meaning.", status: "pending" },
  { id: "truth", title: "Find the exact answers", detail: "Carefully scan so we know the right matches.", status: "pending" },
  { id: "sweep", title: "Measure speed vs accuracy", detail: "Try several thoroughness levels.", status: "pending" },
  { id: "report", title: "Show the story", detail: "Charts and numbers you can explain in an interview.", status: "pending" },
];

export const SEARCH_STEPS: PipelineStep[] = [
  { id: "read", title: "Read your question", detail: "Capture the idea you typed.", status: "pending" },
  { id: "embed", title: "Turn it into meaning", detail: "Compare ideas, not just keywords.", status: "pending" },
  { id: "hunt", title: "Look through the library", detail: "Walk the search map for close neighbors.", status: "pending" },
  { id: "rank", title: "Rank the closest snippets", detail: "Show the best matches first.", status: "pending" },
];
