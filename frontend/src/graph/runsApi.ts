import type { GraphDocument } from "../types/graph";

export type RunRow = {
  run_id: string;
  group_id: string | null;
  origin: string;
  status: string;
  created_at: number;
  finished_at: number | null;
  trainer_node_id: string;
  trainer_title: string;
  final_loss: number | null;
  final_test_loss: number | null;
  steps_completed: number | null;
  duration_seconds: number | null;
  hyperparams: Record<string, unknown>;
};

async function readJson<T>(res: Response): Promise<T> {
  if (!res.ok) {
    const text = await res.text().catch(() => "");
    throw new Error(text || res.statusText);
  }
  return (await res.json()) as T;
}

export async function fetchRuns(
  params?: Record<string, string>,
): Promise<{ runs: RunRow[]; next_cursor: string | null }> {
  const qs = params ? `?${new URLSearchParams(params)}` : "";
  return readJson(await fetch(`/api/runs${qs}`, { cache: "no-store" }));
}

export async function fetchRunMetrics(
  runId: string,
): Promise<{ source: string; data: Record<string, number[]> }> {
  return readJson(await fetch(`/api/runs/${runId}/metrics`, { cache: "no-store" }));
}

export async function fetchRunRecord(
  runId: string,
): Promise<{ graph: GraphDocument } & Record<string, unknown>> {
  return readJson(await fetch(`/api/runs/${runId}`, { cache: "no-store" }));
}

export async function deleteRun(runId: string): Promise<void> {
  await readJson(await fetch(`/api/runs/${runId}`, { method: "DELETE" }));
}
