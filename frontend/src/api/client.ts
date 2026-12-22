export interface JobStatus {
  job_id: string;
  stage: string;
  pct: number;
  message: string;
  error?: string | null;
  filename?: string | null;
  n_clips: number;
}

export interface Clip {
  index: number;
  file: string;
  start: number;
  end: number;
  title: string;
  score: number;
  prelim_score: number;
  hook: string;
  reason: string;
  text: string;
  width: number;
  height: number;
}

export interface ProgressEvent {
  job_id: string;
  stage: string;
  pct: number;
  message: string;
}

export async function uploadVideo(file: File, fast: boolean): Promise<string> {
  const form = new FormData();
  form.append("file", file);
  form.append("fast", String(fast));
  const res = await fetch("/api/upload", { method: "POST", body: form });
  if (!res.ok) throw new Error((await res.json()).detail ?? "upload failed");
  const data = await res.json();
  return data.job_id as string;
}

export async function uploadUrl(url: string, fast: boolean): Promise<string> {
  const res = await fetch("/api/upload-url", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ url, fast }),
  });
  if (!res.ok) throw new Error((await res.json()).detail ?? "link failed");
  return (await res.json()).job_id as string;
}

export function subscribeProgress(
  jobId: string,
  onEvent: (e: ProgressEvent) => void,
  onDone: () => void
): () => void {
  const es = new EventSource(`/api/jobs/${jobId}/events`);
  es.onmessage = (msg) => {
    try {
      const e = JSON.parse(msg.data) as ProgressEvent;
      onEvent(e);
      if (e.stage === "done" || e.stage === "error") {
        es.close();
        onDone();
      }
    } catch {
      /* ignore keep-alives */
    }
  };
  es.addEventListener("end", () => {
    es.close();
    onDone();
  });
  es.onerror = () => {
    es.close();
    onDone();
  };
  return () => es.close();
}

export async function getStatus(jobId: string): Promise<JobStatus> {
  const res = await fetch(`/api/jobs/${jobId}`);
  if (!res.ok) throw new Error("status failed");
  return res.json();
}

export async function listClips(jobId: string): Promise<Clip[]> {
  const res = await fetch(`/api/jobs/${jobId}/clips`);
  if (!res.ok) throw new Error("clips failed");
  return (await res.json()).clips as Clip[];
}

export function clipVideoUrl(jobId: string, index: number): string {
  return `/api/jobs/${jobId}/clips/${index}/video`;
}

export function clipDownloadUrl(jobId: string, index: number): string {
  return `/api/jobs/${jobId}/clips/${index}/download`;
}

// --- First-run setup ---
export interface SetupStatus {
  ready: boolean;
  running: boolean;
  device: string;
  deviceKind: "cuda" | "metal" | "cpu";
  models: {
    whisper: boolean;
    vad: boolean;
    diar_seg: boolean;
    diar_emb: boolean;
    yunet: boolean;
    llm: boolean;
  };
}

export interface SetupEvent {
  phase: string;
  model?: string;
  modelIndex?: number;
  modelTotal?: number;
  bytes?: number;
  totalBytes?: number;
  pct?: number;
  message?: string;
  done?: boolean;
  error?: string | null;
}

export async function getSetupStatus(): Promise<SetupStatus> {
  const res = await fetch("/api/setup/status");
  if (!res.ok) throw new Error("setup status failed");
  return res.json();
}

export async function startSetup(): Promise<{ started: boolean; running: boolean }> {
  const res = await fetch("/api/setup/start", { method: "POST" });
  if (!res.ok) throw new Error("setup start failed");
  return res.json();
}

export function subscribeSetup(
  onEvent: (e: SetupEvent) => void,
  onDone: (e: SetupEvent | null) => void
): () => void {
  const es = new EventSource("/api/setup/events");
  let last: SetupEvent | null = null;
  es.onmessage = (msg) => {
    try {
      const e = JSON.parse(msg.data) as SetupEvent;
      last = e;
      onEvent(e);
      if (e.done || e.error) {
        es.close();
        onDone(e);
      }
    } catch {
      /* ignore */
    }
  };
  es.addEventListener("end", () => {
    es.close();
    onDone(last);
  });
  es.onerror = () => {
    es.close();
    onDone(last);
  };
  return () => es.close();
}
