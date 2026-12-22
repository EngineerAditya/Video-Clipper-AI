import { useCallback, useEffect, useRef, useState } from "react";
import {
  Clip,
  JobStatus,
  getSetupStatus,
  getStatus,
  listClips,
  subscribeProgress,
  uploadUrl,
  uploadVideo,
} from "./api/client";
import { StageBar } from "./components/StageBar";
import { ClipCard } from "./components/ClipCard";
import { ThemeSwitcher } from "./components/ThemeSwitcher";
import { SetupScreen } from "./components/SetupScreen";
import { useTheme } from "./themes";

type View = "loading" | "setup" | "upload" | "progress" | "results";

export function App() {
  const [view, setView] = useState<View>("loading");
  const [jobId, setJobId] = useState<string | null>(null);
  const [status, setStatus] = useState<JobStatus | null>(null);
  const [clips, setClips] = useState<Clip[]>([]);
  const [error, setError] = useState<string | null>(null);
  const [dragging, setDragging] = useState(false);
  const [urlInput, setUrlInput] = useState("");
  const [isUrlJob, setIsUrlJob] = useState(false);
  const [fast, setFast] = useState(true);
  const [theme, setTheme] = useTheme();
  const fileRef = useRef<HTMLInputElement>(null);
  const fastRef = useRef(fast);
  fastRef.current = fast;

  const start = useCallback(async (file: File) => {
    setError(null);
    try {
      const id = await uploadVideo(file, fastRef.current);
      setIsUrlJob(false);
      setJobId(id);
      setView("progress");
      setStatus({ job_id: id, stage: "queued", pct: 0, message: "Queued", n_clips: 0 });
    } catch (e) {
      setError(String(e));
    }
  }, []);

  const startUrl = useCallback(async (url: string) => {
    setError(null);
    if (!url.trim()) return;
    try {
      const id = await uploadUrl(url.trim(), fastRef.current);
      setIsUrlJob(true);
      setJobId(id);
      setView("progress");
      setStatus({
        job_id: id,
        stage: "download",
        pct: 0,
        message: "Starting download…",
        n_clips: 0,
      });
    } catch (e) {
      setError(String(e));
    }
  }, []);

  useEffect(() => {
    if (!jobId || view !== "progress") return;
    let finished = false;
    const finish = async (s: JobStatus) => {
      if (finished) return;
      finished = true;
      if (s.stage !== "error") {
        const list = await listClips(jobId).catch(() => []);
        setClips(list);
      }
      setView("results");
    };
    // SSE gives instant bar updates when it flows, but the webview can buffer the
    // event stream during heavy CPU stages (diarization) — so we also POLL the
    // engine for status as the reliable source of truth.
    const stopSSE = subscribeProgress(
      jobId,
      (e) =>
        setStatus((prev) => ({
          ...(prev ?? { job_id: jobId, n_clips: 0 }),
          job_id: jobId,
          stage: e.stage,
          pct: e.pct,
          message: e.message,
        })),
      () => {} // completion handled by the poller below
    );
    const timer = setInterval(async () => {
      try {
        const s = await getStatus(jobId);
        setStatus(s);
        if (s.stage === "done" || s.stage === "error") {
          clearInterval(timer);
          stopSSE();
          finish(s);
        }
      } catch {
        /* transient; next tick retries */
      }
    }, 1500);
    return () => {
      clearInterval(timer);
      stopSSE();
    };
  }, [jobId, view]);

  // On launch, decide whether to show first-run setup or go straight to the app.
  useEffect(() => {
    getSetupStatus()
      .then((s) => setView(s.ready ? "upload" : "setup"))
      .catch(() => setView("setup"));
  }, []);

  const onDrop = (e: React.DragEvent) => {
    e.preventDefault();
    setDragging(false);
    const f = e.dataTransfer.files?.[0];
    if (f) start(f);
  };

  return (
    <div className="app">
      <header className="topbar">
        <h1>
          <span className="logo">◆</span> Clipper
        </h1>
        <p className="tagline">Local podcast → vertical clips</p>
        <span className="topbar-spacer" />
        <ThemeSwitcher theme={theme} onChange={setTheme} />
      </header>

      {view === "loading" && (
        <main className="center">
          <p className="muted">Starting Clipper…</p>
        </main>
      )}

      {view === "setup" && <SetupScreen onReady={() => setView("upload")} />}

      {view === "upload" && (
        <main className="center">
          <div
            id="dropzone"
            className={`dropzone ${dragging ? "drag hover" : ""}`}
            onDragOver={(e) => {
              e.preventDefault();
              setDragging(true);
            }}
            onDragLeave={() => setDragging(false)}
            onDrop={onDrop}
            onClick={() => fileRef.current?.click()}
          >
            <div className="drop-icon">⬆</div>
            <p className="drop-title">Drop a podcast video here</p>
            <p className="drop-sub">or click to browse — mp4, mov, mkv, webm</p>
            <input
              ref={fileRef}
              type="file"
              accept="video/*"
              hidden
              onChange={(e) => e.target.files?.[0] && start(e.target.files[0])}
            />
          </div>

          <div className="or-divider">or paste a video link</div>
          <form
            className="url-row"
            onSubmit={(e) => {
              e.preventDefault();
              startUrl(urlInput);
            }}
          >
            <input
              className="url-input"
              type="url"
              inputMode="url"
              placeholder="https://www.youtube.com/watch?v=…"
              value={urlInput}
              onChange={(e) => setUrlInput(e.target.value)}
            />
            <button className="primary-btn btn-primary url-btn" type="submit" disabled={!urlInput.trim()}>
              Fetch
            </button>
          </form>

          <label className="fast-toggle" title="Skips active-speaker face tracking for a much faster result on long videos">
            <input type="checkbox" checked={fast} onChange={(e) => setFast(e.target.checked)} />
            <span>
              <strong>Fast mode</strong> — center-crop, much faster
              <span className="muted small"> (uncheck for active-speaker tracking)</span>
            </span>
          </label>

          {error && <p className="error status err">{error}</p>}
        </main>
      )}

      {view === "progress" && status && (
        <main className="center">
          <div className="progress-panel panel">
            <StageBar stage={status.stage} showDownload={isUrlJob} />
            <div className="bar">
              <div className="bar-fill" style={{ width: `${status.pct}%` }} />
            </div>
            <p className="progress-msg">
              {status.message || "Working…"} <span className="pct">{Math.round(status.pct)}%</span>
            </p>
            {status.error && <p className="error status err">{status.error}</p>}
          </div>
        </main>
      )}

      {view === "results" && (
        <main>
          {status?.error ? (
            <div className="center">
              <p className="error status err">Failed: {status.error}</p>
            </div>
          ) : (
            <>
              <div className="results-head">
                <h2>{clips.length} clips ranked</h2>
                <button className="ghost-btn btn-secondary" onClick={() => setView("upload")}>
                  New video
                </button>
              </div>
              <div className="clip-grid">
                {clips.map((c) => (
                  <ClipCard key={c.index} jobId={jobId!} clip={c} />
                ))}
              </div>
              {clips.length === 0 && <p className="center muted">No clips were produced.</p>}
            </>
          )}
        </main>
      )}
    </div>
  );
}
