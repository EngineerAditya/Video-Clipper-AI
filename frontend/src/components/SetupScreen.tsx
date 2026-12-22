import { useCallback, useEffect, useRef, useState } from "react";
import {
  SetupEvent,
  SetupStatus,
  getSetupStatus,
  startSetup,
  subscribeSetup,
} from "../api/client";

const MODEL_LABELS: { key: keyof SetupStatus["models"]; label: string }[] = [
  { key: "whisper", label: "Speech-to-text (Whisper)" },
  { key: "llm", label: "Clip-scoring LLM" },
  { key: "diar_seg", label: "Speaker segmentation" },
  { key: "diar_emb", label: "Speaker embeddings" },
  { key: "vad", label: "Voice activity" },
  { key: "yunet", label: "Face detection" },
];

function mb(n?: number): string {
  if (!n) return "";
  return n >= 1e9 ? `${(n / 1e9).toFixed(2)} GB` : `${(n / 1e6).toFixed(0)} MB`;
}

export function SetupScreen({ onReady }: { onReady: () => void }) {
  const [status, setStatus] = useState<SetupStatus | null>(null);
  const [running, setRunning] = useState(false);
  const [evt, setEvt] = useState<SetupEvent | null>(null);
  const [error, setError] = useState<string | null>(null);
  const stopRef = useRef<(() => void) | null>(null);

  useEffect(() => {
    getSetupStatus().then(setStatus).catch((e) => setError(String(e)));
    return () => stopRef.current?.();
  }, []);

  const begin = useCallback(async () => {
    setError(null);
    setRunning(true);
    try {
      await startSetup();
    } catch (e) {
      setError(String(e));
      setRunning(false);
      return;
    }
    stopRef.current = subscribeSetup(
      (e) => setEvt(e),
      async (final) => {
        if (final?.error) {
          setError(final.error);
          setRunning(false);
          getSetupStatus().then(setStatus).catch(() => {});
          return;
        }
        const s = await getSetupStatus().catch(() => null);
        if (s?.ready) onReady();
        else {
          setError("Setup finished but some models are missing. Please retry.");
          setRunning(false);
          if (s) setStatus(s);
        }
      }
    );
  }, [onReady]);

  const pct = Math.round(evt?.pct ?? 0);
  const isCpu = status?.deviceKind === "cpu";

  return (
    <main className="center">
      <div className="setup-panel panel">
        <h2 className="setup-title">Welcome to Clipper</h2>
        <p className="setup-sub">
          {running
            ? "Downloading AI models — this happens only once."
            : "First-time setup downloads the AI models (~10 GB). This happens only once; after that Clipper runs fully offline."}
        </p>

        {status && (
          <p className="setup-device">
            Hardware: <strong>{status.device}</strong>
            {isCpu && <span className="muted"> · using the lighter CPU model</span>}
          </p>
        )}

        <ul className="model-checklist">
          {MODEL_LABELS.map((m) => {
            const present = status?.models[m.key];
            const active = running && evt?.model && !present;
            return (
              <li key={m.key} className={present ? "done" : active ? "active" : ""}>
                <span className="tick">{present ? "✓" : active ? "↓" : "•"}</span>
                {m.label}
              </li>
            );
          })}
        </ul>

        {running && (
          <div className="setup-progress">
            <div className="bar">
              <div className="bar-fill" style={{ width: `${pct}%` }} />
            </div>
            <p className="progress-msg">
              {evt?.message || "Starting…"}
              <span className="pct">{pct}%</span>
            </p>
            {evt?.totalBytes ? (
              <p className="muted small">
                {mb(evt.bytes)} / {mb(evt.totalBytes)}
                {evt.modelTotal ? ` · step ${evt.modelIndex}/${evt.modelTotal}` : ""}
              </p>
            ) : null}
          </div>
        )}

        {error && <p className="error status err">{error}</p>}

        {!running && (
          <button className="primary-btn btn-primary" onClick={begin} disabled={!status}>
            {error ? "Retry setup" : "Start setup"}
          </button>
        )}
      </div>
    </main>
  );
}
