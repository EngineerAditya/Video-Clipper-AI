const BASE_STAGES: { key: string; label: string }[] = [
  { key: "ingest", label: "Ingest" },
  { key: "transcribe", label: "Transcribe" },
  { key: "vad", label: "Speech" },
  { key: "diarize", label: "Speakers" },
  { key: "faces", label: "Faces" },
  { key: "speaker_face_map", label: "Map" },
  { key: "shortlist", label: "Shortlist" },
  { key: "score", label: "Score" },
  { key: "reframe", label: "Reframe" },
  { key: "render", label: "Render" },
];

export function StageBar({ stage, showDownload }: { stage: string; showDownload?: boolean }) {
  const STAGES =
    showDownload || stage === "download"
      ? [{ key: "download", label: "Download" }, ...BASE_STAGES]
      : BASE_STAGES;
  const activeIdx = STAGES.findIndex((s) => s.key === stage);
  const done = stage === "done";
  return (
    <div className="stagebar">
      {STAGES.map((s, i) => {
        const state =
          done || (activeIdx >= 0 && i < activeIdx)
            ? "done"
            : i === activeIdx
            ? "active"
            : "todo";
        return (
          <div key={s.key} className={`stage stage-${state}`}>
            <span className="dot" />
            <span className="label">{s.label}</span>
          </div>
        );
      })}
    </div>
  );
}
