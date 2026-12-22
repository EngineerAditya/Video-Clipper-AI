import { Clip, clipDownloadUrl, clipVideoUrl } from "../api/client";

function fmt(t: number): string {
  const m = Math.floor(t / 60);
  const s = Math.floor(t % 60);
  return `${m}:${s.toString().padStart(2, "0")}`;
}

function scoreClass(score: number): string {
  if (score >= 80) return "score-high";
  if (score >= 60) return "score-mid";
  return "score-low";
}

export function ClipCard({ jobId, clip }: { jobId: string; clip: Clip }) {
  return (
    <div className="clipcard panel">
      <div className="clip-video-wrap">
        <video
          className="clip-video"
          src={clipVideoUrl(jobId, clip.index)}
          controls
          preload="metadata"
        />
        <span className={`score-badge ${scoreClass(clip.score)}`}>{clip.score}</span>
      </div>
      <div className="clip-body">
        <h4 className="clip-title">{clip.title}</h4>
        <div className="clip-meta">
          <span>
            {fmt(clip.start)}–{fmt(clip.end)}
          </span>
          <span>·</span>
          <span>{Math.round(clip.end - clip.start)}s</span>
        </div>
        {clip.reason && <p className="clip-reason">{clip.reason}</p>}
        {clip.text && <p className="clip-transcript">{clip.text}</p>}
        <a className="download-btn dl" href={clipDownloadUrl(jobId, clip.index)} download>
          Download
        </a>
      </div>
    </div>
  );
}
