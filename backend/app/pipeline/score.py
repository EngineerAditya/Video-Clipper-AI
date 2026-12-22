"""Stage 8 - score: rank/title candidates with a local LLM (llama-cpp).

One candidate per call for small-model reliability; output constrained to JSON
via llama.cpp's JSON-schema grammar (response_format). Falls back to a heuristic
score/title when no GGUF model is vendored or the call fails.
"""

from __future__ import annotations

import json
import re

from ..config import LLM_GGUF, settings
from ..schemas import Candidate, Candidates, ScoredClip, ScoredClips, Stage, Transcript, Word
from .base import Ctx

# JSON schema used to constrain the LLM output (llama.cpp builds a grammar from
# this internally — far more robust than hand-written GBNF).
_RESPONSE_SCHEMA = {
    "type": "object",
    "properties": {
        "score": {"type": "integer", "minimum": 0, "maximum": 100},
        "title": {"type": "string", "maxLength": 80},
        "hook": {"type": "string"},
        "reason": {"type": "string"},
        "trim_start_sec": {"type": "number"},
        "trim_end_sec": {"type": "number"},
    },
    "required": ["score", "title", "hook", "reason", "trim_start_sec", "trim_end_sec"],
}

_SYSTEM = (
    "You are a demanding short-form video editor scoring podcast segments for how "
    "well they would work as a standalone viral vertical clip. A great clip has a "
    "strong hook, a complete self-contained thought, and an emotional or surprising "
    "payoff.\n"
    "Use the FULL 0-100 range and be critical — most segments are forgettable. "
    "Calibrate like this:\n"
    "  90-100: exceptional, must-share; instantly gripping hook + big payoff\n"
    "  75-89: strong; clearly clip-worthy\n"
    "  55-74: decent but unremarkable\n"
    "  30-54: weak; rambly, no clear hook or payoff\n"
    "  0-29: not clip-worthy\n"
    "Reserve 85+ for genuinely outstanding moments; do NOT give everything a high "
    "score. Respond ONLY with the requested JSON object."
)


def _mmss(t: float) -> str:
    return f"{int(t // 60):02d}:{int(t % 60):02d}"


def _prompt(cand: Candidate) -> str:
    return (
        f"Transcript segment (from {_mmss(cand.start)} to {_mmss(cand.end)}, "
        f"{cand.end - cand.start:.0f}s):\n\n\"{cand.text}\"\n\n"
        "Return JSON with: score (0-100 virality), title (<=60 chars, punchy), "
        "hook (the opening line that grabs attention), reason (one sentence), "
        "trim_start_sec and trim_end_sec (seconds to trim from each end to tighten "
        "the clip to the strongest moment; 0 if none)."
    )


class _Llama:
    _model = None

    @classmethod
    def get(cls, ctx: Ctx):
        if cls._model is not None:
            return cls._model
        from llama_cpp import Llama  # type: ignore

        full = ctx.device.llama_gpu_layers
        # On a tight GPU the full offload of a 7B model can OOM; degrade
        # gracefully: all-GPU -> partial-GPU -> CPU, smallest workable context.
        attempts = [full] if full == 0 else [full, 24, 12, 0]
        last_err: Exception | None = None
        for n_layers in attempts:
            try:
                cls._model = Llama(
                    model_path=str(LLM_GGUF),
                    n_ctx=settings.llm_context,
                    n_gpu_layers=n_layers,
                    verbose=False,
                )
                return cls._model
            except Exception as exc:  # noqa: BLE001 - try a lighter config
                last_err = exc
        raise RuntimeError(f"failed to load LLM: {last_err}")

    @classmethod
    def free(cls) -> None:
        cls._model = None


def _score_llm(ctx: Ctx, cand: Candidate) -> ScoredClip:
    llm = _Llama.get(ctx)
    resp = llm.create_chat_completion(
        messages=[{"role": "system", "content": _SYSTEM},
                  {"role": "user", "content": _prompt(cand)}],
        temperature=settings.llm_temperature,
        max_tokens=settings.llm_max_tokens,
        response_format={"type": "json_object", "schema": _RESPONSE_SCHEMA},
    )
    raw = resp["choices"][0]["message"]["content"]
    data = json.loads(raw)

    # Apply the model's suggested tightening, but never trim more than ~25% of
    # the clip from either end, and keep the clip above the minimum length.
    dur = cand.end - cand.start
    ts = max(0.0, min(float(data.get("trim_start_sec", 0.0) or 0.0), dur * 0.25))
    te = max(0.0, min(float(data.get("trim_end_sec", 0.0) or 0.0), dur * 0.25))
    new_start, new_end = cand.start + ts, cand.end - te
    if new_end - new_start < ctx.settings.min_clip_sec:
        new_start, new_end = cand.start, cand.end

    return ScoredClip(
        start=new_start,
        end=new_end,
        title=str(data.get("title", ""))[:80],
        score=int(max(0, min(100, int(data.get("score", 0))))),
        prelim_score=cand.prelim_score,
        hook=str(data.get("hook", "")),
        reason=str(data.get("reason", "")),
        text=cand.text,
    )


def _heuristic_title(text: str) -> str:
    first = re.split(r"(?<=[.?!])\s+", text.strip())[0]
    return (first[:57] + "…") if len(first) > 60 else first


def _score_heuristic(cands: list[Candidate]) -> list[ScoredClip]:
    # Map prelim_score (roughly z-scored sum) to 0..100 by rank percentile.
    if not cands:
        return []
    order = sorted(cands, key=lambda c: c.prelim_score, reverse=True)
    out: list[ScoredClip] = []
    n = len(order)
    for rank, c in enumerate(order):
        pct = 100.0 * (n - rank) / n
        score = int(round(45 + 0.5 * pct))  # spread roughly 45..95
        out.append(ScoredClip(
            start=c.start, end=c.end, title=_heuristic_title(c.text),
            score=min(99, score), prelim_score=c.prelim_score,
            hook=c.text[:80], reason="Heuristic ranking (no LLM model).", text=c.text,
        ))
    return out


def _snap_to_words(clip: ScoredClip, words: list[Word]) -> ScoredClip:
    """Clamp clip start/end to the nearest word boundary."""
    if not words:
        return clip
    starts = [w.start for w in words]
    ends = [w.end for w in words]
    clip.start = min(starts, key=lambda x: abs(x - clip.start))
    clip.end = min(ends, key=lambda x: abs(x - clip.end))
    if clip.end <= clip.start:
        clip.end = clip.start + 1.0
    return clip


def run(ctx: Ctx) -> ScoredClips:
    cands = ctx.load("candidates.json", Candidates).items
    tr = ctx.load("transcript.json", Transcript)
    words = tr.all_words()

    use_llm = LLM_GGUF.exists()
    scored: list[ScoredClip] = []
    if use_llm:
        for i, cand in enumerate(cands):
            try:
                clip = _score_llm(ctx, cand)
            except Exception:
                clip = _score_heuristic([cand])[0]
            scored.append(clip)
            ctx.report(Stage.score, (i + 1) / max(1, len(cands)) * 100.0,
                       f"Scored {i + 1}/{len(cands)}")
    else:
        scored = _score_heuristic(cands)
        ctx.report(Stage.score, 100, "Heuristic scoring (no LLM model)")

    scored = [_snap_to_words(c, words) for c in scored]

    # Small local models tend to cluster their scores (e.g. everything ~85).
    # Blend the LLM score with the candidate's heuristic percentile so the final
    # ranking is meaningfully spread instead of a flat wall of identical numbers.
    if use_llm and len(scored) > 1:
        prelims = sorted(c.prelim_score for c in scored)
        n = len(prelims)
        for c in scored:
            below = sum(1 for p in prelims if p < c.prelim_score)
            pct_rank = below / (n - 1) * 100.0  # 0..100
            blended = 0.6 * c.score + 0.4 * pct_rank
            c.score = int(round(max(1, min(99, blended))))

    scored.sort(key=lambda c: (c.score, c.prelim_score), reverse=True)
    scored = scored[: settings.top_k_clips]

    out = ScoredClips(items=scored)
    ctx.save("scored.json", out)
    ctx.report(Stage.score, 100, f"{len(scored)} clips selected")
    return out
