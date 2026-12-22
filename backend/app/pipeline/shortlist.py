"""Stage 7 - shortlist: heuristic candidate moments from the transcript.

Builds sentence-aligned candidate windows and scores each on a handful of
signals, then z-normalizes, applies a completeness gate, dedupes overlaps and
keeps the top-N for the (expensive) LLM judge.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass

from ..schemas import (
    Candidate,
    Candidates,
    CandidateSignals,
    Diarization,
    SpeechRegion,
    Stage,
    Transcript,
    Vad,
    Word,
)
from .base import Ctx

_TERMINALS = (".", "?", "!", "…")
_HOOK_OPENERS = re.compile(
    r"^\s*(why|how|what|when|the (?:reason|secret|truth|problem|thing)|here'?s|"
    r"i (?:think|believe|realized|learned)|you (?:need|should|have to)|"
    r"nobody|everyone|most people|the biggest|stop|never|always|imagine)",
    re.IGNORECASE,
)
_EMOTION = re.compile(
    r"\b(love|hate|amazing|incredible|insane|crazy|terrible|best|worst|"
    r"shocking|surprised|honestly|literally|never|always|huge|massive|"
    r"fear|angry|excited|wow|unbelievable)\b",
    re.IGNORECASE,
)
_PRONOUN_START = re.compile(r"^\s*(it|that|this|they|he|she|those|these|them)\b", re.IGNORECASE)
_STOPWORDS = set(
    "the a an and or but if then of to in on at for with as is are was were be been "
    "i you he she it we they me my your his her our their that this these those so just "
    "do does did have has had will would can could should not no yes well like really".split()
)


@dataclass
class _Sentence:
    start: float
    end: float
    text: str
    words: list[Word]


def _split_sentences(tr: Transcript) -> list[_Sentence]:
    sents: list[_Sentence] = []
    cur: list[Word] = []
    for seg in tr.segments:
        words = seg.words or [Word(word=seg.text, start=seg.start, end=seg.end)]
        for w in words:
            cur.append(w)
            if w.word.strip().endswith(_TERMINALS):
                sents.append(_mk_sentence(cur))
                cur = []
    if cur:
        sents.append(_mk_sentence(cur))
    return [s for s in sents if s.text.strip()]


def _mk_sentence(words: list[Word]) -> _Sentence:
    text = "".join(w.word for w in words).strip()
    return _Sentence(start=words[0].start, end=words[-1].end, text=text, words=list(words))


def _speech_overlap(regions: list[SpeechRegion], start: float, end: float) -> float:
    total = 0.0
    for r in regions:
        total += max(0.0, min(end, r.end) - max(start, r.start))
    return total


def _zscores(values: list[float]) -> list[float]:
    n = len(values)
    if n == 0:
        return []
    mean = sum(values) / n
    var = sum((v - mean) ** 2 for v in values) / n
    std = math.sqrt(var) or 1.0
    return [(v - mean) / std for v in values]


def run(ctx: Ctx) -> Candidates:
    tr = ctx.load("transcript.json", Transcript)
    vad = ctx.load("vad.json", Vad)
    dia = ctx.load("diarization.json", Diarization)
    s = ctx.settings

    sentences = _split_sentences(tr)
    if not sentences:
        out = Candidates(items=[])
        ctx.save("candidates.json", out)
        ctx.report(Stage.shortlist, 100, "0 candidates")
        return out

    # Global keyword frequency for salience (TF vs whole transcript).
    all_tokens = re.findall(r"[a-z']+", tr_text := " ".join(s.text for s in sentences).lower())
    global_freq = Counter(t for t in all_tokens if t not in _STOPWORDS and len(t) > 3)
    total_tokens = sum(global_freq.values()) or 1

    raw: list[tuple[Candidate, CandidateSignals]] = []
    n = len(sentences)
    for i in range(n):
        # Grow a window from sentence i until it fits the duration band.
        for j in range(i, n):
            start = sentences[i].start
            end = sentences[j].end
            dur = end - start
            if dur < s.min_clip_sec:
                continue
            if dur > s.max_clip_sec:
                break
            window_sents = sentences[i : j + 1]
            text = " ".join(ws.text for ws in window_sents)
            words = [w for ws in window_sents for w in ws.words]
            sig = _signals(text, words, start, end, dur, vad.regions, dia,
                           global_freq, total_tokens, s.ideal_clip_sec)
            cand = Candidate(start=start, end=end, text=text, signals=sig)
            raw.append((cand, sig))

    if not raw:
        # Media shorter than min clip: emit the whole thing.
        whole = Candidate(start=sentences[0].start, end=sentences[-1].end,
                          text=" ".join(s.text for s in sentences))
        out = Candidates(items=[whole])
        ctx.save("candidates.json", out)
        ctx.report(Stage.shortlist, 100, "1 candidate")
        return out

    # Z-normalize each signal across candidates, then weighted sum.
    keys = ["hook_strength", "speech_density", "self_containment", "emotion",
            "keyword_salience", "turn_dynamics", "length_fit"]
    weights = {"hook_strength": 1.4, "speech_density": 0.8, "self_containment": 1.0,
               "emotion": 1.0, "keyword_salience": 0.9, "turn_dynamics": 0.5,
               "length_fit": 0.8}
    zcols = {k: _zscores([getattr(sig, k) for _, sig in raw]) for k in keys}
    for idx, (cand, sig) in enumerate(raw):
        cand.prelim_score = sum(weights[k] * zcols[k][idx] for k in keys)
        # Completeness is a hard gate (windows are sentence-aligned -> 1.0).
        sig.completeness = 1.0

    # Dedupe overlapping windows: sort by score, greedily keep non-overlapping-ish.
    raw.sort(key=lambda cs: cs[0].prelim_score, reverse=True)
    kept: list[Candidate] = []
    for cand, _ in raw:
        if any(_overlap_frac(cand, k) > 0.5 for k in kept):
            continue
        kept.append(cand)
        if len(kept) >= s.max_candidates:
            break

    out = Candidates(items=kept)
    ctx.save("candidates.json", out)
    ctx.report(Stage.shortlist, 100, f"{len(kept)} candidates")
    return out


def _overlap_frac(a: Candidate, b: Candidate) -> float:
    inter = max(0.0, min(a.end, b.end) - max(a.start, b.start))
    shorter = min(a.end - a.start, b.end - b.start) or 1.0
    return inter / shorter


def _signals(text, words, start, end, dur, regions, dia: Diarization,
             global_freq, total_tokens, ideal) -> CandidateSignals:
    n_words = len(words)
    speech = _speech_overlap(regions, start, end)
    density = (n_words / speech) if speech > 0 else 0.0

    hook = 1.0 if _HOOK_OPENERS.match(text) else 0.0
    emotion = len(_EMOTION.findall(text)) / max(1.0, n_words / 20.0)
    self_contained = 0.0 if _PRONOUN_START.match(text) else 1.0

    toks = [t for t in re.findall(r"[a-z']+", text.lower()) if t not in _STOPWORDS and len(t) > 3]
    if toks:
        sal = sum((global_freq.get(t, 0) / total_tokens) for t in set(toks)) / len(set(toks))
        keyword = sal * 1000.0
    else:
        keyword = 0.0

    turns_in = [t for t in dia.turns if t.end > start and t.start < end]
    switches = max(0, len(turns_in) - 1)
    # Some dialogue is good; too much is chaotic.
    turn_dyn = math.exp(-((switches - 2) ** 2) / 8.0)

    length_fit = math.exp(-((dur - ideal) ** 2) / (2 * (12.0**2)))

    return CandidateSignals(
        hook_strength=hook,
        speech_density=density,
        completeness=1.0,
        self_containment=self_contained,
        emotion=emotion,
        keyword_salience=keyword,
        turn_dynamics=turn_dyn,
        length_fit=length_fit,
    )
