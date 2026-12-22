"""Caption rendering: build an ASS subtitle file with word-by-word highlight.

We chunk the clip's words into short lines and use ASS karaoke (\\k) so each word
flips from the base colour to the highlight colour as it is spoken. Timed
relative to the clip start.
"""

from __future__ import annotations

from ..schemas import Word

# &HAABBGGRR (ASS is AABBGGRR, alpha inverted: 00 = opaque).
_PRIMARY = "&H00FFFFFF"    # highlight colour (white-ish; spoken)
_SECONDARY = "&H00B0B0B0"  # base colour (grey; not yet spoken)
_OUTLINE = "&H00000000"
_BACK = "&H80000000"


def _ass_time(t: float) -> str:
    t = max(0.0, t)
    h = int(t // 3600)
    m = int((t % 3600) // 60)
    s = t % 60
    return f"{h:d}:{m:02d}:{s:05.2f}"


def _escape(text: str) -> str:
    return text.replace("\\", "\\\\").replace("{", "(").replace("}", ")").strip()


def build_ass(words: list[Word], clip_start: float, out_w: int, out_h: int,
              lead: float = 0.0, words_per_line: int = 4) -> str:
    # All sizes scale to the output dimensions so captions always fit the frame.
    font_size = max(24, round(out_h * 0.045))      # ~86px on a 1920-tall clip
    margin_lr = round(out_w * 0.07)                 # left/right safe area (~7% each)
    margin_v = round(out_h * 0.16)                  # distance from the bottom
    outline = max(2, round(out_h * 0.004))
    shadow = max(1, round(out_h * 0.002))
    # WrapStyle 0 = smart auto-wrap within the margins, so a long line never runs
    # off the edge (the previous WrapStyle 2 disabled wrapping entirely).
    header = f"""[Script Info]
ScriptType: v4.00+
PlayResX: {out_w}
PlayResY: {out_h}
WrapStyle: 0
ScaledBorderAndShadow: yes

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Cap,Arial,{font_size},{_PRIMARY},{_SECONDARY},{_OUTLINE},{_BACK},-1,0,0,0,100,100,0,0,1,{outline},{shadow},2,{margin_lr},{margin_lr},{margin_v},1

[Events]
Format: Layer, Start, End, Style, MarginL, MarginR, MarginV, Effect, Text
"""
    lines: list[str] = []
    # Only words within the clip.
    rel = [
        Word(word=w.word.strip(), start=w.start - clip_start - lead,
             end=w.end - clip_start - lead, prob=w.prob)
        for w in words
        if w.end > clip_start
    ]
    rel = [w for w in rel if w.end > 0]
    for i in range(0, len(rel), words_per_line):
        chunk = rel[i : i + words_per_line]
        if not chunk:
            continue
        start = max(0.0, chunk[0].start)
        end = chunk[-1].end
        parts: list[str] = []
        cursor = start
        for w in chunk:
            gap_cs = max(0, int(round((w.start - cursor) * 100)))
            if gap_cs:
                parts.append(f"{{\\k{gap_cs}}}")
            dur_cs = max(1, int(round((w.end - w.start) * 100)))
            parts.append(f"{{\\kf{dur_cs}}}{_escape(w.word)} ")
            cursor = w.end
        text = "".join(parts).strip()
        lines.append(
            f"Dialogue: 0,{_ass_time(start)},{_ass_time(end)},Cap,,0,0,0,,{text}"
        )
    return header + "\n".join(lines) + "\n"
