"""One-time model fetch -> ./models. The ONLY networked step in the project.

Usage:
  python scripts/bootstrap.py                 # fetch everything for this platform
  python scripts/bootstrap.py --only llm      # fetch a single feature group
  python scripts/bootstrap.py --cpu-llm       # use the small CPU-friendly LLM
  python scripts/bootstrap.py --list          # show the manifest, download nothing

After this runs, everything loads from local files — no further network access.
This is a thin CLI over backend/app/bootstrap.py (shared with the packaged EXE).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

from app.bootstrap import entries_for_platform, fetch_all, load_manifest  # noqa: E402

MODELS_DIR = ROOT / "models"
MANIFEST = MODELS_DIR / "MODELS.lock.json"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", help="feature group (transcribe|diarize|faces|llm)")
    ap.add_argument("--cpu-llm", action="store_true", help="use the small CPU-friendly LLM")
    ap.add_argument("--list", action="store_true", help="print the manifest and exit")
    args = ap.parse_args()

    if args.list:
        for e in entries_for_platform(load_manifest(MANIFEST), args.only):
            print(f"  {e['name']:24s} {e['feature']:10s} {e['license']:10s} -> {e['dest']}")
        return 0

    ok, fail = fetch_all(MANIFEST, MODELS_DIR, cpu_llm=args.cpu_llm, only=args.only)
    print(f"\nDone. {ok} ok, {fail} failed. Run `python scripts/doctor.py` to verify.")
    return 1 if fail else 0


if __name__ == "__main__":
    sys.exit(main())
