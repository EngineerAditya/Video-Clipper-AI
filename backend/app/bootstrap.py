"""Model fetch logic (shared by scripts/bootstrap.py and the packaged app).

This is the ONLY networked part of the project. It reads the model manifest and
downloads ungated weights into a destination `models/` directory; afterwards the
app runs fully offline. Designed to work both from a source checkout and from a
PyInstaller build (manifest bundled in the app, models written beside it).

Two callbacks:
  * `log(str)`     — human-readable lines (CLI / logfile).
  * `progress(dict)` — structured per-model byte progress for the in-app UI:
        {phase, model, modelIndex, modelTotal, bytes, totalBytes, message}
"""

from __future__ import annotations

import bz2  # noqa: F401  (imported so PyInstaller bundles it for tar.bz2)
import json
import platform
import tarfile
import tempfile
from pathlib import Path
from typing import Callable, Optional

Logger = Callable[[str], None]
Progress = Callable[[dict], None]


def _platform() -> str:
    return platform.system().lower()  # 'windows' | 'linux' | 'darwin'


def _emit(progress: Optional[Progress], ctx: dict, **kw) -> None:
    if progress is None:
        return
    ev = dict(ctx)
    ev.update(kw)
    progress(ev)


def _download(url: str, dest: Path, log: Logger,
              progress: Optional[Progress] = None, ctx: Optional[dict] = None) -> None:
    import requests

    ctx = ctx or {}
    dest.parent.mkdir(parents=True, exist_ok=True)
    log(f"  GET {url}")
    with requests.get(url, stream=True, timeout=60) as r:
        r.raise_for_status()
        total = int(r.headers.get("content-length", 0))
        got = 0
        last_emit = 0
        with dest.open("wb") as f:
            for chunk in r.iter_content(chunk_size=1 << 20):
                f.write(chunk)
                got += len(chunk)
                if total:
                    log(f"\r    {got/1e6:6.1f}/{total/1e6:6.1f} MB ({got/total*100:4.1f}%)")
                if got - last_emit >= (4 << 20) or got == total:  # throttle ~4 MB
                    last_emit = got
                    _emit(progress, ctx, phase="download", bytes=got, totalBytes=total,
                          message=f"Downloading {ctx.get('model','model')}…")
    log("")


def _download_tar_member(url: str, member: str, dest: Path, log: Logger,
                         progress: Optional[Progress] = None, ctx: Optional[dict] = None) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(suffix=".tar.bz2", delete=False) as tmp:
        tmp_path = Path(tmp.name)
    try:
        _download(url, tmp_path, log, progress, ctx)
        log(f"  extract {member}")
        _emit(progress, ctx or {}, phase="extract", bytes=0, totalBytes=0,
              message=f"Extracting {(ctx or {}).get('model','model')}…")
        with tarfile.open(tmp_path, "r:bz2") as tf:
            try:
                src = tf.extractfile(member)
            except KeyError:
                src = None
            if src is None:
                base = member.split("/")[-1]
                cand = next((m for m in tf.getmembers() if m.name.endswith(base)), None)
                src = tf.extractfile(cand) if cand else None
            if src is None:
                raise RuntimeError(f"member {member} not found in archive")
            dest.write_bytes(src.read())
    finally:
        tmp_path.unlink(missing_ok=True)


def _hf_snapshot(repo: str, dest: Path, log: Logger,
                 progress: Optional[Progress] = None, ctx: Optional[dict] = None) -> None:
    from huggingface_hub import snapshot_download

    log(f"  snapshot {repo}")
    # snapshot_download doesn't expose per-file byte progress via tqdm_class, so
    # we report this model as an indeterminate "downloading" step.
    _emit(progress, ctx or {}, phase="download", bytes=0, totalBytes=0,
          message=f"Downloading {(ctx or {}).get('model','model')} (this is the big one)…")
    dest.mkdir(parents=True, exist_ok=True)
    snapshot_download(repo_id=repo, local_dir=str(dest))


def _hf_file(repo: str, filename: str, dest: Path, log: Logger,
             progress: Optional[Progress] = None, ctx: Optional[dict] = None) -> None:
    import shutil

    from huggingface_hub import hf_hub_download

    ctx = ctx or {}
    log(f"  file {repo}/{filename}")

    tqdm_class = None
    if progress is not None:
        from tqdm.auto import tqdm as _base_tqdm

        class _CB(_base_tqdm):
            def update(self, n=1):
                r = super().update(n)
                if self.total:
                    _emit(progress, ctx, phase="download", bytes=self.n,
                          totalBytes=self.total,
                          message=f"Downloading {ctx.get('model','model')}…")
                return r

        tqdm_class = _CB

    dest.parent.mkdir(parents=True, exist_ok=True)
    kwargs = {"repo_id": repo, "filename": filename}
    if tqdm_class is not None:
        kwargs["tqdm_class"] = tqdm_class
    path = hf_hub_download(**kwargs)
    if Path(path).resolve() != dest.resolve():
        shutil.copyfile(path, dest)


def fetch_entry(entry: dict, models_dir: Path, *, cpu_llm: bool, log: Logger,
                progress: Optional[Progress] = None, ctx: Optional[dict] = None) -> None:
    ctx = ctx or {}
    dest = models_dir / entry["dest"]
    typ = entry["type"]
    # A hf_snapshot is a DIRECTORY that fills incrementally; never skip it just
    # because the folder exists (an interrupted download leaves config files but
    # no weights). snapshot_download is idempotent and resumes missing files.
    already = dest.exists() and (dest.is_dir() or dest.stat().st_size > 0)
    if typ != "hf_snapshot" and already:
        log(f"  [skip] {entry['name']} already present")
        _emit(progress, ctx, phase="skip", bytes=1, totalBytes=1,
              message=f"{entry['name']} already present")
        return
    if typ == "url":
        _download(entry["url"], dest, log, progress, ctx)
    elif typ == "url_tar":
        _download_tar_member(entry["url"], entry["member"], dest, log, progress, ctx)
    elif typ == "hf_snapshot":
        _hf_snapshot(entry["repo"], dest, log, progress, ctx)
    elif typ == "hf_file":
        repo, filename = entry["repo"], entry["filename"]
        if cpu_llm and entry.get("alt_cpu"):
            repo, filename = entry["alt_cpu"]["repo"], entry["alt_cpu"]["filename"]
        _hf_file(repo, filename, dest, log, progress, ctx)
    else:
        raise ValueError(f"unknown model type {typ}")


def load_manifest(manifest_path: Path) -> dict:
    return json.loads(manifest_path.read_text("utf-8"))


def entries_for_platform(manifest: dict, only: Optional[str] = None) -> list[dict]:
    plat = _platform()
    return [
        e for e in manifest["models"]
        if plat in e["platforms"] and (not only or e["feature"] == only)
    ]


def fetch_all(
    manifest_path: Path,
    models_dir: Path,
    *,
    cpu_llm: bool = False,
    only: Optional[str] = None,
    log: Logger = print,
    progress: Optional[Progress] = None,
) -> tuple[int, int]:
    """Download all models for this platform. Returns (succeeded, failed)."""
    manifest = load_manifest(manifest_path)
    entries = entries_for_platform(manifest, only)
    total = len(entries)
    log(f"Platform: {_platform()}. Fetching {total} model(s) into {models_dir}\n")
    ok = fail = 0
    for i, e in enumerate(entries, start=1):
        ctx = {"model": e["name"], "modelIndex": i, "modelTotal": total}
        log(f"- {e['name']} ({e['license']})")
        _emit(progress, ctx, phase="start", bytes=0, totalBytes=0,
              message=f"Starting {e['name']} ({i}/{total})…")
        try:
            fetch_entry(e, models_dir, cpu_llm=cpu_llm, log=log, progress=progress, ctx=ctx)
            ok += 1
        except Exception as exc:  # noqa: BLE001
            log(f"  [ERROR] {e['name']}: {exc}")
            _emit(progress, ctx, phase="error", bytes=0, totalBytes=0,
                  message=f"{e['name']} failed: {exc}")
            fail += 1
    return ok, fail
