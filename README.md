# Clipper — fully-local podcast → vertical clips

Turn long **video podcasts** into short **9:16 vertical clips** with
active-speaker reframing and burned-in word captions — running **100% locally**
(no cloud, no API keys). A local web app picks the most clip-worthy moments,
scores them, and lets you preview and download the best ones.

- **Transcription:** faster-whisper (CUDA/CPU) · mlx-whisper (Apple Silicon)
- **Speech / speakers:** silero-vad + sherpa-onnx diarization (ungated)
- **Faces:** OpenCV YuNet + IoU tracking
- **Clip brain:** heuristic shortlist → local LLM scoring (llama-cpp + GGUF)
- **Render:** ffmpeg crop→9:16 + ASS captions
- **App:** FastAPI backend (SSE progress) + React/Vite frontend

It runs without any models too — the pipeline falls back to a center-crop +
heuristic ranking so you can try the whole flow before downloading weights.

## Download & run (packaged app — no Python needed)

Grab the build for your OS from the [GitHub Releases](../../releases) page.
The app runs in **its own desktop window** — no command prompt, no web browser.

- **Windows:** double-click `clipper-windows-x64.exe`. (Needs the Microsoft
  **Edge WebView2 Runtime** — preinstalled on Windows 11; Windows 10 may need the
  free Evergreen runtime.)
- **macOS (Apple Silicon):** unzip `clipper-macos-arm64.zip` → `Clipper.app`;
  first launch **right-click → Open** (or `xattr -dr com.apple.quarantine Clipper.app`).

On **first launch** the window shows a one-time **Start setup** screen that
downloads the AI models (~10 GB) with a progress bar. After that the app runs
**fully offline**. It uses your **GPU automatically** (NVIDIA on Windows, Apple
Silicon on macOS), falling back to **CPU** (where it auto-selects a lighter LLM).
**Close the window to quit.**

- Models live in a `models/` folder beside the app (on macOS: `~/Library/Application Support/Clipper`); logs in `data/clipper.log`.
- Building yourself: `pyinstaller clipper.spec` (see [clipper.spec](clipper.spec)); CI builds both OSes via [.github/workflows/release.yml](.github/workflows/release.yml) on a `v*` tag.

## Quick start (from source)

### 1. Backend
```bash
python -m venv .venv
# Windows:  .venv\Scripts\activate     macOS/Linux: source .venv/bin/activate
pip install -e .
```

### 2. Frontend
```bash
cd frontend
npm install
```

### 3. Run (two terminals)
```bash
# terminal 1 — backend
uvicorn backend.app.main:app --reload --port 8000

# terminal 2 — frontend (dev, proxies /api to :8000)
cd frontend && npm run dev
```
Open http://localhost:5173 and drop in a podcast video.

For a single-process production run: `cd frontend && npm run build`, then just
`uvicorn backend.app.main:app --port 8000` (it serves the built UI at `/`).

## Enabling the real models (offline after one fetch)

`scripts/bootstrap.py` is the **only** networked step. It downloads ungated
weights into `./models`; afterwards the app runs fully offline.

```bash
# install the backend extras for your hardware:
pip install -e ".[full]"          # CUDA/CPU (Windows/Linux)
# pip install -e ".[transcribe-mac,diarize,faces,llm]"   # macOS

# fetch models (use --cpu-llm on low-VRAM / CPU machines):
python scripts/bootstrap.py             # everything for this platform
python scripts/bootstrap.py --cpu-llm   # smaller Llama-3.2-3B LLM
python scripts/bootstrap.py --only llm  # just one group

python scripts/doctor.py                # verify device + backends + model files
```

### Install matrix (llama-cpp-python / faster-whisper)
| Platform | Notes |
|---|---|
| **Windows + NVIDIA** | `pip install -e ".[full]"`. If the CUDA llama-cpp wheel fails, install a prebuilt CUDA wheel matching your toolkit, or fall back to the CPU wheel + `--cpu-llm`. |
| **Linux + NVIDIA** | Same as Windows; ensure CUDA toolkit matches the wheel. |
| **macOS (Apple Silicon)** | `pip install -e ".[transcribe-mac,diarize,faces,llm]"`; llama-cpp ships Metal, whisper uses mlx. |
| **CPU only** | `pip install -e ".[full]"` then `--cpu-llm`; expect slower transcription (use a smaller Whisper). |

## How it works
The pipeline writes one JSON artifact per stage into `data/jobs/<id>/`
(`meta`, `transcript`, `vad`, `diarization`, `faces`, `spk2face`, `candidates`,
`scored`, `crop_*`, `clips/index`), so any stage is debuggable/re-runnable in
isolation. See `backend/app/pipeline/` and the plan in
`.claude/plans/` for the full design.

## Config (env vars)
- `CLIPPER_DEVICE` = `cuda|metal|cpu` — force a device.
- `CLIPPER_LOW_VRAM=1` — load/unload models per stage on tight GPUs.
- `CLIPPER_LLM_GGUF=/path/to/model.gguf` — use a specific LLM.
- `CLIPPER_MODELS_DIR`, `CLIPPER_DATA_DIR` — relocate weights / job data.
