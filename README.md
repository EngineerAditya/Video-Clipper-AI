# Video Clipper AI

Clipper turns long podcast videos into ranked, captioned vertical clips. It combines local speech transcription, clip selection and video processing in a desktop or browser interface, helping creators find reusable moments without manually reviewing an entire recording.

Provide a video file or a supported video URL, follow the processing progress, then preview and download the resulting clips. AI processing runs locally; downloading model weights and fetching a video from a URL require an internet connection.

## Features

- Accepts local MP4, MOV, MKV, WebM, M4V and AVI files, or video links supported by yt-dlp.
- Transcribes speech and identifies candidate moments, then ranks clips with a local language model or heuristic fallback.
- Renders vertical videos with burned-in captions using FFmpeg.
- Offers fast mode (on by default), which uses a center crop, or speaker-aware reframing using diarization and face tracking.
- Shows progress, previews and downloadable results in a React interface.
- Runs on CPU or supported NVIDIA/Apple Silicon hardware, depending on the installed backends.

Clip scores are estimates to help prioritize review, not guarantees of engagement. Results depend on the source media, models, and available hardware.

## Getting started

### Packaged application

If a build is available, download it from [Releases](../../releases). The Windows build requires the Edge WebView2 runtime; on Apple Silicon, unzip the macOS build and open `Clipper.app` (on first launch, you may need to right-click and choose **Open**).

The initial setup downloads model weights, which can require roughly 10 GB. Once installed, processing a local file does not require a cloud service or API key. A link submission still needs network access to fetch the video. Processing on CPU can be considerably slower.

### Run from source

Requirements: Python 3.11 or 3.12, Node.js and npm, and FFmpeg/ffprobe on your PATH. Install the platform-specific AI dependencies and models below for full functionality.

```bash
python -m venv .venv
# macOS/Linux: source .venv/bin/activate
# Windows: .venv\Scripts\activate
pip install -e .

cd frontend
npm ci
cd ..
```

Start the backend and frontend in separate terminals:

```bash
uvicorn backend.app.main:app --reload --port 8000
```

```bash
cd frontend
npm run dev
```

Open `http://localhost:5173`. The development server proxies `/api` to the backend. To serve a production frontend from FastAPI, run `npm run build` in `frontend`, then start Uvicorn without the Vite server.

### Install models and optional backends

```bash
# Windows/Linux with CUDA or CPU backends
pip install -e ".[full]"

# Apple Silicon alternative
# pip install -e ".[transcribe-mac,diarize,faces,llm]"

python scripts/bootstrap.py            # download models for this platform
python scripts/bootstrap.py --cpu-llm  # use the smaller CPU-friendly LLM
python scripts/doctor.py               # check backends, device and model files
```

GPU-specific wheels and drivers may require additional platform setup. The pipeline includes fallback behavior when optional models are unavailable, including heuristic scoring and centered crops; results will differ from a fully configured installation. The interface may prompt for model setup before accepting a job.

## Using the app

1. Complete model setup if prompted.
2. Drop in a video or paste a supported URL.
3. Leave **Fast mode** enabled for a centered crop, or disable it to enable speaker and face analysis.
4. Wait for processing to finish, then preview the ranked clips and download the ones you want.

Only download or process media you have the right to use.

## Architecture

```text
Video file / URL → ingest → transcription → speech detection
                 → speaker + face analysis (optional in fast mode)
                 → candidate selection → local scoring → crop planning
                 → FFmpeg rendering → ranked clips
```

The FastAPI backend accepts uploads and URL jobs, runs a background worker, and exposes status through polling and server-sent events. The React/Vite frontend submits jobs and displays progress and results. The desktop launcher wraps the interface in a native webview. Pipeline stages write JSON artifacts under `data/jobs/<job_id>/`, which makes intermediate outputs available for inspection.

| Component | Implementation |
| --- | --- |
| API and jobs | FastAPI, Pydantic, background worker |
| Interface | React, TypeScript, Vite, pywebview |
| Speech | faster-whisper or mlx-whisper; VAD and sherpa-onnx diarization |
| Faces and framing | OpenCV YuNet detection and tracking; crop planning |
| Clip ranking | Heuristics and llama-cpp with a local GGUF model |
| Rendering | FFmpeg and ASS captions |

Key directories: `backend/app/pipeline/` contains processing stages; `backend/app/routes/` exposes the API; `frontend/src/` contains the UI; `scripts/` contains setup and diagnostics; `models/MODELS.lock.json` describes model downloads.

## Configuration and storage

| Variable | Purpose |
| --- | --- |
| `CLIPPER_DEVICE` | Force `cuda`, `metal` or `cpu`. |
| `CLIPPER_LOW_VRAM` | Set to `1` to load and unload models per stage. |
| `CLIPPER_LLM_GGUF` | Override the local GGUF model path. |
| `CLIPPER_MODELS_DIR` | Override the model directory. |
| `CLIPPER_DATA_DIR` | Override the job data directory. |

Source runs store models in `models/` and job data in `data/` by default. Packaged Windows builds store these beside the executable; packaged macOS builds use `~/Library/Application Support/Clipper`.

## Build and troubleshooting

The release workflow builds the frontend and packages the desktop app with `pyinstaller --noconfirm --clean clipper.spec` for Windows and Apple Silicon macOS. See [the workflow](.github/workflows/release.yml) for platform-specific dependencies and packaging steps.

- Run `python scripts/doctor.py` if models or hardware backends are missing.
- Check that `ffmpeg` and `ffprobe` are available on PATH for source runs.
- Confirm the backend is running on port 8000 if the development UI cannot connect.
- Inspect the job artifacts under `data/jobs/` and the application logs when a job fails.
