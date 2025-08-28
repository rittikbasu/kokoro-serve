import io
import tempfile
from typing import Iterator, List
import json
import uuid
import time
import os
import sys
import threading

import numpy as np
import soundfile as sf
from fastapi import FastAPI, HTTPException, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from pydantic import BaseModel
import warnings
from kokoro import KPipeline

try:
    from kokoro import KModel
except Exception:
    KModel = None
try:
    import torch
except Exception:
    torch = None

# Suppress noisy Torch warnings originating from dependencies
warnings.filterwarnings(
    "ignore",
    category=UserWarning,
    module=r"torch\.nn\.modules\.rnn",
)
warnings.filterwarnings(
    "ignore",
    category=FutureWarning,
    module=r"torch\.nn\.utils\.weight_norm",
)


def _select_device() -> str:
    target = os.getenv("KOKORO_DEVICE", "").strip().lower()
    if torch is None:
        return "cpu"
    cuda_ok = getattr(torch, "cuda", None) and torch.cuda.is_available()
    mps_ok = (
        hasattr(torch, "backends")
        and getattr(torch.backends, "mps", None)
        and torch.backends.mps.is_available()
    )
    if target == "cuda" and cuda_ok:
        return "cuda"
    if target == "mps" and mps_ok:
        return "mps"
    if target == "cpu":
        return "cpu"
    # Auto-detect sensible default
    if sys.platform == "darwin" and mps_ok:
        return "mps"
    if cuda_ok:
        return "cuda"
    return "cpu"


CURRENT_DEVICE = "cpu"


def _init_pipeline() -> KPipeline:
    device = _select_device()
    global CURRENT_DEVICE
    CURRENT_DEVICE = device
    # Optionally cap CPU threads if requested
    if device == "cpu" and torch is not None:
        cpu_threads = os.getenv("CPU_THREADS")
        if cpu_threads:
            try:
                torch.set_num_threads(int(cpu_threads))
            except Exception:
                pass
    # Build model on device if possible
    if KModel is not None and device in ("cuda", "mps"):
        try:
            model = KModel().to(device)  # type: ignore
            model = model.eval()  # type: ignore
            return KPipeline(lang_code="a", model=model)
        except Exception:
            # Fall back to default CPU pipeline
            return KPipeline(lang_code="a")
    return KPipeline(lang_code="a")


pipeline = _init_pipeline()

SUPPORTED_VOICES: List[str] = [
    "af_heart",
    "af_nicole",
    "af_bella",
    "af_sky",
]


class TTSRequest(BaseModel):
    text: str
    voice: str = "af_heart"
    stream: bool = False
    timestamps: bool = False


app = FastAPI(title="Kokoro TTS Server", version="0.1.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
def health() -> JSONResponse:
    return JSONResponse({"status": "ok", "device": CURRENT_DEVICE})


def _warmup_once() -> None:
    try:
        # Run a tiny pass to load weights/JIT paths. Avoid producing large audio.
        for _ in pipeline("Warmup.", voice="af_heart"):
            break
    except Exception:
        pass


_warmup_once()


def _numpy_to_wav_bytes(audio_np: np.ndarray, sample_rate: int = 24000) -> bytes:
    buffer = io.BytesIO()
    # Use 16-bit PCM for broad compatibility and smaller size
    sf.write(buffer, audio_np, sample_rate, format="WAV", subtype="PCM_16")
    return buffer.getvalue()


def _multipart_chunk(headers: str, payload: bytes) -> bytes:
    return headers.encode("utf-8") + payload + b"\r\n"


def _extract_audio_np(audio_arr) -> np.ndarray:
    if audio_arr is None:
        return None
    if hasattr(audio_arr, "cpu"):
        return audio_arr.cpu().numpy()
    return audio_arr


PIPELINE_LOCK = threading.Lock()


def iterate_kokoro_outputs(text: str, voice: str):
    """
    This function yields dicts with audio_np, tokens (list of {text, whitespace, start, end}), samples, and duration_seconds from the Kokoro pipeline outputs.
    """
    # Serialize synthesis to avoid thread-safety issues in the shared pipeline
    with PIPELINE_LOCK:
        for item in pipeline(text, voice=voice):
            audio_np = _extract_audio_np(getattr(item, "audio", None))
            tokens_out = []
            for t in getattr(item, "tokens", []) or []:
                tokens_out.append(
                    {
                        "text": getattr(t, "text", ""),
                        "whitespace": getattr(t, "whitespace", ""),
                        "start": getattr(t, "start_ts", None),
                        "end": getattr(t, "end_ts", None),
                    }
                )

            if audio_np is None:
                continue
            samples = len(audio_np)
            yield {
                "audio_np": audio_np,
                "tokens": tokens_out,
                "samples": samples,
                "duration_seconds": samples / 24000.0,
            }


@app.get("/v1/voices")
def voices_v1() -> JSONResponse:
    return JSONResponse({"voices": SUPPORTED_VOICES})


@app.post("/v1/tts")
def tts_v1(req: TTSRequest, background_tasks: BackgroundTasks):
    text = (req.text or "").strip()
    if not text:
        raise HTTPException(status_code=400, detail="text is required")
    if len(text) > 10000:
        raise HTTPException(status_code=400, detail="text too long (max 10000 chars)")
    if req.voice not in SUPPORTED_VOICES:
        raise HTTPException(status_code=400, detail=f"unsupported voice: {req.voice}")

    if req.stream:
        request_id = str(uuid.uuid4())
        boundary = f"kokoro_{request_id}"

        def event_stream() -> Iterator[bytes]:
            index = 0
            # Optional JSON prelude
            prelude = {
                "request_id": request_id,
                "voice": req.voice,
                "sample_rate": 24000,
            }
            prelude_bytes = json.dumps(prelude).encode("utf-8")
            prelude_headers = (
                f"--{boundary}\r\n"
                f"Content-Type: application/json\r\n"
                f"Content-Length: {len(prelude_bytes)}\r\n\r\n"
            )
            yield _multipart_chunk(prelude_headers, prelude_bytes)
            try:
                for result in iterate_kokoro_outputs(text, req.voice):
                    if req.timestamps:
                        meta = {
                            "index": index,
                            "tokens": result["tokens"],
                            "samples": result["samples"],
                            "duration_seconds": result["duration_seconds"],
                        }
                        meta_bytes = json.dumps(meta).encode("utf-8")
                        meta_headers = (
                            f"--{boundary}\r\n"
                            f"Content-Type: application/json\r\n"
                            f"X-Index: {index}\r\n"
                            f"Content-Length: {len(meta_bytes)}\r\n\r\n"
                        )
                        yield _multipart_chunk(meta_headers, meta_bytes)

                    wav_bytes = _numpy_to_wav_bytes(result["audio_np"], 24000)
                    headers = (
                        f"--{boundary}\r\n"
                        f"Content-Type: audio/wav\r\n"
                        f"X-Index: {index}\r\n"
                        f"Content-Length: {len(wav_bytes)}\r\n\r\n"
                    )
                    yield _multipart_chunk(headers, wav_bytes)
                    index += 1
            except Exception as e:
                err = {"error": "synthesis_failed", "message": str(e)}
                err_bytes = json.dumps(err).encode("utf-8")
                err_headers = (
                    f"--{boundary}\r\n"
                    f"Content-Type: application/json\r\n"
                    f"Content-Length: {len(err_bytes)}\r\n\r\n"
                )
                yield _multipart_chunk(err_headers, err_bytes)
            finally:
                yield f"--{boundary}--\r\n".encode("utf-8")

        return StreamingResponse(
            event_stream(), media_type=f"multipart/mixed; boundary={boundary}"
        )

    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".wav")
    with sf.SoundFile(
        tmp.name, mode="w", samplerate=24000, channels=1, format="WAV", subtype="PCM_16"
    ) as out_file:
        total_samples = 0
        all_tokens = []
        offset_seconds = 0.0
        for result in iterate_kokoro_outputs(text, req.voice):
            out_file.write(result["audio_np"])
            if req.timestamps and result["tokens"]:
                for t in result["tokens"]:
                    # adjust timings to global timeline
                    start = (
                        t["start"] + offset_seconds if t["start"] is not None else None
                    )
                    end = t["end"] + offset_seconds if t["end"] is not None else None
                    all_tokens.append(
                        {
                            "text": t["text"],
                            "whitespace": t["whitespace"],
                            "start": start,
                            "end": end,
                        }
                    )
            total_samples += result["samples"]
            offset_seconds = total_samples / 24000.0

    if not req.timestamps:
        filename = f"{req.voice}_{int(time.time())}.wav"
        # Schedule temp file cleanup after response is sent
        background_tasks.add_task(os.remove, tmp.name)
        return FileResponse(
            tmp.name,
            media_type="audio/wav",
            filename=filename,
            background=background_tasks,
        )

    # Non-streaming with timestamps: return multipart with JSON metadata then WAV
    request_id = str(uuid.uuid4())
    boundary = f"kokoro_{request_id}"
    file_size = os.path.getsize(tmp.name)

    def nonstream_multipart() -> Iterator[bytes]:
        combined = {
            "request_id": request_id,
            "voice": req.voice,
            "sample_rate": 24000,
            "text_chars": len(text),
            "samples": total_samples,
            "duration_seconds": total_samples / 24000.0,
            "tokens": all_tokens,
        }
        combined_bytes = json.dumps(combined).encode("utf-8")
        yield _multipart_chunk(
            f"--{boundary}\r\nContent-Type: application/json\r\nContent-Length: {len(combined_bytes)}\r\n\r\n",
            combined_bytes,
        )

        filename = f"{req.voice}_{int(time.time())}.wav"
        yield (
            f'--{boundary}\r\nContent-Type: audio/wav\r\nContent-Disposition: attachment; filename="{filename}"\r\nContent-Length: {file_size}\r\n\r\n'.encode(
                "utf-8"
            )
        )
        with open(tmp.name, "rb") as f:
            while True:
                chunk = f.read(64 * 1024)
                if not chunk:
                    break
                yield chunk
        yield b"\r\n"
        yield f"--{boundary}--\r\n".encode("utf-8")

    # Cleanup temp file after streaming completes
    background_tasks.add_task(os.remove, tmp.name)
    return StreamingResponse(
        nonstream_multipart(),
        media_type=f"multipart/mixed; boundary={boundary}",
        background=background_tasks,
    )


@app.get("/")
def root() -> JSONResponse:
    return JSONResponse(
        {
            "name": "kokoro-serve",
            "endpoints": [
                "/health",
                "/v1/voices",
                "/v1/tts",
            ],
        }
    )
