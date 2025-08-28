import io
import tempfile
from typing import Iterator, List

import numpy as np
import soundfile as sf
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from pydantic import BaseModel
from kokoro import KPipeline


pipeline = KPipeline(lang_code="a")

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
    return JSONResponse({"status": "ok"})


def _numpy_to_wav_bytes(audio_np: np.ndarray, sample_rate: int = 24000) -> bytes:
    buffer = io.BytesIO()
    # Use 16-bit PCM for broad compatibility and smaller size
    sf.write(buffer, audio_np, sample_rate, format="WAV", subtype="PCM_16")
    return buffer.getvalue()


def _multipart_chunk(headers: str, payload: bytes) -> bytes:
    return headers.encode("utf-8") + payload + b"\r\n"


@app.get("/v1/voices")
def voices_v1() -> JSONResponse:
    return JSONResponse({"voices": SUPPORTED_VOICES})


@app.post("/v1/tts")
def tts_v1(req: TTSRequest):
    text = (req.text or "").strip()
    if not text:
        raise HTTPException(status_code=400, detail="text is required")
    if len(text) > 10000:
        raise HTTPException(status_code=400, detail="text too long (max 10000 chars)")
    if req.voice not in SUPPORTED_VOICES:
        raise HTTPException(status_code=400, detail=f"unsupported voice: {req.voice}")

    if req.stream:
        boundary = "kokoro_boundary"

        def event_stream() -> Iterator[bytes]:
            index = 0
            for _, _, audio in pipeline(text, voice=req.voice):
                wav_bytes = _numpy_to_wav_bytes(audio, 24000)
                headers = (
                    f"--{boundary}\r\n"
                    f"Content-Type: audio/wav\r\n"
                    f"X-Index: {index}\r\n"
                    f"Content-Length: {len(wav_bytes)}\r\n\r\n"
                )
                yield _multipart_chunk(headers, wav_bytes)
                index += 1
            yield f"--{boundary}--\r\n".encode("utf-8")

        return StreamingResponse(
            event_stream(), media_type=f"multipart/mixed; boundary={boundary}"
        )

    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".wav")
    with sf.SoundFile(
        tmp.name, mode="w", samplerate=24000, channels=1, format="WAV", subtype="PCM_16"
    ) as out_file:
        for _, _, audio in pipeline(text, voice=req.voice):
            out_file.write(audio)
    return FileResponse(tmp.name, media_type="audio/wav", filename="speech.wav")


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
