# kokoro-serve

a tiny, fast tts server for kokoro. streams audio + gives you word level timestamps.

## why

- kokoro is tiny, sounds great and can run almost anywhere
- i needed a local tts api for my read aloud chrome extension

## quick start

```bash
# python 3.9+ recommended
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt

# start server (auto-detects mps on mac, cuda on linux if available; else cpu)
uvicorn server:app --host 127.0.0.1 --port 8000 --reload
```

then try health:

```bash
curl http://127.0.0.1:8000/health
```

## endpoints

- `GET /health` → `{ status: "ok", device: "mps|cuda|cpu" }`
- `GET /health` → `{ status, device, loaded, idle_unload_seconds, last_used_seconds_ago, active_synths }`
- `GET /v1/voices` → `{ voices: ["af_heart", "af_nicole", "af_bella", "af_sky"] }`
- `POST /v1/tts` → synthesize speech

  request:

  ```json
  {
    "text": "hello world. second sentence.",
    "voice": "af_bella",
    "stream": true,
    "timestamps": true
  }
  ```

### responses

- non-streaming, `timestamps=false` → a single `audio/wav` file.
- non-streaming, `timestamps=true` → 2-part `multipart/mixed`:
  1. json with `{ request_id, voice, sample_rate, text_chars, samples, duration_seconds, tokens }`
  2. `audio/wav` (full speech)
- streaming, `stream=true` → `multipart/mixed`:
  - first part: json prelude `{ request_id, voice, sample_rate }`
  - then for each chunk:
    - optional json `{ index, tokens, samples, duration_seconds }`
    - `audio/wav` for that chunk (has `x-index` header)

`tokens` are per-word timings like:

```json
{ "text": "hello", "whitespace": " ", "start": 0.37, "end": 0.72 }
```

use these for word-level highlighting.

## curl examples

- simple wav (no timestamps):

```bash
curl -s -X POST http://127.0.0.1:8000/v1/tts \
  -H 'content-type: application/json' \
  -d '{"text":"hello world","voice":"af_bella","stream":false,"timestamps":false}' \
  --output out.wav
```

- multipart with timestamps (json + wav):

```bash
curl -s -N -X POST http://127.0.0.1:8000/v1/tts \
  -H 'content-type: application/json' \
  -d '{"text":"hello world","voice":"af_bella","stream":false,"timestamps":true}' \
  --output resp.multipart
```

- streaming (save raw multipart):

```bash
curl -s -N -X POST http://127.0.0.1:8000/v1/tts \
  -H 'content-type: application/json' \
  -d '{"text":"first. second.","voice":"af_sky","stream":true,"timestamps":true}' \
  --output stream.multipart
```

## config (env vars)

- `KOKORO_DEVICE` (optional): `cpu` | `mps` | `cuda` (defaults to auto-detect)
- `CPU_THREADS` (optional): cap pytorch cpu threads, e.g. `4`
- `IDLE_UNLOAD_SECONDS` (optional): unload model after N idle seconds (default `300`, set `0` to disable)

## model load/unload

- lazy load on first `POST /v1/tts` (health `loaded` shows current state)
- if idle for `IDLE_UNLOAD_SECONDS`, the pipeline is freed (clears gpu mem if cuda)
- set `IDLE_UNLOAD_SECONDS=0` to keep the model resident

## concurrency

- the server uses a global lock around the shared pipeline. it’s the safest default so chunks/metadata never get mixed across requests. if you need more throughput later, run multiple processes or relax the lock.

## tests

- full smoke test:

```bash
python smoke_test.py
```

- run a single test:

```bash
python smoke_test.py health
python smoke_test.py stream_medium_print
python smoke_test.py nonstream_long_with_ts
python smoke_test.py stream_long_with_ts
```

these print device, ttfb, rtf (audio_duration / wall_time), counts, and a token sample.
