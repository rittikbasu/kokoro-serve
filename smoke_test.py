import json
import re
import sys
import time
from typing import Tuple, List, Iterator, Optional

import requests


BASE = "http://127.0.0.1:8000"


def split_multipart(raw: bytes) -> Tuple[bytes, List[Tuple[str, bytes]]]:
    m = re.match(rb"--([^\r\n]+)", raw)
    assert m, "No boundary found"
    boundary = b"--" + m.group(1)
    parts = []
    for p in raw.split(boundary):
        p = p.strip()
        if not p or p == b"--":
            continue
        head, body = p.split(b"\r\n\r\n", 1)
        head_txt = head.decode("utf-8", "ignore")
        parts.append((head_txt, body))
    return boundary, parts


def iter_multipart_stream(resp: requests.Response) -> Iterator[Tuple[str, bytes]]:
    """Yield (headers_text, body_bytes) for each part from a streamed multipart response."""
    raw = resp.raw
    # Read first boundary line
    first = raw.readline()
    assert first.startswith(b"--"), "Bad multipart start"
    boundary = first.strip()
    while True:
        headers: List[bytes] = []
        # Collect headers until blank line
        while True:
            line = raw.readline()
            if not line:
                return
            if line in (b"\r\n", b"\n"):
                break
            headers.append(line.rstrip(b"\r\n"))
        if not headers:
            return
        head_txt = b"\n".join(headers).decode("utf-8", "ignore")
        m = re.search(r"Content-Length:\s*(\d+)", head_txt, re.IGNORECASE)
        assert m, f"Missing Content-Length in part: {head_txt}"
        to_read = int(m.group(1))
        body = raw.read(to_read)
        # trailing CRLF
        _ = raw.read(2)
        yield head_txt, body
        # Next boundary or end
        nxt = raw.readline()
        if not nxt:
            return
        if nxt.strip().endswith(b"--"):
            return
        assert nxt.strip() == boundary, "Boundary mismatch"


def expect_json_part(parts, idx):
    head, body = parts[idx]
    assert "application/json" in head, f"Part {idx} is not JSON: {head}"
    payload = body.rsplit(b"\r\n", 1)[0]
    return json.loads(payload.decode("utf-8"))


def expect_wav_part(parts, idx):
    head, body = parts[idx]
    assert "audio/wav" in head, f"Part {idx} is not audio/wav: {head}"
    audio = body.rsplit(b"\r\n", 1)[0]
    assert len(audio) > 44, "WAV too small"
    return audio


def test_health():
    r = requests.get(f"{BASE}/health")
    js = r.json()
    assert r.status_code == 200 and js.get("status") == "ok"
    device = js.get("device", "unknown")
    print("health: OK", f"device={device}")


def test_voices():
    r = requests.get(f"{BASE}/v1/voices")
    js = r.json()
    assert r.status_code == 200 and "voices" in js and len(js["voices"]) > 0
    print("voices: OK", js["voices"])


def test_nonstream_no_ts():
    payload = {
        "text": "Hello world.",
        "voice": "af_heart",
        "stream": False,
        "timestamps": False,
    }
    r = requests.post(f"{BASE}/v1/tts", json=payload)
    assert r.status_code == 200
    # For no timestamps it should be a single WAV
    assert r.headers.get("content-type", "").startswith(
        "audio/wav"
    ), "Expected WAV response"
    assert len(r.content) > 44
    print("non-streaming (no timestamps): OK")


def test_nonstream_with_ts():
    payload = {
        "text": "Hello world.",
        "voice": "af_heart",
        "stream": False,
        "timestamps": True,
    }
    r = requests.post(f"{BASE}/v1/tts", json=payload)
    assert r.status_code == 200 and r.headers.get("content-type", "").startswith(
        "multipart/mixed"
    )
    boundary, parts = split_multipart(r.content)
    js = expect_json_part(parts, 0)
    assert js.get("voice") == "af_heart" and isinstance(js.get("tokens"), list)
    wav = expect_wav_part(parts, 1)
    print("non-streaming (timestamps): OK", f"tokens={len(js.get('tokens',[]))}")


def test_stream_with_ts():
    payload = {
        "text": "Hello world. Second sentence.",
        "voice": "af_sky",
        "stream": True,
        "timestamps": True,
    }
    r = requests.post(f"{BASE}/v1/tts", json=payload)
    assert r.status_code == 200 and r.headers.get("content-type", "").startswith(
        "multipart/mixed"
    )
    _, parts = split_multipart(r.content)
    # part 0 json prelude
    pre = expect_json_part(parts, 0)
    # then pairs of meta JSON (optional) + audio
    # tolerate either [prelude, audio] or [prelude, meta, audio]
    audio_parts = [i for i, (h, _) in enumerate(parts) if "audio/wav" in h]
    assert len(audio_parts) >= 1
    # ensure any JSON meta before audio includes tokens if present
    for i in range(1, min(3, len(parts))):
        if "application/json" in parts[i][0]:
            _ = expect_json_part(parts, i)
    print("streaming (timestamps): OK", f"audio_parts={len(audio_parts)}")


def gen_long_text(n: int = 60) -> str:
    base = (
        "Once upon a time, in a land far away, there was a village near the forest. "
        "People told stories under the old oak tree and watched the golden sunrise. "
    )
    return " ".join([f"{i+1}. {base}" for i in range(n)])


def assert_tokens_monotonic(tokens: List[dict]):
    last_end = -1.0
    for t in tokens:
        s = t.get("start")
        e = t.get("end")
        if s is None or e is None:
            continue
        assert s <= e, f"token has start > end: {t}"
        assert s >= last_end - 1e-6, f"non-monotonic at {t}"
        last_end = e
    return last_end


def test_nonstream_long_with_ts():
    text = gen_long_text(40)
    payload = {"text": text, "voice": "af_bella", "stream": False, "timestamps": True}
    t0 = time.time()
    r = requests.post(f"{BASE}/v1/tts", json=payload)
    assert r.status_code == 200 and r.headers.get("content-type", "").startswith(
        "multipart/mixed"
    )
    _, parts = split_multipart(r.content)
    meta = expect_json_part(parts, 0)
    wav = expect_wav_part(parts, 1)
    tokens = meta.get("tokens", [])
    assert len(tokens) > 10, "too few tokens for long text"
    last_end = assert_tokens_monotonic(tokens)
    dur = float(meta.get("duration_seconds", 0))
    assert dur > 0 and last_end <= dur + 0.25, "timestamps exceed duration"
    elapsed = time.time() - t0
    rtf = dur / elapsed if elapsed > 0 else 0
    print(
        "non-streaming (long, timestamps): OK",
        f"tokens={len(tokens)} dur~{dur:.2f}s elapsed={elapsed:.2f}s rtf={rtf:.2f}x",
    )


def test_stream_long_with_ts():
    text = gen_long_text(40)
    payload = {"text": text, "voice": "af_sky", "stream": True, "timestamps": True}
    t0 = time.time()
    r = requests.post(f"{BASE}/v1/tts", json=payload, stream=True)
    assert r.status_code == 200 and r.headers.get("content-type", "").startswith(
        "multipart/mixed"
    )
    ttfb: Optional[float] = None
    total_chunks = 0
    total_tokens = 0
    total_duration = 0.0
    # First part is prelude
    parts_iter = iter_multipart_stream(r)
    head, body = next(parts_iter)
    assert "application/json" in head
    for head, body in parts_iter:
        if "application/json" in head:
            meta = json.loads(body.decode("utf-8"))
            if "index" in meta:
                total_duration += float(meta.get("duration_seconds", 0.0))
                toks = meta.get("tokens", [])
                total_tokens += len(toks)
                assert_tokens_monotonic(toks)
        elif "audio/wav" in head:
            if ttfb is None:
                ttfb = time.time() - t0
            total_chunks += 1
    elapsed = time.time() - t0
    assert total_chunks >= 1
    rtf = (total_duration / elapsed) if elapsed > 0 else 0
    print(
        "streaming (long, timestamps): OK",
        f"chunks={total_chunks} ttfb={ttfb:.2f}s rtf={rtf:.2f}x tokens={total_tokens}",
    )


def test_stream_medium_print():
    """Stream a medium text and print token timestamps as each chunk arrives."""
    text = (
        "This is a medium-sized streaming test. It contains a couple of sentences so that "
        "the model yields more than one chunk. We will print word timestamps as they arrive."
    )
    payload = {"text": text, "voice": "af_bella", "stream": True, "timestamps": True}
    t0 = time.time()
    r = requests.post(f"{BASE}/v1/tts", json=payload, stream=True)
    assert r.status_code == 200 and r.headers.get("content-type", "").startswith(
        "multipart/mixed"
    )
    parts_iter = iter_multipart_stream(r)
    head, body = next(parts_iter)
    assert "application/json" in head
    print("prelude:", json.loads(body.decode("utf-8")))
    for head, body in parts_iter:
        if "application/json" in head:
            meta = json.loads(body.decode("utf-8"))
            if "index" in meta:
                idx = meta.get("index")
                toks = meta.get("tokens", [])
                print(f"chunk {idx} tokens ({len(toks)}):")
                for t in toks:
                    s = t.get("start")
                    e = t.get("end")
                    print(
                        f"  {t.get('text')} [{s:.2f},{e:.2f}]"
                        if s is not None and e is not None
                        else f"  {t.get('text')}"
                    )
        elif "audio/wav" in head:
            pass
    print("streaming (medium): DONE in", f"{time.time()-t0:.2f}s")


def test_bad_requests():
    # empty text
    r = requests.post(f"{BASE}/v1/tts", json={"text": " ", "voice": "af_heart"})
    assert r.status_code == 400
    # invalid voice
    r = requests.get(f"{BASE}/v1/voices")  # sanity endpoint still up
    assert r.status_code == 200 and "voices" in r.json()
    r = requests.post(f"{BASE}/v1/tts", json={"text": "Hello", "voice": "not_a_voice"})
    assert r.status_code == 400
    # too long text
    long_text = "x" * 10050
    r = requests.post(f"{BASE}/v1/tts", json={"text": long_text, "voice": "af_heart"})
    assert r.status_code == 400
    print("bad requests: OK")


if __name__ == "__main__":
    tests = {
        "health": test_health,
        "voices": test_voices,
        "nonstream_no_ts": test_nonstream_no_ts,
        "nonstream_with_ts": test_nonstream_with_ts,
        "stream_with_ts": test_stream_with_ts,
        "nonstream_long_with_ts": test_nonstream_long_with_ts,
        "stream_long_with_ts": test_stream_long_with_ts,
        "stream_medium_print": test_stream_medium_print,
        "bad_requests": test_bad_requests,
    }
    sel = sys.argv[1:]
    try:
        if sel:
            for name in sel:
                fn = tests.get(name)
                assert fn, f"Unknown test: {name}"
                fn()
        else:
            test_health()
            test_voices()
            test_nonstream_no_ts()
            test_nonstream_with_ts()
            test_stream_with_ts()
            test_nonstream_long_with_ts()
            test_stream_long_with_ts()
            test_bad_requests()
            print("ALL OK")
    except AssertionError as e:
        print("FAILED:", e)
        sys.exit(1)
