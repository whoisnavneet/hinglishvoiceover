"""Private, content-addressed WAV checkpoints. Pure stdlib; no GPU imports."""
import array
import hashlib
import io
import json
import math
import os
from pathlib import Path
import sys
import tempfile
import wave

def sha(data):
    return hashlib.sha256(data).hexdigest()

def canonical(obj):
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()

def segment_key(engine, reference_sha, transcript_sha, text, seed, settings):
    return sha(canonical({"schema": 1, "engine": engine, "reference": reference_sha,
                          "transcript": transcript_sha, "text": text, "seed": seed,
                          "settings": settings}))

def wav_quality(data, rate):
    with wave.open(io.BytesIO(data), "rb") as w:
        if (w.getnchannels(), w.getsampwidth(), w.getframerate(), w.getcomptype()) != (1, 2, rate, "NONE"):
            raise ValueError("Unexpected WAV encoding")
        frames = w.getnframes()
        if not rate // 2 <= frames <= rate * 45:
            raise ValueError("Invalid sample duration")
        raw = w.readframes(frames)
        if len(raw) != frames * 2:
            raise ValueError("Truncated WAV")
    samples = array.array("h", raw)
    if sys.byteorder != "little":
        samples.byteswap()
    peak = max(abs(x) for x in samples)
    if peak < 128 or peak >= 32767:
        raise ValueError("Silent or clipped output")
    rms = math.sqrt(sum(x*x for x in samples)/len(samples))
    step=rate//10
    voiced=sum(max(abs(x) for x in samples[i:i+step]) > 328 for i in range(0,frames,step))
    fraction=voiced/math.ceil(frames/step)
    if fraction < .35 or rms < 65:
        raise ValueError("Mostly silent output")
    return {"seconds": round(frames/rate,3),
            "peak_dbfs": round(20*math.log10(peak/32768),2),
            "rms_dbfs": round(20*math.log10(rms/32768),2),
            "active_fraction": round(fraction,3)}

def atomic_write(path, contents):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        tmp.write(contents)
        tmp.flush()
        os.fsync(tmp.fileno())
    try:
        os.replace(tmp.name,path)
    finally:
        Path(tmp.name).unlink(missing_ok=True)

def read_checkpoint(root, key, rate):
    try:
        base=Path(root)/key
        meta=json.loads((base/"complete.json").read_text())
        data=(base/"audio.wav").read_bytes()
        if meta["key"] != key or meta["sha256"] != sha(data) or meta["rate"] != rate:
            return None
        quality=wav_quality(data,rate)
        if quality != meta["quality"]:
            return None
        return quality
    except (OSError, ValueError, KeyError, EOFError, wave.Error, TypeError):
        return None

def write_checkpoint(root, key, rate, data):
    quality=wav_quality(data,rate)
    base=Path(root)/key
    atomic_write(base/"audio.wav",data)
    atomic_write(base/"complete.json",canonical({"key":key,"sha256":sha(data),"rate":rate,"quality":quality}))
    return quality

def plan(root, keys, rate):
    return [i for i,key in enumerate(keys) if read_checkpoint(root,key,rate) is None]
