"""CPU-only presenter finishing: preserve speech, shorten long quiet gaps."""
import argparse
import audioop
from pathlib import Path
import subprocess
import tempfile
import wave

def finish(src, dst):
    with wave.open(str(src), "rb") as w:
        rate = w.getframerate()
        if w.getnchannels() != 1 or w.getsampwidth() != 2 or rate != 24000:
            raise ValueError("Expected 24 kHz mono PCM16 WAV")
        raw = w.readframes(w.getnframes())
    frame = rate // 50 * 2
    chunks = [raw[i:i + frame] for i in range(0, len(raw), frame)]
    quiet = [audioop.rms(c, 2) < 32768 * 10 ** (-42 / 20) for c in chunks]
    if not chunks or all(quiet):
        raise ValueError("No audible speech")
    out = []
    i = 0
    while i < len(chunks):
        if not quiet[i]:
            out.append(chunks[i])
            i += 1
            continue
        j = i + 1
        while j < len(chunks) and quiet[j]:
            j += 1
        if i == 0:
            out.extend(chunks[max(i, j - 6):j])
        elif j == len(chunks):
            out.extend(chunks[i:min(j, i + 9)])
        elif j - i > 25:
            out.extend(chunks[i:i + 7])
            out.extend(chunks[j - 7:j])
        else:
            out.extend(chunks[i:j])
        i = j
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td) / "trim.wav"
        with wave.open(str(tmp), "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(rate)
            w.writeframes(b"".join(out))
        subprocess.run([
            "ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-i", str(tmp),
            "-af", "highpass=f=65,equalizer=f=180:t=q:w=0.8:g=1,equalizer=f=2800:t=q:w=1:g=1.5,acompressor=threshold=0.1:ratio=2.5:attack=10:release=120:makeup=1,loudnorm=I=-14:TP=-1.5:LRA=7,aresample=24000,alimiter=limit=0.84:level=false",
            "-ar", "24000", "-ac", "1", "-c:a", "pcm_s16le", str(dst)
        ], check=True)
    with wave.open(str(dst), "rb") as w:
        print(f"Presenter audio: {len(raw) / (2 * rate):.2f}s -> {w.getnframes() / w.getframerate():.2f}s")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("source")
    parser.add_argument("output")
    args = parser.parse_args()
    finish(args.source, args.output)
