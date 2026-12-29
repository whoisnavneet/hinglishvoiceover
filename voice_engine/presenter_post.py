"""CPU-only presenter finishing: preserve speech, shorten long quiet gaps."""
import argparse
import audioop
import subprocess
import wave

from voice_engine.presenter_profile import loudness_filter

def finish(src, dst, *, energetic=False):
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
    # Twenty-millisecond chunks: leave breaths and short natural pauses intact.
    lead, tail, threshold, half_gap = (5, 7, 22, 6) if energetic else (6, 9, 25, 7)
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
            out.extend(chunks[max(i, j - lead):j])
        elif j == len(chunks):
            out.extend(chunks[i:min(j, i + tail)])
        elif j - i > threshold:
            out.extend(chunks[i:i + half_gap])
            out.extend(chunks[j - half_gap:j])
        else:
            out.extend(chunks[i:j])
        i = j
    # Only the GitHub reel paths opt into the brighter, more assertive profile.
    # Standalone Studio keeps its existing sound exactly.
    filters = (
        "highpass=f=65,equalizer=f=180:t=q:w=0.8:g=1,"
        "equalizer=f=2800:t=q:w=1:g=2.2,"
        "acompressor=threshold=0.09:ratio=3:attack=10:release=100:makeup=1,"
        + loudness_filter() + ",aresample=24000,alimiter=limit=0.84:level=false"
        if energetic else
        "highpass=f=65,equalizer=f=180:t=q:w=0.8:g=1,equalizer=f=2800:t=q:w=1:g=1.5,acompressor=threshold=0.1:ratio=2.5:attack=10:release=120:makeup=1,loudnorm=I=-14:TP=-1.5:LRA=7,aresample=24000,alimiter=limit=0.84:level=false"
    )
    # Bypass the temporary trimmed WAV and feed identical PCM to FFmpeg.
    subprocess.run([
        "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
        "-f", "s16le", "-ar", "24000", "-ac", "1", "-i", "pipe:0",
        "-af", filters,
        "-ar", "24000", "-ac", "1", "-c:a", "pcm_s16le", str(dst)
    ], input=b"".join(out), check=True)
    with wave.open(str(dst), "rb") as w:
        print(f"Presenter audio: {len(raw) / (2 * rate):.2f}s -> {w.getnframes() / w.getframerate():.2f}s")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("source")
    parser.add_argument("output")
    args = parser.parse_args()
    finish(args.source, args.output)
