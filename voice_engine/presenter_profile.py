"""Shared mastering profile for future TechWestNews news and Windows reels.

Both daily lanes use the approved VoxCPM2 HQ reference. Standalone Studio is unchanged.
"""
import json
import math
from pathlib import Path
import subprocess
import tempfile
import wave

PROFILE = "twn-voxcpm2-v1"
SPEED = 1.0  # natural VoxCPM2 pace, no artificial time stretching
TARGET_LUFS = -12.5
TARGET_PEAK_DB = -1.5
MAX_PEAK_DB = -1.0
TOLERANCE_LUFS = 1.0

def loudness_filter(target=TARGET_LUFS):
    return f"loudnorm=I={target}:TP={TARGET_PEAK_DB}:LRA=7"

def measure(path):
    r = subprocess.run(["ffmpeg", "-hide_banner", "-i", str(path),
                        "-af", loudness_filter()+":print_format=json",
                        "-f", "null", "-"], capture_output=True, text=True, check=True)
    q = json.loads(r.stderr[r.stderr.rfind("{"):r.stderr.rfind("}")+1])
    return float(q["input_i"]), float(q["input_tp"])

def loudness_ok(lufs, peak, target=TARGET_LUFS):
    return (target in (-14.0, TARGET_LUFS) and math.isfinite(lufs)
            and math.isfinite(peak) and abs(lufs-target)<=TOLERANCE_LUFS
            and peak<=MAX_PEAK_DB)

def master_merged(path):
    """Master the merged voice to target, maintaining exact sample timing."""
    path = Path(path)
    lufs, peak = measure(path)
    if not math.isfinite(lufs) or not math.isfinite(peak):
        raise ValueError("No measurable narration")
    if not loudness_ok(lufs, peak):
        gain = min(TARGET_LUFS-lufs, TARGET_PEAK_DB-peak)
        with tempfile.TemporaryDirectory(dir=path.parent) as temp:
            norm = Path(temp)/"normalized.wav"
            with wave.open(str(path),"rb") as src:
                params=src.getparams()[:4]
                rate,frames=src.getframerate(),src.getnframes()
            subprocess.run(["ffmpeg","-v","error","-y","-i",str(path),"-af",
                            f"volume={gain}dB","-c:a","pcm_s16le",str(norm)],check=True)
            lufs, peak=measure(norm)
            if not loudness_ok(lufs,peak):
                # On Vox clips different phrase dynamics can make linear gain
                # insufficient. Normalize at the merged level, with true-peak
                # headroom and exact output samples before caption alignment.
                measured=subprocess.run(["ffmpeg","-hide_banner","-i",str(path),"-af",
                    loudness_filter()+":print_format=json","-f","null","-"],
                    capture_output=True,text=True,check=True)
                j=json.loads(measured.stderr[measured.stderr.rfind("{"):measured.stderr.rfind("}")+1])
                af=loudness_filter()+":measured_I="+j["input_i"]+":measured_TP="+j["input_tp"]+":measured_LRA="+j["input_lra"]+":measured_thresh="+j["input_thresh"]+":offset="+j["target_offset"]+":linear=true"
                af+=f",aresample={rate},alimiter=limit=0.84:level=false:latency=true,apad,atrim=end_sample={frames}"
                subprocess.run(["ffmpeg","-v","error","-y","-i",str(path),"-af",af,
                                "-ar",str(rate),"-ac","1","-c:a","pcm_s16le",str(norm)],check=True)
                lufs,peak=measure(norm)
            with wave.open(str(norm),"rb") as dst:
                if dst.getparams()[:4]!=params:
                    raise ValueError("Mastering altered PCM timing or format")
            if not loudness_ok(lufs,peak):
                raise ValueError("Audio loudness or peak out of range")
            norm.replace(path)
    return {"integrated_lufs":lufs,"true_peak_db":peak,"target_lufs":TARGET_LUFS,
            "voice_profile":PROFILE,"voice_model":"VoxCPM2","synthesis_speed":SPEED}
