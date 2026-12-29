"""Windows explainer narration: reuse the existing verified personal voice engine."""
from pathlib import Path
import datetime as dt
import hashlib
import json
import os
import re
import shutil
import subprocess
import tempfile
import wave

def digest(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()

def script_groups(path, expected):
    p=Path(path)
    if digest(p)!=expected:
        raise ValueError("Finalized script digest changed")
    script=p.read_text(encoding="utf-8").strip()
    groups=[s.strip().replace("\n"," ") for s in re.split(r"\n\s*\n",script) if s.strip()]
    if not 2<=len(groups)<=10 or any(not g or len(g)>500 for g in groups):
        raise ValueError("Use 2–10 short, blank-line-separated narration groups")
    if not 30<=len(script.split())<=170 or len(script)>1800:
        raise ValueError("Provide a concise explainer script")
    if any(not re.search(r"[\u0900-\u097f]",g) for g in groups):
        raise ValueError("Every narration group must contain phonetic Hindi")
    return [{"spoken":g} for g in groups]

def main():
    from voice_engine.reel import generate, merge
    day=os.environ["EDITION"]
    if dt.date.fromisoformat(day).isoformat()!=day:
        raise ValueError("Invalid edition")
    src=Path("windows")/day; target=Path(os.environ["RUNNER_TEMP"])/"windows-explainer-audio"
    expected=os.environ["SCRIPT_SHA"]
    parts=script_groups(src/"script.txt",expected)
    target.mkdir(exist_ok=False)
    with tempfile.TemporaryDirectory() as scratch:
        tmp=Path(scratch)
        generate(parts,tmp)
        times=merge(parts,tmp,target/"audio.wav")
    # Preserve exactly the original mastered narration. No new video or second
    # voice generation; segment timing aids the external Claude renderer.
    with wave.open(str(target/"audio.wav"),"rb") as f:
        if f.getparams()[:3]!=(1,2,24000): raise ValueError("Invalid PCM")
        duration=f.getnframes()/f.getframerate()
    if abs(times[-1][1]-duration)>1/24000: raise ValueError("Timing mismatch")
    if not 15<=duration<=90: raise ValueError("Unexpected explainer duration")
    r=subprocess.run(["ffmpeg","-hide_banner","-i",str(target/"audio.wav"),"-af","loudnorm=I=-14:TP=-1.5:LRA=7:print_format=json","-f","null","-"],capture_output=True,text=True,check=True)
    q=json.loads(r.stderr[r.stderr.rfind("{"):r.stderr.rfind("}")+1])
    if float(q["input_tp"])>-0.5 or float(q["input_i"])<-27:
        raise ValueError("Clipping or abnormally quiet audio")
    shutil.copy2(src/"script.txt",target/"script.txt")
    shutil.copy2(src/"sources.txt",target/"sources.txt")
    (target/"timing.json").write_text(json.dumps(times,separators=(",",":")))
    (target/"manifest.json").write_text(json.dumps({
        "edition":day,"kind":"windows","script_sha256":expected,"audio_sha256":digest(target/"audio.wav"),
        "sources_sha256":digest(target/"sources.txt"),"timing_sha256":digest(target/"timing.json"),
        "duration_seconds":duration,"integrated_lufs":float(q["input_i"]),"true_peak_db":float(q["input_tp"]),
        "format":"mono PCM16 24000 Hz","groups":len(parts)
    },indent=2))
if __name__=="__main__":
    main()
