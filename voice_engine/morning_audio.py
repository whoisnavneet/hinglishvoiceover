"""Dual-track narration. Audio is generated from voice_script.txt only."""
import json, os, tempfile, re, subprocess, wave, shutil
from pathlib import Path
from voice_engine.reel import generate, merge
from voice_engine.hindi import hindi_text

def read(day, src=None):
    src=Path(src) if src is not None else Path("news")/day
    data=json.loads((src/"narration.json").read_text())
    parts=data["segments"]
    assert len(parts)==7
    voice=(src/"voice_script.txt").read_text().strip().split("\n\n")
    assert len(voice)==7
    for i,(p,v) in enumerate(zip(parts,voice)):
        assert hindi_text(v)==hindi_text(p["spoken"]), f"Voice mismatch {i}"
        p["spoken"]=hindi_text(v)
        assert " ".join(x[0] for x in p["mapping"])==p["text"]
        assert " ".join(x[1] for x in p["mapping"])==v
        assert all(x[0].split() and x[1].split() for x in p["mapping"])
        assert not re.search(r"[\u25a0\u25a1\ufffd]",p["text"])
        if 1<=i<=5: assert p["url"].startswith("https://")
    assert 145<=sum(len(v.split()) for v in voice)<=170
    assert 145<=sum(len(p["text"].split()) for p in parts)<=170
    return parts

def prepare(day):
    parts=read(day); src=Path("news")/day; out=Path("output")/day
    out.mkdir(parents=True,exist_ok=False)
    for n in ["narration.json","voice_script.txt","sources.txt","caption.txt"]:
        shutil.copy2(src/n,out/n)
    (out/"script.txt").write_text("\n\n".join(p["text"] for p in parts),encoding="utf-8")
    with tempfile.TemporaryDirectory() as d:
        tmp=Path(d)
        generate(parts,tmp)
        # Exact segment boundary samples after all per-segment finishing.
        times=merge(parts,tmp,out/"audio.wav")
    with wave.open(str(out/"audio.wav")) as f: duration=f.getnframes()/f.getframerate()
    assert abs(times[-1][1]-duration)<1/24000
    (out/"segments.json").write_text(json.dumps(times))
    # Measure integrated loudness, rather than assuming per-segment target.
    r=subprocess.run(["ffmpeg","-hide_banner","-i",str(out/"audio.wav"),"-af","loudnorm=I=-14:TP=-1.5:LRA=7:print_format=json","-f","null","-"],capture_output=True,text=True,check=True)
    loud=json.loads(r.stderr[r.stderr.rfind("{"):r.stderr.rfind("}")+1])
    (out/"audio-qc.json").write_text(json.dumps({"duration":duration,"integrated_lufs":float(loud["input_i"]),"true_peak_db":float(loud["input_tp"])},indent=2))
    if abs(float(loud["input_i"])+14)>1.0: raise RuntimeError("Merged loudness outside -14 +/-1 LUFS")
if __name__=="__main__": prepare(os.environ["EDITION"])
