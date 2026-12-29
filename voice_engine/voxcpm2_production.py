"""Shared news/Windows VoxCPM2 production adapter.

Uses the already-approved private HQ reference, pinned tested T4 runtime,
persistent model assets and exact segment checkpoints from the voice lab.
The runner downloads only synthesized segment results, never the reference.
"""
from concurrent.futures import ThreadPoolExecutor
import io
import json
import os
from pathlib import Path
import re
import subprocess
from types import SimpleNamespace
import wave

from voice_engine import lab_benchmark as runtime
from voice_engine.lab_cache import sha, wav_quality
from voice_engine.presenter_profile import loudness_filter

VOLUME="webline-voice-lab-private-v1"

def fetch_clip(volume,key):
    if not re.fullmatch(r"[a-f0-9]{64}",key):
        raise ValueError("Invalid checkpoint key")
    base=f"results/{key}"
    meta=json.loads(b"".join(volume.read_file(base+"/complete.json")))
    data=b"".join(volume.read_file(base+"/audio.wav"))
    if meta.get("key")!=key or meta.get("rate")!=48000 or meta.get("sha256")!=sha(data):
        raise ValueError("Private checkpoint digest mismatch")
    if wav_quality(data,48000)!=meta.get("quality"):
        raise ValueError("Private checkpoint WAV failed validation")
    return data

def synthesize(parts,seed=42,*,cache_only=False):
    if not isinstance(seed,int) or not 0<=seed<2**31:
        raise ValueError("Invalid seed")
    texts=[p["spoken"].strip() for p in parts]
    args=SimpleNamespace(engine="voxcpm2",reference="hq-raw",limit=len(texts),seed=seed,custom_texts=texts)
    runtime.spec(args.engine,"",args.limit,args.reference,texts)
    for name in ("MODAL_TOKEN_ID","MODAL_TOKEN_SECRET","HF_TOKEN"):
        if name in os.environ:
            os.environ[name]=os.environ[name].strip().strip(chr(34)+chr(39)).strip()
    import modal
    planned=runtime.run_plan(args,"")
    keys=planned["keys"]; missing=planned["missing"]
    if len(keys)!=len(texts): raise ValueError("Incomplete cache preflight")
    report={"voice_model":"VoxCPM2","segments_requested":len(keys),"segment_cache_hits":len(keys)-len(missing),
            "gpu_function_seconds":0,"gpu_generated":0}
    if missing:
        if cache_only: raise RuntimeError("Cache-only preflight found missing segments; no GPU started")
        report.update(runtime.run_gpu(args,"",keys,report))
    vol=modal.Volume.from_name(VOLUME)
    clips=[fetch_clip(vol,k) for k in keys]
    print("VoxCPM2 voice metrics:",json.dumps(report))
    return clips,report

def finish_clip(src,dst,*,tail_gap=False):
    """Keep approved natural pace/denoise; adapt to existing 24 kHz aligner."""
    # Target the already-requested louder presenter profile without stretching.
    filters="highpass=f=70,afftdn=nr=9:nf=-35:tn=1,"+loudness_filter()+",aresample=24000,alimiter=limit=0.84:level=false"
    subprocess.run(["ffmpeg","-v","error","-nostdin","-y","-i",str(src),"-af",filters,
                    "-ar","24000","-ac","1","-c:a","pcm_s16le",str(dst)],check=True)
    with wave.open(str(dst),"rb") as w:
        if w.getparams()[:3]!=(1,2,24000) or w.getnframes()<4800:
            raise ValueError("Invalid mastered voice segment")
        data=w.readframes(w.getnframes())
    if tail_gap:
        # The approved clip used 120 ms between groups, not a speech-rate change.
        with wave.open(str(dst),"wb") as out:
            out.setparams((1,2,24000,0,"NONE","not compressed"))
            out.writeframes(data+b"\0"*5760)

def generate(parts,tmp,*,seed=42,cache_only=False):
    tmp=Path(tmp)
    clips,report=synthesize(parts,seed,cache_only=cache_only)
    if len(clips)!=len(parts): raise ValueError("Missing voice segments")
    def master(i):
        src=tmp/f"{i}.wav"
        src.write_bytes(clips[i])
        finish_clip(src,tmp/f"{i}-final.wav",tail_gap=i+1<len(clips))
        src.unlink()
    with ThreadPoolExecutor(max_workers=min(3,os.cpu_count() or 1)) as pool:
        list(pool.map(master,range(len(clips))))
    return report
