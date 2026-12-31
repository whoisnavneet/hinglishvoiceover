"""Single VoxCPM2 ending experiment. Never truncate speech to pass QA."""
import argparse
import contextlib
import io
import json
import math
import os
from pathlib import Path
import re
import tempfile
import time
import uuid
import zipfile
from voice_engine import lab_fresh_pair as pair
from voice_engine import lab_benchmark as vox
from voice_engine import lab_chatterbox as cb
from voice_engine.lab_cache import atomic_write, canonical, sha, wav_quality
from voice_engine.lab_stage import MAGIC, get_opaque_blob

# No spoken words changed; terminal punctuation requests declarative ending.
SCRIPT=pair.SCRIPT.rstrip("!")+"।"
SEED=pair.SEED
MIN_SECONDS=8.40
MAX_PATCHES=800
RATIO=12.0
MODULES=tuple(dict.fromkeys((*pair.MODULES,"voice_engine.lab_vox_ending")))

def raw_tail_quality(raw,rate):
    import wave
    import array
    with wave.open(io.BytesIO(raw),"rb") as f:
        if f.getframerate()!=rate or f.getnchannels()!=1 or f.getsampwidth()!=2: raise ValueError("Unexpected audio")
        samples=array.array("h",f.readframes(f.getnframes()))
    if not samples: raise ValueError("Empty audio")
    def window(milliseconds):
        s=samples[-max(1,round(rate*milliseconds/1000)):]
        rms=math.sqrt(sum((v/32768)**2 for v in s)/len(s))
        peak=max(abs(v)/32768 for v in s)
        return {"rms_dbfs":round(20*math.log10(max(rms,1e-9)),2),"peak_dbfs":round(20*math.log10(max(peak,1e-9)),2)}
    tail={"last_40ms":window(40),"last_80ms":window(80),"last_200ms":window(200),
          "last_sample_dbfs":round(20*math.log10(max(abs(samples[-1])/32768,1e-9)),2)}
    tail["tail_gate_pass"]=tail["last_80ms"]["rms_dbfs"]<=-45 and tail["last_40ms"]["peak_dbfs"]<=-30
    return tail

def generate(model_dir, run, reference_sha):
    import modal
    import torch
    from voxcpm import VoxCPM
    from voxcpm.model.utils import next_and_close
    start=time.monotonic()
    volume=modal.Volume.from_name(pair.VOLUME);volume.reload()
    modal.Volume.from_name(pair.VOX_CACHE).reload()
    path=pair.pair_dir(run)/"voxcpm2-ending.wav"
    if path.exists(): raise RuntimeError("Duplicate generation blocked")
    ref,data,_=vox.read_reference(pair.REFERENCE,"voxcpm2")
    if sha(data)!=reference_sha: raise RuntimeError("Reference changed")
    if not torch.cuda.is_available() or "T4" not in torch.cuda.get_device_name(0): raise RuntimeError("Expected T4")
    torch.set_num_threads(2); torch.cuda.reset_peak_memory_stats()
    with tempfile.TemporaryDirectory() as tmp, vox.GpuSampler() as sampler,torch.inference_mode(),open(os.devnull,"w") as sink,contextlib.redirect_stdout(sink),contextlib.redirect_stderr(sink):
        before=time.monotonic()
        local=Path(tmp)/"model";local.mkdir()
        for f in Path(model_dir).iterdir():
            if f.name!="config.json": (local/f.name).symlink_to(f.resolve())
        cfg=json.loads((Path(model_dir)/"config.json").read_text());cfg["dtype"]="float16"
        (local/"config.json").write_text(json.dumps(cfg))
        model=VoxCPM(str(local),enable_denoiser=False,optimize=False,device="cuda")
        tts=model.tts_model;rate=tts.sample_rate
        if rate!=48000: raise RuntimeError("Unexpected rate")
        patch_samples=tts.patch_size*tts._decode_chunk_size
        patch_seconds=patch_samples/rate
        if not .01<=patch_seconds<=.25:raise RuntimeError("Unexpected patch duration")
        min_patches=math.ceil(MIN_SECONDS/patch_seconds)-2
        token_count=len(tts.text_tokenizer(SCRIPT))
        effective_cap=min(int(token_count*RATIO+10),MAX_PATCHES)
        if effective_cap<=min_patches+5: raise RuntimeError("Insufficient generation cap")
        torch.cuda.synchronize();load=vox.secs(before)
        before=time.monotonic()
        prompt=tts.build_prompt_cache(reference_wav_path=str(ref));torch.cuda.synchronize();condition=vox.secs(before)
        before=time.monotonic()
        a,_,features=next_and_close(tts._generate_with_prompt_cache(target_text=SCRIPT,
            prompt_cache=prompt,cfg_value=2.,inference_timesteps=10,retry_badcase=False,
            retry_badcase_ratio_threshold=RATIO,max_len=MAX_PATCHES,min_len=min_patches,streaming=False,seed=SEED))
        torch.cuda.synchronize();synth=vox.secs(before)
        raw=vox.encode_pcm(a.squeeze().cpu().numpy(),rate)
        quality=wav_quality(raw,rate);tail=raw_tail_quality(raw,rate)
        generated_patches=int(features.shape[0])
        hit_cap=generated_patches>=effective_cap
        status="tail-pass-review-words" if tail["tail_gate_pass"] and not hit_cap else "rejected-active-tail-or-cap"
        atomic_write(path,raw)
        atomic_write(path.with_suffix(".json"),canonical({"sha256":sha(raw),"rate":rate,"quality":quality,"tail":tail,"status":status}))
        volume.commit()
    return {"status":status,"gpu_generated":1,"native_sample_rate":rate,
        "quality":quality,"tail":tail,"target_text_tokens":token_count,"generated_patches":generated_patches,
        "patch_seconds":patch_seconds,"min_patches":min_patches,"effective_cap":effective_cap,"hit_cap":hit_cap,
        "baseline_8_16s_inferred_patch_count":round(8.16/patch_seconds),
        "baseline_token_count_same_original_text":len(tts.text_tokenizer(pair.SCRIPT)),
        "baseline_effective_cap":min(int(len(tts.text_tokenizer(pair.SCRIPT))*6+10),600),
        "gpu_function_seconds":vox.secs(start),"load_seconds":load,"reference_seconds":condition,
        "synthesis_seconds":synth,"peak_allocated_vram_mib":round(torch.cuda.max_memory_allocated()/1048576,1),
        "peak_reserved_vram_mib":round(torch.cuda.max_memory_reserved()/1048576,1),
        "gpu_host_peak_rss_mib":vox.rss_mib(),**sampler.report()}

def seal(pem,run):
    import modal
    from cryptography.hazmat.primitives import hashes
    from cryptography.hazmat.primitives.asymmetric import padding
    from cryptography.hazmat.primitives.ciphers.aead import AESGCM
    public=cb.validate_public_key(pem)
    modal.Volume.from_name(pair.VOLUME).reload()
    p=pair.pair_dir(run)/"voxcpm2-ending.wav";raw=p.read_bytes();r=json.loads(p.with_suffix(".json").read_bytes())
    if r["sha256"]!=sha(raw) or wav_quality(raw,48000)!=r["quality"]: raise RuntimeError("Integrity failed")
    b=io.BytesIO()
    with zipfile.ZipFile(b,"w",compression=zipfile.ZIP_DEFLATED) as z:
        z.writestr("voxcpm2-ending.wav",raw)
    k=AESGCM.generate_key(bit_length=256);n=os.urandom(12)
    w=public.encrypt(k,padding.OAEP(mgf=padding.MGF1(algorithm=hashes.SHA256()),algorithm=hashes.SHA256(),label=None))
    return MAGIC+w+n+AESGCM(k).encrypt(n,b.getvalue(),b"techwestnews-voice-lab-comparison-v1")

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--public-key-blob",required=True);p.add_argument("--metrics",type=Path,required=True)
    p.add_argument("--sealed-output",type=Path,required=True);a=p.parse_args()
    if os.environ.get("GITHUB_ACTIONS")!="true" or os.environ.get("GITHUB_REF")!="refs/heads/voice-model-lab": p.error("Isolated branch only")
    if not re.fullmatch("[0-9a-f]{40}",a.public_key_blob):p.error("Invalid public key blob")
    for name in ("MODAL_TOKEN_ID","MODAL_TOKEN_SECRET"):
        if name in os.environ:os.environ[name]=os.environ[name].strip().strip(chr(34)+chr(39)).strip()
    import modal
    start=time.monotonic();run=uuid.uuid4().hex
    report={"status":"pending","actual_billed_cost_usd":None}
    common=dict(min_containers=0,max_containers=1,scaledown_window=2,retries=0,serialized=True)
    try:
        pem=get_opaque_blob(a.public_key_blob);lab=modal.Volume.from_name(pair.VOLUME)
        ci=modal.Image.debian_slim(python_version="3.11").pip_install("cryptography==45.0.7").add_local_python_source(*MODULES)
        app=modal.App("webline-vox-ending-preflight")
        check=app.function(image=ci,cpu=.25,memory=512,timeout=90,volumes={pair.LAB:lab},**common)(pair.inspect)
        with app.run():refsha=check.remote(pem,run)
        cache=modal.Volume.from_name(pair.VOX_CACHE)
        app=modal.App("webline-vox-ending-weights")
        img=modal.Image.debian_slim(python_version="3.11").pip_install("huggingface_hub==0.36.2").add_local_python_source(*MODULES)
        prepare=app.function(image=img,cpu=1,memory=2048,timeout=1200,startup_timeout=300,volumes={vox.VOX:cache},**common)(vox.prepare_vox_body)
        with app.run():model_dir,info=prepare.remote();report.update(info)
        app=modal.App("webline-vox-ending-t4")
        gpu=app.function(image=pair.image_for("voxcpm2").add_local_python_source("voice_engine.lab_vox_ending"),
            cpu=2,memory=20480,gpu="T4",timeout=240,startup_timeout=1200,volumes={pair.LAB:lab,vox.VOX:cache},**common)(generate)
        before=time.monotonic()
        with app.run(): report.update(gpu.remote(model_dir,run,refsha))
        report["gpu_app_wall_seconds"]=vox.secs(before)
        app=modal.App("webline-vox-ending-export")
        out=app.function(image=ci,cpu=.25,memory=512,timeout=90,volumes={pair.LAB:lab},**common)(seal)
        with app.run(): encrypted=out.remote(pem,run)
        atomic_write(a.sealed_output,encrypted)
    except Exception as e:
        report["status"]="failed";report["failure_type"]=type(e).__name__
        raise SystemExit("Ending experiment failed; no retries.") from None
    finally:
        report["runner_client_wall_seconds"]=vox.secs(start);atomic_write(a.metrics,canonical(report));print(json.dumps(report,indent=2))

if __name__=="__main__":main()
