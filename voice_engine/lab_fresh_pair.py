"""Fresh A/B test only. Same private reference, script, seed, host/GPU limits,
checkpoint validation and sealed export. Model-specific sampling is intentionally
native, not falsely equated. No prior output is reused."""
import argparse
import contextlib
import io
import json
import os
from pathlib import Path
import random
import re
import tempfile
import time
import uuid
import zipfile

from voice_engine import lab_benchmark as vox
from voice_engine import lab_chatterbox as cb
from voice_engine.lab_cache import atomic_write, canonical, sha, wav_quality
from voice_engine.lab_stage import MAGIC, get_opaque_blob

SCRIPT = "रुकिए! अगर आपका लैपटॉप धीमा है, तो Windows 11 का Task Manager खोलिए। सिर्फ़ ज़रूरी Startup Apps चालू रखिए, और फ़र्क खुद देखिए!"
SEED = 42
REFERENCE = "hq-raw"
LAB = vox.LAB
VOLUME = cb.VOLUME
MODULES=("voice_engine.lab_fresh_pair","voice_engine.lab_chatterbox",
         "voice_engine.lab_benchmark","voice_engine.lab_cache","voice_engine.lab_stage",
         "voice_engine.indicf5_benchmark")
VOX_CACHE = "webline-voxcpm2-cache-v1"

def pair_dir(pair):
    if not re.fullmatch("[0-9a-f]{32}",pair): raise ValueError("Invalid fresh pair")
    return Path(LAB)/"fresh-pairs"/pair

def inspect(pem,pair):
    import modal
    cb.validate_public_key(pem)
    modal.Volume.from_name(VOLUME).reload()
    if pair_dir(pair).exists(): raise RuntimeError("Fresh pair already exists")
    _,data,_=vox.read_reference(REFERENCE,"voxcpm2")
    return sha(data)

def run_one(model_name,model_dir,pair,reference_sha):
    import modal
    import numpy as np
    import torch
    start=time.monotonic()
    volume=modal.Volume.from_name(VOLUME)
    volume.reload()
    modal.Volume.from_name(VOX_CACHE if model_name=="voxcpm2" else cb.WEIGHTS).reload()
    ref,data,_=vox.read_reference(REFERENCE,"voxcpm2")
    if sha(data)!=reference_sha: raise RuntimeError("Reference changed")
    target=pair_dir(pair)/(model_name+".wav")
    if target.exists(): raise RuntimeError("Duplicate generation blocked")
    if not torch.cuda.is_available() or "T4" not in torch.cuda.get_device_name(0):
        raise RuntimeError("Expected T4")
    torch.set_num_threads(2)
    torch.cuda.reset_peak_memory_stats()
    random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED); torch.cuda.manual_seed_all(SEED)
    with tempfile.TemporaryDirectory() as tmp, vox.GpuSampler() as sampler, torch.inference_mode(), open(os.devnull,"w") as sink, contextlib.redirect_stdout(sink), contextlib.redirect_stderr(sink):
        before=time.monotonic()
        if model_name=="voxcpm2":
            from voxcpm import VoxCPM
            from voxcpm.model.utils import next_and_close
            local=Path(tmp)/"model";local.mkdir()
            for f in Path(model_dir).iterdir():
                if f.name!="config.json": (local/f.name).symlink_to(f.resolve())
            cfg=json.loads((Path(model_dir)/"config.json").read_text());cfg["dtype"]="float16"
            (local/"config.json").write_text(json.dumps(cfg))
            model=VoxCPM(str(local),enable_denoiser=False,optimize=False,device="cuda")
            rate=model.tts_model.sample_rate
        elif model_name=="chatterbox-v3":
            from chatterbox.mtl_tts import ChatterboxMultilingualTTS
            model=ChatterboxMultilingualTTS.from_local(model_dir, device="cuda",t3_model="v3")
            rate=model.sr
        else: raise ValueError("Unsupported engine")
        torch.cuda.synchronize(); load=vox.secs(before)
        before=time.monotonic()
        if model_name=="voxcpm2":
            prompt=model.tts_model.build_prompt_cache(reference_wav_path=str(ref))
        else:
            model.prepare_conditionals(str(ref),exaggeration=.5)
        torch.cuda.synchronize(); condition=vox.secs(before)
        before=time.monotonic()
        if model_name=="voxcpm2":
            a,_,_=next_and_close(model.tts_model._generate_with_prompt_cache(target_text=SCRIPT,
                prompt_cache=prompt,cfg_value=2.,inference_timesteps=10,retry_badcase=False,max_len=600,streaming=False,seed=SEED))
        else:
            a=model.generate(SCRIPT,language_id="hi",exaggeration=.5,cfg_weight=.5,temperature=.8,repetition_penalty=1.2,min_p=.05,top_p=1.)
        torch.cuda.synchronize(); synth=vox.secs(before)
        if rate!=(48000 if model_name=="voxcpm2" else 24000): raise RuntimeError("Unexpected native sample rate")
        raw=vox.encode_pcm(a.squeeze().cpu().numpy(),rate)
        quality=wav_quality(raw,rate)
        atomic_write(target,raw)
        atomic_write(target.with_suffix(".json"),canonical({"sha256":sha(raw),"rate":rate,"quality":quality}))
        volume.commit()
    return {"gpu_generated":1,"gpu_function_seconds":vox.secs(start),"load_seconds":load,
            "reference_seconds":condition,"synthesis_seconds":synth,"synthesis_realtime_factor":round(synth/quality["seconds"],3),
            "quality":quality,"native_sample_rate":rate,"gpu_host_peak_rss_mib":vox.rss_mib(),
            "peak_allocated_vram_mib":round(torch.cuda.max_memory_allocated()/1048576,1),
            "peak_reserved_vram_mib":round(torch.cuda.max_memory_reserved()/1048576,1),**sampler.report()}

def export_pair(pem,pair):
    import modal
    from cryptography.hazmat.primitives import hashes
    from cryptography.hazmat.primitives.asymmetric import padding
    from cryptography.hazmat.primitives.ciphers.aead import AESGCM
    public=cb.validate_public_key(pem)
    modal.Volume.from_name(VOLUME).reload()
    buf=io.BytesIO(); summary={}
    with zipfile.ZipFile(buf,"w",compression=zipfile.ZIP_DEFLATED) as package:
        for name,rate in (("voxcpm2",48000),("chatterbox-v3",24000)):
            p=pair_dir(pair)/(name+".wav"); raw=p.read_bytes(); record=json.loads(p.with_suffix(".json").read_bytes())
            quality=wav_quality(raw,rate)
            if record!={"sha256":sha(raw),"rate":rate,"quality":quality}: raise RuntimeError("Fresh pair integrity failed")
            package.writestr(name+".wav",raw);summary[name]=quality
    k=AESGCM.generate_key(bit_length=256);n=os.urandom(12)
    w=public.encrypt(k,padding.OAEP(mgf=padding.MGF1(algorithm=hashes.SHA256()),algorithm=hashes.SHA256(),label=None))
    return MAGIC+w+n+AESGCM(k).encrypt(n,buf.getvalue(),b"techwestnews-voice-lab-comparison-v1"),summary

def image_for(engine):
    import modal
    if engine=="voxcpm2":
        return (modal.Image.debian_slim(python_version="3.11").apt_install("git","ffmpeg","libsndfile1")
          .pip_install("torch==2.8.0","torchaudio==2.8.0","transformers==4.56.2","huggingface_hub==0.36.2",
            "numpy==1.26.4","librosa==0.11.0","soundfile==0.13.1","einops==0.8.1","pydantic==2.11.7","safetensors==0.6.2","tqdm==4.67.1")
          .run_commands("python -m pip install --no-deps git+https://github.com/OpenBMB/VoxCPM.git@"+vox.VOX_SOURCE,
              "python -c 'from voxcpm import VoxCPM; import torch; print(torch.__version__)'")
          .env({"HF_HOME":vox.VOX,"HF_HUB_DISABLE_TELEMETRY":"1"}).add_local_python_source(*MODULES))
    return (modal.Image.debian_slim(python_version="3.11").apt_install("git","ffmpeg","libsndfile1")
          .pip_install("torch==2.6.0","torchaudio==2.6.0","numpy==1.26.4","librosa==0.11.0","transformers==5.2.0",
            "huggingface_hub==1.4.1","diffusers==0.29.0","conformer==0.3.2","safetensors==0.5.3","s3tokenizer==0.3.0",
            "spacy-pkuseg==1.0.1","pykakasi==2.3.0","pyloudnorm","omegaconf","soundfile==0.13.1",
            "resemble-perth @ git+https://github.com/resemble-ai/Perth.git@"+cb.PERTH_SOURCE)
          .run_commands("python -m pip install --no-deps git+https://github.com/resemble-ai/chatterbox.git@"+cb.SOURCE,
            "python -c 'from chatterbox.mtl_tts import ChatterboxMultilingualTTS; import torch; assert torch.__version__.startswith(\"2.6.0\")'")
          .env({"HF_HOME":cb.CACHE,"HF_HUB_OFFLINE":"1","HF_HUB_DISABLE_TELEMETRY":"1"}).add_local_python_source(*MODULES))

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--public-key-blob",required=True);p.add_argument("--metrics",type=Path,required=True)
    p.add_argument("--sealed-output",type=Path,required=True);a=p.parse_args()
    if os.environ.get("GITHUB_ACTIONS")!="true" or os.environ.get("GITHUB_REF")!="refs/heads/voice-model-lab": p.error("Isolated branch only")
    if not re.fullmatch("[0-9a-f]{40}",a.public_key_blob):p.error("Invalid public key blob")
    for name in ("MODAL_TOKEN_ID","MODAL_TOKEN_SECRET"):
        if name in os.environ: os.environ[name]=os.environ[name].strip().strip(chr(34)+chr(39)).strip()
    import modal
    start=time.monotonic()
    report={"status":"pending","fresh":True,"paired":True,"actual_billed_cost_usd":None,"engines":{}}
    pair=uuid.uuid4().hex
    common=dict(min_containers=0,max_containers=1,scaledown_window=2,retries=0,serialized=True)
    try:
        pem=get_opaque_blob(a.public_key_blob);lab=modal.Volume.from_name(VOLUME)
        cpu_img=modal.Image.debian_slim(python_version="3.11").pip_install("cryptography==45.0.7").add_local_python_source(*MODULES)
        app=modal.App("webline-fresh-pair-preflight")
        check=app.function(image=cpu_img,cpu=.25,memory=512,timeout=90,volumes={LAB:lab},**common)(inspect)
        with app.run(): refsha=check.remote(pem,pair)
        # Prepare both model snapshots on CPU before allocating either GPU.
        models={}
        for engine,cache_name,path,hub,prepare_fn in (
            ("voxcpm2",VOX_CACHE,vox.VOX,"0.36.2",vox.prepare_vox_body),
            ("chatterbox-v3",cb.WEIGHTS,cb.CACHE,"1.4.1",cb.prepare_weights)):
            cache=modal.Volume.from_name(cache_name,create_if_missing=True)
            app=modal.App("webline-fresh-pair-"+engine+"-weights")
            img=modal.Image.debian_slim(python_version="3.11").pip_install("huggingface_hub=="+hub).add_local_python_source(*MODULES)
            prepare=app.function(image=img,cpu=1,memory=2048,timeout=1200,startup_timeout=300,volumes={path:cache},**common)(prepare_fn)
            with app.run():
                t=time.monotonic();model_dir,info=prepare.remote()
                report["engines"][engine]={**info,"model_prepare_remote_wall_seconds":vox.secs(t)}
            models[engine]=(cache,path,model_dir)
        for engine,(cache,path,model_dir) in models.items():
            app=modal.App("webline-fresh-pair-"+engine+"-t4")
            gpu=app.function(image=image_for(engine),cpu=2,memory=20480,gpu="T4",timeout=240,startup_timeout=1200,
                             volumes={LAB:lab,path:cache},**common)(run_one)
            t=time.monotonic()
            with app.run():
                r=time.monotonic();report["engines"][engine].update(gpu.remote(engine,model_dir,pair,refsha))
                report["engines"][engine]["gpu_remote_wall_seconds"]=vox.secs(r)
            report["engines"][engine]["gpu_app_including_build_wall_seconds"]=vox.secs(t)
        app=modal.App("webline-fresh-pair-export")
        export=app.function(image=cpu_img,cpu=.25,memory=512,timeout=90,volumes={LAB:lab},**common)(export_pair)
        with app.run():sealed,quality=export.remote(pem,pair)
        atomic_write(a.sealed_output,sealed)
        report["quality"]=quality;report["status"]="complete"
    except Exception as e:
        report["status"]="failed";report["failure_type"]=type(e).__name__
        raise SystemExit("Fresh pair failed; no retry or fallback. See private Modal diagnostics.") from None
    finally:
        report["runner_client_wall_seconds"]=vox.secs(start)
        report["runner_process_peak_rss_mib"]=vox.rss_mib()
        atomic_write(a.metrics,canonical(report));print(json.dumps(report,indent=2))

if __name__=="__main__":main()
