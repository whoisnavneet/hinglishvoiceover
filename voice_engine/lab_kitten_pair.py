"""Private non-commercial evaluation only. Same private reference, spoken script, seed,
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

SCRIPT = "रुकिए! अगर Windows 11 में आपका laptop अचानक slow हो रहा है, तो नया SSD खरीदने से पहले Task Manager खोलिए। Disk Usage और Startup Apps चेक कीजिए। हो सकता है कि सिर्फ़ एक background process आपकी पूरी speed खा रहा हो।"
STYLE = "(confident, energetic Indian tech creator, conversational, natural emphasis, slightly faster)"
KITTEN_TEXT = "[excited] "+SCRIPT.replace("नया SSD","(((नया SSD)))").replace("एक background process","(((एक background process)))")
KITTEN_SOURCE="7dbd28f8d5183a2c1657675977813c91fb6d2c0c"
KITTEN_REPO="KittenML/kitten-tts-2"
KITTEN_REV="c93cb7c271baa51d9ae8204d5277988906f235a2"
DECODER_REPO="ResembleAI/chatterbox-turbo"
DECODER_REV="749d1c1a46eb10492095d68fbcf55691ccf137cd"
DECODER_FILE="s3gen_meanflow.safetensors"
KITTEN_VOL="webline-kitten2-private-lab-v1"
KITTEN_CACHE="/kitten-cache"
from voice_engine.lab_vox_ending import raw_tail_quality
SEED = 42
REFERENCE = "hq-raw"
LAB = vox.LAB
VOLUME = cb.VOLUME
MODULES=("voice_engine.lab_kitten_pair","voice_engine.lab_fresh_pair","voice_engine.lab_vox_ending","voice_engine.lab_chatterbox",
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
    _,data,transcript=vox.read_reference(REFERENCE,"voxcpm2")
    if not transcript: raise RuntimeError("Exact private reference transcript absent; no inference")
    return [sha(data),sha(transcript.encode())]

def run_one(model_name,model_dir,pair,reference_sha):
    import modal
    import numpy as np
    import torch
    start=time.monotonic()
    volume=modal.Volume.from_name(VOLUME)
    volume.reload()
    modal.Volume.from_name(VOX_CACHE).reload()
    ref,data,_=vox.read_reference(REFERENCE,"voxcpm2")
    if sha(data)!=reference_sha[0]: raise RuntimeError("Reference changed")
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
        else: raise ValueError("Unsupported engine")
        torch.cuda.synchronize(); load=vox.secs(before)
        before=time.monotonic()
        if model_name=="voxcpm2":
            prompt=model.tts_model.build_prompt_cache(reference_wav_path=str(ref))
        torch.cuda.synchronize(); condition=vox.secs(before)
        before=time.monotonic()
        if model_name=="voxcpm2":
            a,_,features=next_and_close(model.tts_model._generate_with_prompt_cache(target_text=STYLE+SCRIPT,
                prompt_cache=prompt,cfg_value=2.,inference_timesteps=10,retry_badcase=False,max_len=800,retry_badcase_ratio_threshold=12.,streaming=False,seed=SEED))
        torch.cuda.synchronize(); synth=vox.secs(before)
        if rate!=(48000 if model_name=="voxcpm2" else 24000): raise RuntimeError("Unexpected native sample rate")
        raw=vox.encode_pcm(a.squeeze().cpu().numpy(),rate)
        quality=wav_quality(raw,rate)
        tail=raw_tail_quality(raw,rate)
        tokens=len(model.tts_model.text_tokenizer(STYLE+SCRIPT))
        cap=min(tokens*12+10,800)
        patches=int(features.shape[0])
        ending_status="tail-pass-review-words" if tail["tail_gate_pass"] and patches<cap else "rejected-active-tail-or-cap"
        atomic_write(target,raw)
        atomic_write(target.with_suffix(".json"),canonical({"sha256":sha(raw),"rate":rate,"quality":quality}))
        volume.commit()
    return {"gpu_generated":1,"gpu_function_seconds":vox.secs(start),"load_seconds":load,
            "reference_seconds":condition,"synthesis_seconds":synth,"synthesis_realtime_factor":round(synth/quality["seconds"],3),
            "quality":quality,"tail":tail,"ending_status":ending_status,"effective_cap":cap,"generated_patches":patches,"native_sample_rate":rate,"gpu_host_peak_rss_mib":vox.rss_mib(),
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
        for name,rate in (("voxcpm2",48000),("kitten-2",24000)):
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


def prepare_kitten():
    import modal
    from huggingface_hub import snapshot_download,hf_hub_download
    from huggingface_hub.errors import LocalEntryNotFoundError
    vol=modal.Volume.from_name(KITTEN_VOL);vol.reload()
    started=time.monotonic()
    opts=dict(repo_id=KITTEN_REPO,revision=KITTEN_REV,cache_dir=KITTEN_CACHE+"/hub",allow_patterns=["config.json","LICENSE.md","lm/model-ternary.safetensors","lm/*.json","lm/*.txt","speaker/*.safetensors","voices/*"])
    dec=dict(repo_id=DECODER_REPO,filename=DECODER_FILE,revision=DECODER_REV,cache_dir=KITTEN_CACHE+"/hub")
    try:
        p=snapshot_download(**opts,local_files_only=True); hf_hub_download(**dec,local_files_only=True);hit=True
    except (LocalEntryNotFoundError,OSError,ValueError):
        p=snapshot_download(**opts,max_workers=3);hf_hub_download(**dec);vol.commit();hit=False
    cfg=json.loads((Path(p)/"config.json").read_text())
    if cfg["type"]!="KITTEN2" or cfg["lm_packed"]!="lm/model-ternary.safetensors":raise RuntimeError("Unexpected checkpoint")
    for f in ("lm/model-ternary.safetensors","lm/config.json","speaker/model.safetensors","voices/voices.json"):
        if not (Path(p)/f).is_file():raise RuntimeError("Incomplete pinned snapshot")
    return p,{"model_asset_cache_hit":hit,"model_prepare_seconds":vox.secs(started)}

def kitten_image():
    import modal
    # CPU-only Torch and official source pinned, not the outdated 0.8.1 release.
    return (modal.Image.debian_slim(python_version="3.11").apt_install("git","ffmpeg","libsndfile1","espeak-ng")
      .pip_install("torch==2.8.0","torchaudio==2.8.0",index_url="https://download.pytorch.org/whl/cpu")
      .pip_install("transformers==4.56.2","huggingface_hub==0.36.2","numpy==1.26.4","safetensors==0.6.2",
        "librosa==0.11.0","soundfile==0.13.1","s3tokenizer==0.3.0",
        "kittenml @ git+https://github.com/KittenML/KittenTTS.git@"+KITTEN_SOURCE)
      .run_commands("python -c 'from kittenml import KittenTTS; import torch; assert not torch.cuda.is_available()'")
      .env({"HF_HOME":KITTEN_CACHE,"HF_HUB_OFFLINE":"1","HF_HUB_DISABLE_TELEMETRY":"1"})
      .add_local_python_source(*MODULES))

def run_kitten(model_dir,pair,reference_sha):
    import modal
    import torch
    import numpy as np
    from kittenml import KittenTTS
    from kittenml.kittentts2 import vocoder
    from huggingface_hub import hf_hub_download
    start=time.monotonic();cpu_start=time.process_time()
    volume=modal.Volume.from_name(VOLUME);volume.reload()
    modal.Volume.from_name(KITTEN_VOL).reload()
    ref,data,transcript=vox.read_reference(REFERENCE,"voxcpm2")
    if not transcript or [sha(data),sha(transcript.encode())]!=reference_sha:raise RuntimeError("Private reference/transcript changed")
    target=pair_dir(pair)/"kitten-2.wav"
    if target.exists():raise RuntimeError("Duplicate generation blocked")
    torch.set_num_threads(4);random.seed(SEED);np.random.seed(SEED);torch.manual_seed(SEED)
    # Pinned default S3 decoder, fetched before inference; forbid fallback/unpinned lookups.
    def pinned_decoder(*args,**kwargs):
        if args or kwargs.get("repo_id")!=DECODER_REPO or kwargs.get("filename")!=DECODER_FILE:
            raise RuntimeError("Unexpected external asset request")
        return hf_hub_download(repo_id=DECODER_REPO,filename=DECODER_FILE,revision=DECODER_REV,
             cache_dir=KITTEN_CACHE+"/hub",local_files_only=True)
    vocoder.hf_hub_download=pinned_decoder
    with torch.inference_mode(),open(os.devnull,"w") as sink,contextlib.redirect_stdout(sink),contextlib.redirect_stderr(sink):
        before=time.monotonic()
        model=KittenTTS(model_dir,weights="packed",decoder="default",device="cpu",cache_dir=KITTEN_CACHE+"/hub")
        load=vox.secs(before);rate=model.sample_rate
        if rate!=24000:raise RuntimeError("Unexpected native sample rate")
        from kittenml.kittentts2 import text as text_utils
        chunks=text_utils.split_for_synthesis(text_utils.normalize_text(KITTEN_TEXT,normalize=False),max_chars=380,min_chars=130)
        if len(chunks)!=1: raise RuntimeError("Test must use one text chunk")
        attempts=[]
        original_generate=model._generate_tokens
        def one_generate(*args,**kwargs):
            if attempts:raise RuntimeError("Duplicate Kitten generation blocked")
            attempts.append(0)
            ids=original_generate(*args,**kwargs);attempts[0]=len(ids)
            return ids
        model._generate_tokens=one_generate
        before=time.monotonic()
        audio=model.generate(KITTEN_TEXT,reference=str(ref),reference_text=transcript,preset="expressive",normalize=False,
            max_new_tokens=850,advanced={"seed":SEED,"chunk_chars":380,"chunk_min_chars":130})
        if len(attempts)!=1:raise RuntimeError("No Kitten generation observed")
        synth=vox.secs(before)
        raw=vox.encode_pcm(audio,rate);quality=wav_quality(raw,rate);tail=raw_tail_quality(raw,rate)
        atomic_write(target,raw);atomic_write(target.with_suffix(".json"),canonical({"sha256":sha(raw),"rate":rate,"quality":quality}));volume.commit()
    return {"cpu_generated":1,"gpu_generated":0,"device":"cpu","cpu_function_seconds":vox.secs(start),
        "process_cpu_seconds":round(time.process_time()-cpu_start,3),"load_seconds":load,"synthesis_including_reference_seconds":synth,
        "synthesis_realtime_factor":round(synth/quality["seconds"],3),"quality":quality,"tail":tail,
        "native_sample_rate":rate,"generated_audio_tokens":attempts[0],"max_new_tokens":850,"host_peak_rss_mib":vox.rss_mib()}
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
        app=modal.App("webline-kitten-pair-preflight")
        check=app.function(image=cpu_img,cpu=.25,memory=512,timeout=90,volumes={LAB:lab},**common)(inspect)
        with app.run(): refsha=check.remote(pem,pair)
        # Kitten first: fail before spending T4 if its CPU runtime/reference is incompatible.
        kc=modal.Volume.from_name(KITTEN_VOL,create_if_missing=True)
        app=modal.App("webline-kitten-private-weights")
        img=modal.Image.debian_slim(python_version="3.11").pip_install("huggingface_hub==0.36.2").add_local_python_source(*MODULES)
        prep=app.function(image=img,cpu=1,memory=2048,timeout=900,startup_timeout=300,volumes={KITTEN_CACHE:kc},**common)(prepare_kitten)
        with app.run():kd,report["engines"]["kitten-2"]=prep.remote()
        app=modal.App("webline-kitten-private-cpu")
        cpu_run=app.function(image=kitten_image(),cpu=4,memory=20480,timeout=600,startup_timeout=1200,
            volumes={LAB:lab,KITTEN_CACHE:kc},**common)(run_kitten)
        t=time.monotonic()
        with app.run():report["engines"]["kitten-2"].update(cpu_run.remote(kd,pair,refsha))
        report["engines"]["kitten-2"]["cpu_app_wall_seconds"]=vox.secs(t)
        cache=modal.Volume.from_name(VOX_CACHE)
        app=modal.App("webline-kitten-pair-vox-weights")
        prep=app.function(image=img,cpu=1,memory=2048,timeout=900,startup_timeout=300,volumes={vox.VOX:cache},**common)(vox.prepare_vox_body)
        with app.run():vd,report["engines"]["voxcpm2"]=prep.remote()
        app=modal.App("webline-kitten-pair-vox-t4")
        gpu=app.function(image=image_for("voxcpm2"),cpu=2,memory=20480,gpu="T4",timeout=240,startup_timeout=1200,
            volumes={LAB:lab,vox.VOX:cache},**common)(run_one)
        t=time.monotonic()
        with app.run():report["engines"]["voxcpm2"].update(gpu.remote("voxcpm2",vd,pair,refsha))
        report["engines"]["voxcpm2"]["gpu_app_wall_seconds"]=vox.secs(t)
        app=modal.App("webline-kitten-pair-export")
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
