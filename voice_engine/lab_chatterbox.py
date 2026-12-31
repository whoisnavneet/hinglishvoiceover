"""Isolated, one-shot Chatterbox multilingual V3 versus exact cached VoxCPM2.
All reference/audio data stays on the private lab volume; public output is sealed.
"""
import argparse
import contextlib
import io
import json
import os
from pathlib import Path
import random
import re
import time
import zipfile

from voice_engine.lab_benchmark import (
    LAB, RESULTS, COMPARE_SCRIPT, GpuSampler, encode_pcm, keys_for,
    read_reference, rss_mib, secs,
)
from voice_engine.lab_cache import atomic_write, canonical, read_checkpoint, segment_key, sha, write_checkpoint

SOURCE = "cc812d31d4a9b05452a1b906b086f5417a4cbd4a"
PERTH_SOURCE = "ff1c8ac55a976971245cdd53c18d6131ca00d993"
REVISION = "5bb1f6ee58e50c3b8d408bc82a6d3740c2db6e18"
REPO = "ResembleAI/chatterbox"
CACHE = "/chatterbox-cache"
VOLUME = "webline-voice-lab-private-v1"
WEIGHTS = "webline-chatterbox-v3-cache-v1"
FILES = ("ve.pt", "t3_mtl23ls_v3.safetensors", "s3gen.pt",
         "grapheme_mtl_merged_expanded_v1.json", "Cangjie5_TC.json")
SETTINGS = {"rate": 24000, "language_id":"hi", "exaggeration":0.5,
            "cfg_weight":0.5, "temperature":0.8, "repetition_penalty":1.2,
            "min_p":0.05, "top_p":1.0, "dtype":"float32", "torch":"2.6.0",
            "transformers":"5.2.0", "perth":PERTH_SOURCE, "s3tokenizer":"0.3.0"}
REFERENCE = "hq-raw"
SEED = 42
MODULES = ("voice_engine.lab_chatterbox", "voice_engine.lab_benchmark",
           "voice_engine.lab_cache", "voice_engine.lab_stage")

def comparison_keys():
    # The same prior benchmark text and exact raw reference; no baseline regeneration.
    _, data, _ = read_reference(REFERENCE, "voxcpm2")
    baseline = keys_for("voxcpm2", REFERENCE, "", 1, SEED)[0]
    candidate = segment_key([REPO, REVISION, SOURCE, "chatterbox-v3-lab-v1"],
                            sha(data), "", COMPARE_SCRIPT, SEED, SETTINGS)
    return baseline, candidate

def inspect(pem):
    import modal
    validate_public_key(pem)
    modal.Volume.from_name(VOLUME).reload()
    baseline, candidate = comparison_keys()
    base_quality = read_checkpoint(RESULTS, baseline, 48000)
    if base_quality is None:
        raise RuntimeError("Exact previous VoxCPM2 baseline missing; no GPU permitted")
    return {"baseline":base_quality,
            "candidate_cache_hit":read_checkpoint(RESULTS, candidate, SETTINGS["rate"]) is not None}

def prepare_weights():
    import modal
    from huggingface_hub import snapshot_download
    from huggingface_hub.errors import LocalEntryNotFoundError
    started = time.monotonic()
    volume = modal.Volume.from_name(WEIGHTS)
    volume.reload()
    opts = dict(repo_id=REPO, revision=REVISION, cache_dir=CACHE+"/hub", allow_patterns=list(FILES))
    try:
        p = Path(snapshot_download(**opts, local_files_only=True))
        hit = all((p/f).is_file() and (p/f).stat().st_size>0 for f in FILES)
    except (LocalEntryNotFoundError, OSError, ValueError):
        hit = False
    if not hit:
        p = Path(snapshot_download(**opts, max_workers=3))
        if not all((p/f).is_file() and (p/f).stat().st_size>0 for f in FILES):
            raise RuntimeError("Incomplete pinned snapshot")
        volume.commit()
    return str(p), {"model_asset_cache_hit":hit,"model_prepare_seconds":secs(started)}

def synthesize(model_dir):
    import modal
    import numpy as np
    import torch
    from chatterbox.mtl_tts import ChatterboxMultilingualTTS
    started=time.monotonic()
    volume=modal.Volume.from_name(VOLUME)
    volume.reload()
    modal.Volume.from_name(WEIGHTS).reload()
    baseline, key=comparison_keys()
    if read_checkpoint(RESULTS,baseline,48000) is None:
        raise RuntimeError("Baseline changed")
    if read_checkpoint(RESULTS,key,SETTINGS["rate"]) is not None:
        return {"gpu_generated":0,"gpu_function_seconds":secs(started),"status":"cache-hit"}
    if not torch.cuda.is_available() or "T4" not in torch.cuda.get_device_name(0):
        raise RuntimeError("Expected Modal T4")
    torch.set_num_threads(2)
    torch.cuda.reset_peak_memory_stats()
    wav,_,_=read_reference(REFERENCE,"voxcpm2")
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    with GpuSampler() as sampler, torch.inference_mode(), open(os.devnull,"w") as sink, contextlib.redirect_stdout(sink), contextlib.redirect_stderr(sink):
        before=time.monotonic()
        model=ChatterboxMultilingualTTS.from_local(model_dir, device="cuda", t3_model="v3")
        torch.cuda.synchronize()
        load_seconds=secs(before)
        if model.sr!=SETTINGS["rate"]: raise RuntimeError("Unexpected model sample rate")
        before=time.monotonic()
        model.prepare_conditionals(str(wav),exaggeration=SETTINGS["exaggeration"])
        torch.cuda.synchronize()
        reference_seconds=secs(before)
        before=time.monotonic()
        a=model.generate(COMPARE_SCRIPT,**{k:SETTINGS[k] for k in ("language_id","exaggeration","cfg_weight","temperature","repetition_penalty","min_p","top_p")})
        torch.cuda.synchronize()
        inference_seconds=secs(before)
        quality=write_checkpoint(RESULTS,key,model.sr,encode_pcm(a.detach().cpu().numpy(),model.sr))
        volume.commit()
    body=secs(started)
    return {"status":"complete","gpu_generated":1,"gpu_function_seconds":body,
            "load_seconds":load_seconds,"reference_seconds":reference_seconds,
            "synthesis_seconds":inference_seconds,"quality":quality,
            "synthesis_realtime_factor":round(inference_seconds/quality["seconds"],3),
            "peak_allocated_vram_mib":round(torch.cuda.max_memory_allocated()/1048576,1),
            "peak_reserved_vram_mib":round(torch.cuda.max_memory_reserved()/1048576,1),
            "gpu_host_peak_rss_mib":rss_mib(), **sampler.report()}

def validate_public_key(pem):
    from cryptography.hazmat.primitives import serialization
    from cryptography.hazmat.primitives.asymmetric import rsa
    public=serialization.load_pem_public_key(pem)
    if not isinstance(public,rsa.RSAPublicKey) or public.key_size!=3072:
        raise ValueError("Expected ephemeral 3072-bit RSA public key")
    return public

def export_comparison(pem):
    import modal
    from cryptography.hazmat.primitives import hashes
    from cryptography.hazmat.primitives.asymmetric import padding
    from cryptography.hazmat.primitives.ciphers.aead import AESGCM
    from voice_engine.lab_stage import MAGIC
    from voice_engine.lab_cache import read_checkpoint
    public=validate_public_key(pem)
    modal.Volume.from_name(VOLUME).reload()
    baseline,candidate=comparison_keys()
    out=io.BytesIO()
    summary={}
    with zipfile.ZipFile(out,"w",compression=zipfile.ZIP_DEFLATED) as package:
        for name,key,rate in [("voxcpm2",baseline,48000),("chatterbox-v3",candidate,24000)]:
            quality=read_checkpoint(RESULTS,key,rate)
            if quality is None: raise RuntimeError("Invalid comparison checkpoint")
            package.writestr(name+".wav",(RESULTS/key/"audio.wav").read_bytes())
            summary[name]=quality
    data_key=AESGCM.generate_key(bit_length=256)
    nonce=os.urandom(12)
    wrapped=public.encrypt(data_key,padding.OAEP(mgf=padding.MGF1(algorithm=hashes.SHA256()),algorithm=hashes.SHA256(),label=None))
    sealed=MAGIC+wrapped+nonce+AESGCM(data_key).encrypt(nonce,out.getvalue(),b"techwestnews-voice-lab-comparison-v1")
    return sealed,{"status":"sealed-private-comparison","quality":summary,"ciphertext_bytes":len(sealed)}

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--public-key-blob",required=True)
    p.add_argument("--metrics",type=Path,required=True)
    p.add_argument("--sealed-output",type=Path,required=True)
    args=p.parse_args()
    if os.environ.get("GITHUB_ACTIONS")!="true" or os.environ.get("GITHUB_REF")!="refs/heads/voice-model-lab":
        p.error("Only GitHub Actions on voice-model-lab may execute")
    if not re.fullmatch("[0-9a-f]{40}",args.public_key_blob):
        p.error("Expected public-key blob SHA")
    for n in ("MODAL_TOKEN_ID","MODAL_TOKEN_SECRET"):
        if n in os.environ: os.environ[n]=os.environ[n].strip().strip(chr(34)+chr(39)).strip()
    import modal
    from voice_engine.lab_stage import get_opaque_blob
    started=time.monotonic()
    report={"engine":"chatterbox-v3","status":"pending","gpu_generated":0,"gpu_function_seconds":0,
            "actual_billed_cost_usd":None,"baseline_policy":"exact-cache-only"}
    try:
        pem=get_opaque_blob(args.public_key_blob)
        lab=modal.Volume.from_name(VOLUME)
        opts=dict(cpu=.25,memory=512,min_containers=0,max_containers=1,scaledown_window=2,retries=0,timeout=90,serialized=True)
        app=modal.App("webline-chatterbox-lab-preflight")
        img=modal.Image.debian_slim(python_version="3.11").pip_install("cryptography==45.0.7").add_local_python_source(*MODULES)
        check=app.function(image=img,volumes={LAB:lab},**opts)(inspect)
        with app.run():
            state=check.remote(pem)
        report.update(state)
        if not state["candidate_cache_hit"]:
            cache=modal.Volume.from_name(WEIGHTS,create_if_missing=True)
            app=modal.App("webline-chatterbox-lab-weights")
            cpu_img=modal.Image.debian_slim(python_version="3.11").pip_install("huggingface_hub==1.4.1").add_local_python_source(*MODULES)
            prepare=app.function(image=cpu_img,cpu=1,memory=2048,timeout=1200,startup_timeout=300,volumes={CACHE:cache},min_containers=0,max_containers=1,scaledown_window=2,retries=0,serialized=True)(prepare_weights)
            with app.run():
                before=time.monotonic()
                model_dir,info=prepare.remote()
                report.update(info)
                report["model_prepare_remote_wall_seconds"]=secs(before)
            app=modal.App("webline-chatterbox-lab-t4")
            # Isolated image, preserving upstream version constraints; no gradio server.
            t4img=(modal.Image.debian_slim(python_version="3.11")
                    .apt_install("git","ffmpeg","libsndfile1")
                    .pip_install("torch==2.6.0","torchaudio==2.6.0",
                                 "numpy==1.26.4","librosa==0.11.0","transformers==5.2.0",
                                 "huggingface_hub==1.4.1","diffusers==0.29.0","conformer==0.3.2",
                                 "safetensors==0.5.3","s3tokenizer==0.3.0","spacy-pkuseg==1.0.1",
                                 "pykakasi==2.3.0","pyloudnorm","omegaconf",
                                 "soundfile==0.13.1","resemble-perth @ git+https://github.com/resemble-ai/Perth.git@"+PERTH_SOURCE)
                    .run_commands("python -m pip install --no-deps git+https://github.com/resemble-ai/chatterbox.git@"+SOURCE,
                                  "python -c 'from chatterbox.mtl_tts import ChatterboxMultilingualTTS; import torch; assert torch.__version__.startswith(\"2.6.0\")'")
                    .env({"HF_HOME":CACHE,"HF_HUB_OFFLINE":"1","HF_HUB_DISABLE_TELEMETRY":"1"})
                    .add_local_python_source(*MODULES))
            gpu=app.function(image=t4img,cpu=2,memory=12288,gpu="T4",timeout=240,startup_timeout=1200,
                             min_containers=0,max_containers=1,scaledown_window=2,retries=0,serialized=True,
                             volumes={LAB:lab,CACHE:cache})(synthesize)
            before=time.monotonic()
            with app.run():
                remote=time.monotonic()
                report.update(gpu.remote(model_dir))
                report["gpu_remote_wall_seconds"]=secs(remote)
            report["gpu_app_including_build_wall_seconds"]=secs(before)
        else:
            report["status"]="cache-hit"
        app=modal.App("webline-chatterbox-lab-export")
        img=modal.Image.debian_slim(python_version="3.11").pip_install("cryptography==45.0.7").add_local_python_source(*MODULES)
        export=app.function(image=img,volumes={LAB:lab},**opts)(export_comparison)
        with app.run():
            sealed,export_info=export.remote(pem)
        args.sealed_output.parent.mkdir(parents=True,exist_ok=True)
        atomic_write(args.sealed_output,sealed)
        report["export"]=export_info
    except Exception as exc:
        report["status"]="failed"
        report["failure_type"]=type(exc).__name__
        raise SystemExit("Private lab failed; see Modal diagnostics. No automatic retries.") from None
    finally:
        report["runner_client_wall_seconds"]=secs(started)
        report["runner_process_peak_rss_mib"]=rss_mib()
        atomic_write(args.metrics,canonical(report))
        print(json.dumps(report,indent=2))

if __name__=="__main__":
    main()
