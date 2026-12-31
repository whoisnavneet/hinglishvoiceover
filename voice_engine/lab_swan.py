"""Isolated, one-shot Swan 1.0 versus exact cached VoxCPM2.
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

# Same source and runtime as the existing, measured VoxCPM2 lab.
from voice_engine.lab_benchmark import VOX_SOURCE as SOURCE, VOX_SETTINGS as BASE_SETTINGS, VOX_FILES
REVISION = "bc3d2c837400e495ea9ab098981a0934b0d51234"
REPO = "myjellylabs/Swan-1.0"
CACHE = "/vox-cache"
VOLUME = "webline-voice-lab-private-v1"
WEIGHTS = "webline-swan-1-cache-v1"
FILES = tuple(VOX_FILES)
SETTINGS = dict(BASE_SETTINGS)
REFERENCE = "hq-raw"
SEED = 42
MODULES = ("voice_engine.lab_swan", "voice_engine.lab_benchmark",
           "voice_engine.lab_cache", "voice_engine.lab_stage")

def comparison_keys():
    # The same prior benchmark text and exact raw reference; no baseline regeneration.
    _, data, _ = read_reference(REFERENCE, "voxcpm2")
    baseline = keys_for("voxcpm2", REFERENCE, "", 1, SEED)[0]
    candidate = segment_key([REPO, REVISION, SOURCE, "swan-1-lab-v1"],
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
    cfg=json.loads((p/"config.json").read_text())
    if cfg.get("architecture")!="voxcpm2": raise RuntimeError("Unexpected Swan checkpoint architecture")
    return str(p), {"model_asset_cache_hit":hit,"model_prepare_seconds":secs(started)}

def synthesize(model_dir):
    import modal
    import numpy as np
    import tempfile
    import torch
    from voxcpm import VoxCPM
    from voxcpm.model.utils import next_and_close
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
    with tempfile.TemporaryDirectory() as tmp, GpuSampler() as sampler, torch.inference_mode(), open(os.devnull,"w") as sink, contextlib.redirect_stdout(sink), contextlib.redirect_stderr(sink):
        before=time.monotonic()
        # T4 supports FP16; never modify downloaded weights or cached config.
        local=Path(tmp)/"model"
        local.mkdir()
        for f in Path(model_dir).iterdir():
            if f.name!="config.json": (local/f.name).symlink_to(f.resolve())
        cfg=json.loads((Path(model_dir)/"config.json").read_text())
        if cfg.get("architecture")!="voxcpm2":
            raise RuntimeError("Swan checkpoint is not VoxCPM2")
        cfg["dtype"]="float16"
        (local/"config.json").write_text(json.dumps(cfg))
        model=VoxCPM(str(local), enable_denoiser=False, optimize=False, device="cuda")
        torch.cuda.synchronize()
        load_seconds=secs(before)
        if model.tts_model.sample_rate!=SETTINGS["rate"]: raise RuntimeError("Unexpected model sample rate")
        before=time.monotonic()
        prompt=model.tts_model.build_prompt_cache(reference_wav_path=str(wav))
        torch.cuda.synchronize()
        reference_seconds=secs(before)
        before=time.monotonic()
        a,_,_=next_and_close(model.tts_model._generate_with_prompt_cache(
            target_text=COMPARE_SCRIPT,prompt_cache=prompt,cfg_value=SETTINGS["cfg"],
            inference_timesteps=SETTINGS["steps"],retry_badcase=False,
            max_len=SETTINGS["max_len"],streaming=False,seed=SEED))
        torch.cuda.synchronize()
        inference_seconds=secs(before)
        quality=write_checkpoint(RESULTS,key,model.tts_model.sample_rate,encode_pcm(a.squeeze().cpu().numpy(),model.tts_model.sample_rate))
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
        for name,key,rate in [("voxcpm2",baseline,48000),("swan-1",candidate,48000)]:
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
    p.add_argument("--prepare-only",action="store_true",help="CPU-only baseline/asset preflight; never create GPU app")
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
    report={"engine":"swan-1","status":"pending","gpu_generated":0,"gpu_function_seconds":0,
            "actual_billed_cost_usd":None,"baseline_policy":"exact-cache-only"}
    try:
        pem=get_opaque_blob(args.public_key_blob)
        lab=modal.Volume.from_name(VOLUME)
        opts=dict(cpu=.25,memory=512,min_containers=0,max_containers=1,scaledown_window=2,retries=0,timeout=90,serialized=True)
        app=modal.App("webline-swan-lab-preflight")
        img=modal.Image.debian_slim(python_version="3.11").pip_install("cryptography==45.0.7").add_local_python_source(*MODULES)
        check=app.function(image=img,volumes={LAB:lab},**opts)(inspect)
        with app.run():
            state=check.remote(pem)
        report.update(state)
        if not state["candidate_cache_hit"]:
            cache=modal.Volume.from_name(WEIGHTS,create_if_missing=True)
            app=modal.App("webline-swan-lab-weights")
            cpu_img=modal.Image.debian_slim(python_version="3.11").pip_install("huggingface_hub==0.36.2").add_local_python_source(*MODULES)
            prepare=app.function(image=cpu_img,cpu=1,memory=2048,timeout=1200,startup_timeout=300,volumes={CACHE:cache},min_containers=0,max_containers=1,scaledown_window=2,retries=0,serialized=True)(prepare_weights)
            with app.run():
                before=time.monotonic()
                model_dir,info=prepare.remote()
                report.update(info)
                report["model_prepare_remote_wall_seconds"]=secs(before)
            if args.prepare_only:
                report["status"]="prepared-cpu-only"
                return
            app=modal.App("webline-swan-lab-t4")
            # Match the existing Vox image layers to maximize build cache reuse.
            t4img=(modal.Image.debian_slim(python_version="3.11")
                .apt_install("git","ffmpeg","libsndfile1")
                .pip_install("torch==2.8.0","torchaudio==2.8.0","transformers==4.56.2",
                    "huggingface_hub==0.36.2","numpy==1.26.4","librosa==0.11.0","soundfile==0.13.1",
                    "einops==0.8.1","pydantic==2.11.7","safetensors==0.6.2","tqdm==4.67.1")
                .run_commands("python -m pip install --no-deps git+https://github.com/OpenBMB/VoxCPM.git@"+SOURCE,
                              "python -c 'from voxcpm import VoxCPM; import torch; print(torch.__version__)'")
                .env({"HF_HOME":CACHE,"HF_HUB_DISABLE_TELEMETRY":"1"})
                .add_local_python_source(*MODULES))
            gpu=app.function(image=t4img,cpu=2,memory=20480,gpu="T4",timeout=240,startup_timeout=1200,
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
        if args.prepare_only:
            report["status"]="prepared-cpu-only"
            return
        app=modal.App("webline-swan-lab-export")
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
