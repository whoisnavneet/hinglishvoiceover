"""Explicit lab-only benchmark. Audio and checkpoint bytes stay on a private Modal volume."""
import argparse
import contextlib
import io
import json
import os
from pathlib import Path
import re
import resource
import subprocess
import tempfile
import threading
import time
import wave

from voice_engine.lab_cache import atomic_write, canonical, plan, read_checkpoint, segment_key, sha, write_checkpoint

SCRIPTS = [
    "विंडोज़ इलेवन में स्टोरेज सेंस ऑन करने से टेम्परेरी फ़ाइल्स साफ़ हो सकती हैं।",
    "आज की टेक न्यूज़ में Microsoft Intune, AI और cybersecurity के तीन नए अपडेट हैं।",
    "पच्चीस हज़ार रुपये, तीन दशमलव पाँच प्रतिशत और सत्ताईस दिसंबर।",
]
COMPARE_SCRIPT = "अगर आपके लैपटॉप की सी ड्राइव भर रही है, तो विंडोज़ इलेवन में सेटिंग्स खोलिए। स्टोरेज सेंस ऑन करें, टेम्परेरी फ़ाइल्स हटाएँ, लेकिन सिस्टम थर्टी टू फ़ोल्डर को कभी भी डिलीट मत कीजिए।"
COMPARE_REFS={"oct10-clean","current-compare","hq-raw"}
VOX_SOURCE="300e4260b509066151d623dc9c0aa922cf82232b"
VOX_REVISION="7936080b41163874f38610f46f438e2c0757f9fd"
VOX_REPO="openbmb/VoxCPM2"
VOX_FILES=["config.json","model.safetensors","audiovae.pth","tokenizer.json","tokenizer_config.json","special_tokens_map.json","tokenization_voxcpm2.py"]
LAB="/voice-lab"
RESULTS=Path(LAB)/"results"
VOX="/vox-cache"
VOX_SETTINGS={"dtype":"float16","steps":10,"cfg":2.0,"prompt_mode":"reference-only",
              "compile":False,"denoise":False,"retry":False,"max_len":600,"rate":48000,
              "torch":"2.8.0","transformers":"4.56.2"}
INDIC_SETTINGS={"speed":1.15,"dtype":"production-default","rate":24000}
# Change the relevant adapter version only if its output-affecting behavior changes.
ADAPTERS={"indicf5":"indic-lab-v1","voxcpm2":"vox-lab-v1"}

def ref_paths(name):
    if not re.fullmatch(r"[a-z0-9-]{1,40}",name):
        raise ValueError("Invalid reference ID")
    return Path(LAB)/"references"/(name+".wav"),Path(LAB)/"references"/(name+".txt")

def read_reference(name,engine):
    wav, txt = ref_paths(name)
    data=wav.read_bytes()
    if not 0<len(data)<=5_000_000:
        raise ValueError("Invalid reference size")
    with wave.open(io.BytesIO(data),"rb") as w:
        if w.getnchannels()!=1 or w.getsampwidth()!=2 or not 3<=w.getnframes()/w.getframerate()<=15:
            raise ValueError("A prepared 3–15s mono PCM16 WAV is required")
    transcript=txt.read_text().strip() if txt.is_file() else ""
    if engine=="indicf5" and not transcript:
        raise ValueError("Exact verified reference transcript required for IndicF5; GPU not started")
    if len(transcript)>2000:
        raise ValueError("Unexpected transcript length")
    return wav,data,transcript

def spec(engine, source_digest, limit, name="oct10", custom_texts=None):
    texts=[COMPARE_SCRIPT] if name in COMPARE_REFS else SCRIPTS[:limit]
    if custom_texts is not None:
        if engine!="voxcpm2" or name!="hq-raw" or not 1<=len(custom_texts)<=10 or len(custom_texts)!=limit or any(not isinstance(t,str) or not 1<=len(t)<=500 for t in custom_texts):
            raise ValueError("Invalid custom Vox script")
        texts=custom_texts
    elif name in COMPARE_REFS and limit!=1: raise ValueError("Comparison is one continuous script")
    if engine=="voxcpm2":
        return [VOX_REPO,VOX_REVISION,VOX_SOURCE,ADAPTERS[engine]], VOX_SETTINGS, texts
    from voice_engine.indicf5_benchmark import MODEL,MODEL_REVISION,SOURCE_COMMIT
    return [MODEL,MODEL_REVISION,SOURCE_COMMIT,source_digest,ADAPTERS[engine]], INDIC_SETTINGS, texts

def keys_for(engine,name,source_digest,limit,seed,custom_texts=None):
    _,data,transcript=read_reference(name,engine)
    model,settings,texts=spec(engine,source_digest,limit,name,custom_texts)
    return [segment_key(model,sha(data),sha(transcript.encode()) if engine=="indicf5" else "",
                        text,(seed+i)%2**31,settings) for i,text in enumerate(texts)]

def rss_mib():
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,2)

def secs(start):
    return round(time.monotonic()-start,3)

class GpuSampler:
    def __init__(self):
        self.stop=threading.Event()
        self.values=[]
    def __enter__(self):
        def collect():
            while not self.stop.is_set():
                try:
                    x=subprocess.check_output(["nvidia-smi","--query-gpu=utilization.gpu,memory.used",
                        "--format=csv,noheader,nounits"],stderr=subprocess.DEVNULL,timeout=3,text=True).splitlines()[0]
                    self.values.append(tuple(map(int,x.split(","))))
                except (OSError,ValueError,IndexError,subprocess.SubprocessError):
                    pass
                self.stop.wait(1)
        self.thread=threading.Thread(target=collect,daemon=True)
        self.thread.start()
        return self
    def __exit__(self,*args):
        self.stop.set()
        self.thread.join(timeout=4)
    def report(self):
        return {"gpu_samples":len(self.values),
                "gpu_util_mean_pct":round(sum(x[0] for x in self.values)/len(self.values),2) if self.values else None,
                "gpu_util_peak_pct":max((x[0] for x in self.values),default=None),
                "nvidia_peak_vram_mib":max((x[1] for x in self.values),default=None)}

def encode_pcm(audio,rate):
    import numpy as np
    import soundfile as sf
    a=np.asarray(audio,dtype=np.float32).squeeze()
    if a.ndim!=1 or not a.size or not np.isfinite(a).all() or np.max(np.abs(a))<1e-4:
        raise ValueError("Invalid model audio")
    peak=float(np.max(np.abs(a)))
    if peak>.98:
        a=a*(.98/peak) # only headroom, not destructive clipping
    buf=io.BytesIO()
    sf.write(buf,a,rate,format="WAV",subtype="PCM_16")
    return buf.getvalue()

def generate_gpu(engine,name,source_digest,limit,seed,expected_keys,model_dir,vocoder_dir,lab_volume,custom_texts=None):
    import torch
    started=time.monotonic()
    cpu=time.process_time()
    lab_volume.reload()
    keys=keys_for(engine,name,source_digest,limit,seed,custom_texts)
    if keys!=expected_keys:
        raise RuntimeError("Reference/config changed after preflight")
    model,settings,texts=spec(engine,source_digest,limit,name,custom_texts)
    rate=settings["rate"]
    missing=plan(RESULTS,keys,rate)
    if not missing:
        return {"gpu_generated":0,"gpu_function_seconds":secs(started),"peak_allocated_vram_mib":0}
    if not torch.cuda.is_available() or "T4" not in torch.cuda.get_device_name(0):
        raise RuntimeError("Expected Modal T4")
    torch.set_num_threads(2)
    torch.cuda.reset_peak_memory_stats()
    wav,_,transcript=read_reference(name,engine)
    load_start=time.monotonic()
    segment_times=[]
    with (GpuSampler() as sampler, torch.inference_mode(), tempfile.TemporaryDirectory() as tmp,
          open(os.devnull,"w") as sink, contextlib.redirect_stdout(sink), contextlib.redirect_stderr(sink)):
        if engine=="indicf5":
            from voice_engine.indicf5_benchmark import load_components
            from f5_tts.infer.utils_infer import infer_process,preprocess_ref_audio_text
            model,vocoder=load_components(model_dir,vocoder_dir,"cuda")
            torch.cuda.synchronize()
            load_seconds=secs(load_start)
            ref_start=time.monotonic()
            prepared,prepared_text=preprocess_ref_audio_text(str(wav),transcript,device="cuda")
            def infer(text,seg_seed):
                torch.manual_seed(seg_seed)
                torch.cuda.manual_seed_all(seg_seed)
                audio,sample_rate,_=infer_process(prepared,prepared_text,text,model,vocoder,
                      mel_spec_type="vocos",device="cuda",speed=settings["speed"])
                if sample_rate!=rate: raise ValueError("Unexpected sample rate")
                return audio
        else:
            from voxcpm import VoxCPM
            from voxcpm.model.utils import next_and_close
            # Never modify HF cache config or duplicate large weights.
            local=Path(tmp)/"model"
            local.mkdir()
            for f in Path(model_dir).iterdir():
                if f.name!="config.json": (local/f.name).symlink_to(f.resolve())
            cfg=json.loads((Path(model_dir)/"config.json").read_text())
            cfg["dtype"]="float16" # T4 has no native BF16
            (local/"config.json").write_text(json.dumps(cfg))
            model=VoxCPM(str(local),enable_denoiser=False,optimize=False,device="cuda")
            expected=rate
            if model.tts_model.sample_rate!=expected:
                raise ValueError("Unexpected VoxCPM2 sample rate")
            torch.cuda.synchronize()
            load_seconds=secs(load_start)
            ref_start=time.monotonic()
            prompt=model.tts_model.build_prompt_cache(reference_wav_path=str(wav))
            def infer(text,seg_seed):
                a,_,_=next_and_close(model.tts_model._generate_with_prompt_cache(
                    target_text=text,prompt_cache=prompt,cfg_value=settings["cfg"],
                    inference_timesteps=settings["steps"],retry_badcase=False,
                    max_len=settings["max_len"],streaming=False,seed=seg_seed))
                return a.squeeze().cpu().numpy()
        torch.cuda.synchronize()
        reference_seconds=secs(ref_start)
        try:
            for index in missing:
                begin=time.monotonic()
                sample=infer(texts[index],(seed+index)%2**31)
                if isinstance(sample,torch.Tensor): sample=sample.detach().cpu().numpy()
                torch.cuda.synchronize()
                inference=secs(begin)
                quality=write_checkpoint(RESULTS,keys[index],rate,encode_pcm(sample,rate))
                lab_volume.commit()  # completed segments survive interruption independently
                segment_times.append({"index":index,"inference_seconds":inference,
                                      "commit_inclusive_seconds":secs(begin),"quality":quality})
        finally:
            if engine=="indicf5" and prepared!=str(wav):
                Path(prepared).unlink(missing_ok=True)
    if plan(RESULTS,keys,rate):
        raise RuntimeError("Incomplete checkpoint batch")
    manifest=Path(LAB)/"batches"/engine/name/(sha(canonical(keys))+".json")
    atomic_write(manifest,canonical({"engine":engine,"rate":rate,"keys":keys,"seed":seed,"texts":texts}))
    lab_volume.commit()
    body_seconds=secs(started)
    audio_seconds=sum(x["quality"]["seconds"] for x in segment_times)
    inference_seconds=sum(x["inference_seconds"] for x in segment_times)
    ram_gib=8 if engine=="indicf5" else 20
    return {"gpu":torch.cuda.get_device_name(0),"gpu_generated":len(segment_times),
            "gpu_function_seconds":body_seconds,"new_audio_seconds":round(audio_seconds,3),
            "synthesis_seconds":round(inference_seconds,3),
            "synthesis_realtime_factor":round(inference_seconds/audio_seconds,3) if audio_seconds else None,
            "estimated_gpu_only_body_cost_usd":round(body_seconds*.000150,6),
            "estimated_gpu_function_body_requested_cost_usd":round(body_seconds*(.000150+2*.0000131+ram_gib*.00000222),6),
            "estimate_note":"Modal public rates 2026-12-29; body time only, excludes startup, idle, CPU preparation, storage, actual burst and credits.",
"gpu_cpu_seconds":round(time.process_time()-cpu,3),
            "gpu_host_peak_rss_mib":rss_mib(),"load_seconds":load_seconds,"reference_seconds":reference_seconds,
            "peak_allocated_vram_mib":round(torch.cuda.max_memory_allocated()/1048576,1),
            "peak_reserved_vram_mib":round(torch.cuda.max_memory_reserved()/1048576,1),
            "segments":segment_times,**sampler.report()}

def inspect_body(engine,name,source_digest,limit,seed,custom_texts=None):
    import modal
    start=time.monotonic()
    modal.Volume.from_name("webline-voice-lab-private-v1").reload()
    keys=keys_for(engine,name,source_digest,limit,seed,custom_texts)
    _,settings,_=spec(engine,source_digest,limit,name,custom_texts)
    missing=plan(RESULTS,keys,settings["rate"])
    return {"keys":keys,"missing":missing,"cpu_preflight_seconds":secs(start)}

def prepare_vox_body():
    import modal
    from huggingface_hub import snapshot_download
    from huggingface_hub.errors import LocalEntryNotFoundError
    start=time.monotonic()
    vol=modal.Volume.from_name("webline-voxcpm2-cache-v1")
    vol.reload()
    kwargs=dict(repo_id=VOX_REPO,revision=VOX_REVISION,cache_dir=VOX+"/hub",allow_patterns=VOX_FILES)
    hit=False
    try:
        p=Path(snapshot_download(**kwargs,local_files_only=True))
        hit=all((p/f).is_file() and (p/f).stat().st_size>0 for f in VOX_FILES)
    except (OSError,ValueError,LocalEntryNotFoundError):
        hit=False
    if not hit:
        p=Path(snapshot_download(**kwargs,max_workers=3))
        if not all((p/f).is_file() and (p/f).stat().st_size>0 for f in VOX_FILES):
            raise RuntimeError("Incomplete Vox model snapshot")
        vol.commit()
    return str(p),{"model_asset_cache_hit":hit,"model_prepare_seconds":secs(start)}

def indic_gpu_body(name,source_digest,limit,seed,keys,model_dir,vocoder_dir):
    import modal
    from voice_engine import indicf5_benchmark as baseline
    baseline.volume.reload()
    return generate_gpu("indicf5",name,source_digest,limit,seed,keys,model_dir,vocoder_dir,
                        modal.Volume.from_name("webline-voice-lab-private-v1"))

def vox_gpu_body(name,source_digest,limit,seed,keys,model_dir,custom_texts=None):
    import modal
    modal.Volume.from_name("webline-voxcpm2-cache-v1").reload()
    return generate_gpu("voxcpm2",name,source_digest,limit,seed,keys,model_dir,None,
                        modal.Volume.from_name("webline-voice-lab-private-v1"),custom_texts)

def run_plan(args,source_digest):
    import modal
    app=modal.App("webline-voice-lab-preflight")
    volume=modal.Volume.from_name("webline-voice-lab-private-v1",create_if_missing=True)
    img=modal.Image.debian_slim(python_version="3.11").add_local_python_source(
        "voice_engine.lab_benchmark","voice_engine.lab_cache","voice_engine.indicf5_benchmark")
    inspect=app.function(image=img,cpu=.25,memory=512,timeout=60,volumes={LAB:volume},
                         min_containers=0,max_containers=1,scaledown_window=2,retries=0,
                         serialized=True)(inspect_body)
    with app.run():
        return inspect.remote(args.engine,args.reference,source_digest,args.limit,args.seed,args.custom_texts)

def run_gpu(args,source_digest,keys,report):
    import modal
    from voice_engine import indicf5_benchmark as baseline
    lab=modal.Volume.from_name("webline-voice-lab-private-v1")
    opts=dict(min_containers=0,max_containers=1,scaledown_window=2,retries=0,serialized=True)
    modules=("voice_engine.lab_benchmark","voice_engine.lab_cache","voice_engine.indicf5_benchmark")
    if args.engine=="indicf5":
        app=baseline.app
        gpu=app.function(image=baseline.image.add_local_python_source(*modules),gpu="T4",cpu=2,memory=8192,
            timeout=600,startup_timeout=900,volumes={LAB:lab,baseline.CACHE:baseline.volume},**opts)(indic_gpu_body)
        with app.run():
            before=time.monotonic()
            model_dir,vocoder_dir=baseline.prepare_models.remote(baseline.MODEL_REVISION,os.environ.get("HF_TOKEN",""))
            report["model_prepare_remote_wall_seconds"]=secs(before)
            before=time.monotonic()
            result=gpu.remote(args.reference,source_digest,args.limit,args.seed,keys,model_dir,vocoder_dir)
            report["gpu_remote_wall_seconds"]=secs(before)
        return result
    # CPU asset checks/downloads run in a minimal image before the expensive GPU image exists.
    cache=modal.Volume.from_name("webline-voxcpm2-cache-v1",create_if_missing=True)
    prepare_app=modal.App("webline-voice-lab-vox-weights")
    cpu_img=(modal.Image.debian_slim(python_version="3.11").pip_install("huggingface_hub==0.36.2")
             .add_local_python_source(*modules))
    prepare=prepare_app.function(image=cpu_img,cpu=1,memory=2048,timeout=1200,startup_timeout=300,
                                volumes={VOX:cache},**opts)(prepare_vox_body)
    with prepare_app.run():
        before=time.monotonic()
        model_dir,info=prepare.remote()
        report.update(info)
        report["model_prepare_remote_wall_seconds"]=secs(before)
    app=modal.App("webline-voice-lab-vox-t4")
    vox_image=(modal.Image.debian_slim(python_version="3.11")
        .apt_install("git","ffmpeg","libsndfile1")
        .pip_install("torch==2.8.0","torchaudio==2.8.0","transformers==4.56.2",
            "huggingface_hub==0.36.2","numpy==1.26.4","librosa==0.11.0","soundfile==0.13.1",
            "einops==0.8.1","pydantic==2.11.7","safetensors==0.6.2","tqdm==4.67.1")
        .run_commands("python -m pip install --no-deps git+https://github.com/OpenBMB/VoxCPM.git@"+VOX_SOURCE,
                      "python -c 'from voxcpm import VoxCPM; import torch; print(torch.__version__)'")
        .env({"HF_HOME":VOX,"HF_HUB_DISABLE_TELEMETRY":"1"})
        .add_local_python_source(*modules))
    gpu=app.function(image=vox_image,gpu="T4",cpu=2,memory=20480,timeout=600,startup_timeout=1200,
                     volumes={LAB:lab,VOX:cache},**opts)(vox_gpu_body)
    before=time.monotonic()
    with app.run():
        remote_start=time.monotonic()
        result=gpu.remote(args.reference,source_digest,args.limit,args.seed,keys,model_dir,args.custom_texts)
        report["gpu_remote_wall_seconds"]=secs(remote_start)
    report["gpu_app_including_build_wall_seconds"]=secs(before)
    return result

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--engine",choices=["indicf5","voxcpm2"],required=True)
    p.add_argument("--reference",required=True)
    p.add_argument("--limit",type=int,choices=[1,2,3],default=1)
    p.add_argument("--script-blob")
    p.add_argument("--seed",type=int,default=42)
    p.add_argument("--plan-only",action="store_true")
    p.add_argument("--metrics",type=Path,required=True)
    args=p.parse_args()
    args.custom_texts=None
    if args.script_blob:
        from voice_engine.lab_stage import get_opaque_blob
        args.custom_texts=json.loads(get_opaque_blob(args.script_blob))
        if not isinstance(args.custom_texts,list): p.error("Expected JSON list of spoken segments")
        args.limit=len(args.custom_texts)
        spec(args.engine,"",args.limit,args.reference,args.custom_texts)
    if not 0<=args.seed<2**31: p.error("Invalid seed")
    if os.environ.get("GITHUB_ACTIONS")=="true" and os.environ.get("GITHUB_REF")!="refs/heads/voice-model-lab":
        p.error("Only the isolated branch may execute")
    started=time.monotonic()
    for name in ("MODAL_TOKEN_ID","MODAL_TOKEN_SECRET","HF_TOKEN"):
        if name in os.environ:
            os.environ[name]=os.environ[name].strip().strip(chr(34)+chr(39)).strip()
    from voice_engine import indicf5_benchmark as existing
    source_digest=sha(Path(existing.__file__).read_bytes())
    report={"engine":args.engine,"segments_requested":args.limit,"status":"pending",
            "gpu_function_seconds":0,"gpu_remote_wall_seconds":0,"gpu_generated":0}
    try:
        plan_started=time.monotonic()
        plan_result=run_plan(args,source_digest)
        report["preflight_remote_wall_seconds"]=secs(plan_started)
        missing=plan_result["missing"]
        keys=plan_result["keys"]
        report.update({"cpu_preflight_seconds":plan_result["cpu_preflight_seconds"],
                       "segment_cache_hits":args.limit-len(missing),
                       "segment_cache_hit_rate":round((args.limit-len(missing))/args.limit,3)})
        if args.plan_only or not missing:
            report["status"]="plan-only" if args.plan_only else "cache-hit"
        else:
            report.update(run_gpu(args,source_digest,keys,report))
            report["status"]="complete"
    except Exception as exc:
        report["status"]="failed"
        report["failure_type"]=type(exc).__name__
        raise SystemExit("Lab failed: inspect private Modal run for details; no automatic retry.") from None
    finally:
        report.update({"runner_process_cpu_seconds":round(time.process_time(),3),
                       "runner_process_peak_rss_mib":rss_mib(),"runner_client_wall_seconds":secs(started),
                       "actual_billed_cost_usd":None,"cost_note":"Use Modal Usage billing and GitHub run receipt; function seconds exclude startup/idle."})
        # JSON contains only aggregate metrics; no private audio, transcript, hashes or credentials.
        atomic_write(args.metrics,canonical(report))
        print(json.dumps(report,indent=2))
if __name__=="__main__":
    main()
