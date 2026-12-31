"""Isolated, privately sealed Svara vs VoxCPM2 inference test.

Model and codec pins: https://huggingface.co/kenpath/svara-tts-voiceclone-beta
https://huggingface.co/hubertsiuzdak/snac_24khz
Prompt protocol and token bands follow Kenpath/svara-tts-inference's encoder/constants.
No remote APIs, no public voice reference/output, no production modification.
"""
import argparse, contextlib, io, json, os, random, re, time, uuid, zipfile
from pathlib import Path
from voice_engine import lab_kitten_pair as base
from voice_engine import lab_benchmark as vox
from voice_engine import lab_chatterbox as cb
from voice_engine.lab_cache import atomic_write, canonical, sha, wav_quality
from voice_engine.lab_stage import MAGIC, get_opaque_blob
from voice_engine.lab_vox_ending import raw_tail_quality

SCRIPT="आपका laptop slow है? नया SSD लेने से पहले Task Manager खोलिए। हो सकता है कि एक Startup App आपकी पूरी speed खा रही हो।"
STYLE="(confident, energetic Indian tech creator, conversational, natural emphasis, slightly faster)"
SVARA_TEXT=SCRIPT+" <happy>"
MODEL="kenpath/svara-tts-voiceclone-beta"
MODEL_REV="5cd3c47bb8705466b4920b161c24a4e6161d43cf"
SNAC_MODEL="hubertsiuzdak/snac_24khz"
SNAC_REV="d73ad176a12188fcf4f360ba3bf2c2fbbe8f58ec"
CACHE="/svara-cache"; VOL="webline-svara-clone-cache-v1"
SEED=42; MAX_TOKENS=1500
LAB=base.LAB; VOLUME=base.VOLUME
MODULES=(*base.MODULES,"voice_engine.lab_svara_pair")
AUDIO_BASE=128266; BAND_SIZE=4096
BOS=128000; EOT=128009; AUDIO=156939
SOH=128259; EOH=128260; SOAI=128261; EOAI=128262
SOS=128257; EOS=128258; PAD=128263

def interleave_reference(streams):
    a,b,c=streams
    n=len(a)
    if n<1 or len(b)!=2*n or len(c)!=4*n: raise ValueError("Unexpected SNAC frames")
    arr=[]
    for i in range(n):
        frame=[a[i],b[2*i],c[4*i],c[4*i+1],b[2*i+1],c[4*i+2],c[4*i+3]]
        if not all(0<=x<BAND_SIZE for x in frame):raise ValueError("Invalid codec values")
        arr.extend(x+AUDIO_BASE+j*BAND_SIZE for j,x in enumerate(frame))
    return arr

def decode_bands(tokens):
    if not tokens or len(tokens)%7:raise ValueError("Incomplete audio frame")
    values=[x-AUDIO_BASE-(i%7)*BAND_SIZE for i,x in enumerate(tokens)]
    if not all(0<=x<BAND_SIZE for x in values):raise ValueError("Unexpected token / invalid audio band")
    a,b,c=[],[],[]
    for i in range(0,len(values),7):
        q=values[i:i+7];a.append(q[0]);b.extend((q[1],q[4]));c.extend((q[2],q[3],q[5],q[6]))
    return a,b,c

def prepare_svara():
    import modal
    from huggingface_hub import snapshot_download
    from huggingface_hub.errors import LocalEntryNotFoundError
    vol=modal.Volume.from_name(VOL);vol.reload()
    t=time.monotonic();hit=True
    required=["config.json","model.safetensors.index.json","model-00001-of-00002.safetensors","model-00002-of-00002.safetensors","tokenizer.json","tokenizer_config.json","special_tokens_map.json"]
    codec_files=["config.json","pytorch_model.bin"]
    def fetch(repo,rev,files):
        nonlocal hit
        kw=dict(repo_id=repo,revision=rev,cache_dir=CACHE+"/hub",allow_patterns=files)
        try:path=Path(snapshot_download(**kw,local_files_only=True))
        except (LocalEntryNotFoundError,OSError,ValueError):
            path=Path(snapshot_download(**kw,max_workers=3));hit=False
        if not all((path/f).is_file() and (path/f).stat().st_size>0 for f in files):raise RuntimeError("Incomplete model snapshot")
        return path
    m=fetch(MODEL,MODEL_REV,required)
    s=fetch(SNAC_MODEL,SNAC_REV,codec_files)
    cfg=json.loads((m/"config.json").read_text())
    if cfg.get("model_type")!="llama" or cfg.get("vocab_size")!=156940 or cfg.get("num_hidden_layers")!=28 or cfg.get("auto_map"):raise RuntimeError("Unexpected checkpoint config")
    if not hit:vol.commit()
    return str(m),str(s),{"model_asset_cache_hit":hit,"model_prepare_seconds":vox.secs(t),"weight_bytes":sum((m/f).stat().st_size for f in required if f.endswith(".safetensors"))}

def image_svara():
    import modal
    return (modal.Image.debian_slim(python_version="3.11").apt_install("ffmpeg","libsndfile1")
      .pip_install("torch==2.8.0","torchaudio==2.8.0","transformers==4.56.2","huggingface_hub==0.36.2",
        "accelerate==1.10.1","numpy==1.26.4","einops==0.8.1","safetensors==0.6.2","soundfile==0.13.1","snac==1.2.1")
      .run_commands("python -c 'from snac import SNAC; from transformers import AutoModelForCausalLM,AutoTokenizer; import torch,torchaudio'")
      .env({"HF_HOME":CACHE,"HF_HUB_OFFLINE":"1","HF_HUB_DISABLE_TELEMETRY":"1","TOKENIZERS_PARALLELISM":"false"})
      .add_local_python_source(*MODULES))

def run_svara(model_dir,codec_dir,pair,reference_sha):
    import modal, numpy as np, torch, torchaudio, soundfile as sf
    from snac import SNAC
    from transformers import AutoTokenizer,AutoModelForCausalLM
    start=time.monotonic()
    volume=modal.Volume.from_name(VOLUME);volume.reload();modal.Volume.from_name(VOL).reload()
    ref,data,transcript=vox.read_reference(base.REFERENCE,"voxcpm2")
    if not transcript or [sha(data),sha(transcript.encode())]!=reference_sha:raise RuntimeError("Private reference changed")
    target=base.pair_dir(pair)/"svara.wav"
    if target.exists():raise RuntimeError("Duplicate generation blocked")
    if not torch.cuda.is_available() or "T4" not in torch.cuda.get_device_name(0):raise RuntimeError("Expected T4")
    props=torch.cuda.get_device_properties(0)
    if props.total_memory<14*1024**3:raise RuntimeError("Insufficient GPU VRAM")
    torch.set_num_threads(2);random.seed(SEED);np.random.seed(SEED);torch.manual_seed(SEED);torch.cuda.manual_seed_all(SEED)
    torch.cuda.reset_peak_memory_stats()
    with vox.GpuSampler() as sampler, torch.inference_mode(), open(os.devnull,"w") as sink,contextlib.redirect_stdout(sink),contextlib.redirect_stderr(sink):
        t=time.monotonic()
        tok=AutoTokenizer.from_pretrained(model_dir,local_files_only=True,trust_remote_code=False)
        if len(tok)!=156940:raise RuntimeError("Unexpected vocabulary")
        codec=SNAC(**json.loads((Path(codec_dir)/"config.json").read_text()))
        codec.load_state_dict(torch.load(str(Path(codec_dir)/"pytorch_model.bin"),map_location="cpu",weights_only=True),strict=True)
        codec=codec.eval().to("cuda")
        model=AutoModelForCausalLM.from_pretrained(model_dir,local_files_only=True,trust_remote_code=False,use_safetensors=True,torch_dtype=torch.float16,
          device_map={"":"cuda:0"},attn_implementation="sdpa").eval()
        torch.cuda.synchronize();load=vox.secs(t)
        t=time.monotonic(); wave,sr=sf.read(str(ref),dtype="float32",always_2d=True)
        signal=torch.from_numpy(wave.mean(axis=1))
        if sr!=24000:signal=torchaudio.functional.resample(signal,sr,24000)
        streams=codec.encode(signal[None,None,:].to("cuda"))
        ref_ids=interleave_reference([x[0].detach().cpu().tolist() for x in streams])
        def human(text):return [SOH,AUDIO,*tok.encode(text,add_special_tokens=False),EOH,EOT]
        prompt=[BOS,*human(transcript),SOAI,SOS,*ref_ids,EOS,EOAI,EOT,*human(SVARA_TEXT),SOAI,SOS]
        input_ids=torch.tensor([prompt],dtype=torch.long,device="cuda")
        if input_ids.shape[1]>8000:raise RuntimeError("Reference unexpectedly large")
        torch.cuda.synchronize();condition=vox.secs(t)
        t=time.monotonic()
        ids=model.generate(input_ids=input_ids,attention_mask=torch.ones_like(input_ids),
            do_sample=True,temperature=.7,top_p=.8,repetition_penalty=1.1,
            use_cache=True,max_new_tokens=MAX_TOKENS,eos_token_id=EOS,pad_token_id=PAD,num_return_sequences=1)
        tokens=ids[0,input_ids.shape[1]:].detach().cpu().tolist()
        torch.cuda.synchronize();synth=vox.secs(t)
        if not tokens or tokens[-1]!=EOS:raise RuntimeError("Svara reached token cap or failed EOS; no retry")
        tokens=tokens[:-1]; trailing=len(tokens)%7
        if trailing:tokens=tokens[:-trailing]
        streams=decode_bands(tokens)
        t=time.monotonic();audio=codec.decode([torch.tensor([x],device="cuda",dtype=torch.long) for x in streams])
        aud=audio.detach().float().cpu().numpy().squeeze()
        torch.cuda.synchronize();decode_seconds=vox.secs(t)
        raw=vox.encode_pcm(aud,24000);q=wav_quality(raw,24000);tail=raw_tail_quality(raw,24000)
        if not 3.0<=q["seconds"]<=25:raise RuntimeError("Unexpected sample duration")
        atomic_write(target,raw);atomic_write(target.with_suffix(".json"),canonical({"sha256":sha(raw),"rate":24000,"quality":q}));volume.commit()
    return {"gpu_generated":1,"gpu_function_seconds":vox.secs(start),"load_seconds":load,"reference_seconds":condition,
      "synthesis_seconds":synth,"decode_seconds":decode_seconds,"synthesis_realtime_factor":round((synth+decode_seconds)/q["seconds"],3),
      "quality":q,"tail":tail,"native_sample_rate":24000,"generated_audio_tokens":len(tokens),"trailing_partial_tokens":trailing,
      "end_token_verified":True,"peak_allocated_vram_mib":round(torch.cuda.max_memory_allocated()/1048576,1),
      "peak_reserved_vram_mib":round(torch.cuda.max_memory_reserved()/1048576,1),"gpu_host_peak_rss_mib":vox.rss_mib(),**sampler.report()}

def run_vox(model_dir,pair,refsha):
    base.SCRIPT=SCRIPT;base.STYLE=STYLE
    return base.run_one("voxcpm2",model_dir,pair,refsha)

def export_pair(pem,pair):
    import modal
    from cryptography.hazmat.primitives import hashes
    from cryptography.hazmat.primitives.asymmetric import padding
    from cryptography.hazmat.primitives.ciphers.aead import AESGCM
    public=cb.validate_public_key(pem);modal.Volume.from_name(VOLUME).reload()
    buf=io.BytesIO(); summary={}
    with zipfile.ZipFile(buf,"w",compression=zipfile.ZIP_DEFLATED) as package:
        for name,rate in (("voxcpm2",48000),("svara",24000)):
            path=base.pair_dir(pair)/(name+".wav")
            raw=path.read_bytes();record=json.loads(path.with_suffix(".json").read_bytes());q=wav_quality(raw,rate)
            if record!={"sha256":sha(raw),"rate":rate,"quality":q}:raise RuntimeError("Fresh pair integrity failed")
            package.writestr(name+".wav",raw);summary[name]=q
    k=AESGCM.generate_key(bit_length=256);n=os.urandom(12)
    w=public.encrypt(k,padding.OAEP(mgf=padding.MGF1(algorithm=hashes.SHA256()),algorithm=hashes.SHA256(),label=None))
    return MAGIC+w+n+AESGCM(k).encrypt(n,buf.getvalue(),b"techwestnews-voice-lab-comparison-v1"),summary

def main():
    p=argparse.ArgumentParser();p.add_argument("--public-key-blob",required=True);p.add_argument("--metrics",type=Path,required=True);p.add_argument("--sealed-output",type=Path,required=True);a=p.parse_args()
    if os.environ.get("GITHUB_ACTIONS")!="true" or os.environ.get("GITHUB_REF")!="refs/heads/voice-model-lab":p.error("Isolated branch only")
    if not re.fullmatch("[0-9a-f]{40}",a.public_key_blob):p.error("Invalid key blob")
    for name in ("MODAL_TOKEN_ID","MODAL_TOKEN_SECRET"):
        if name in os.environ:os.environ[name]=os.environ[name].strip().strip(chr(34)+chr(39)).strip()
    import modal
    start=time.monotonic();pair=uuid.uuid4().hex
    report={"status":"pending","fresh":True,"paired":True,"actual_billed_cost_usd":None,"engines":{}}
    common=dict(min_containers=0,max_containers=1,scaledown_window=2,retries=0,serialized=True)
    try:
        pem=get_opaque_blob(a.public_key_blob);lab=modal.Volume.from_name(VOLUME)
        cpu_img=modal.Image.debian_slim(python_version="3.11").pip_install("cryptography==45.0.7").add_local_python_source(*MODULES)
        app=modal.App("webline-svara-pair-preflight")
        check=app.function(image=cpu_img,cpu=.25,memory=512,timeout=90,volumes={LAB:lab},**common)(base.inspect)
        with app.run():refsha=check.remote(pem,pair)
        sc=modal.Volume.from_name(VOL,create_if_missing=True)
        img=modal.Image.debian_slim(python_version="3.11").pip_install("huggingface_hub==0.36.2").add_local_python_source(*MODULES)
        app=modal.App("webline-svara-private-weights")
        prep=app.function(image=img,cpu=1,memory=2048,timeout=900,startup_timeout=300,volumes={CACHE:sc},**common)(prepare_svara)
        with app.run():md,sd,report["engines"]["svara"]=prep.remote()
        app=modal.App("webline-svara-pair-t4")
        gpu=app.function(image=image_svara(),cpu=2,memory=20480,gpu="T4",timeout=240,startup_timeout=1200,volumes={LAB:lab,CACHE:sc},**common)(run_svara)
        t=time.monotonic()
        with app.run():report["engines"]["svara"].update(gpu.remote(md,sd,pair,refsha))
        report["engines"]["svara"]["gpu_app_wall_seconds"]=vox.secs(t)
        vc=modal.Volume.from_name(base.VOX_CACHE)
        app=modal.App("webline-svara-pair-vox-weights")
        prep=app.function(image=img,cpu=1,memory=2048,timeout=900,startup_timeout=300,volumes={vox.VOX:vc},**common)(vox.prepare_vox_body)
        with app.run():vd,report["engines"]["voxcpm2"]=prep.remote()
        app=modal.App("webline-svara-pair-vox-t4")
        gpu=app.function(image=base.image_for("voxcpm2").add_local_python_source("voice_engine.lab_svara_pair"),cpu=2,memory=20480,gpu="T4",timeout=240,startup_timeout=1200,volumes={LAB:lab,vox.VOX:vc},**common)(run_vox)
        t=time.monotonic()
        with app.run():report["engines"]["voxcpm2"].update(gpu.remote(vd,pair,refsha))
        report["engines"]["voxcpm2"]["gpu_app_wall_seconds"]=vox.secs(t)
        app=modal.App("webline-svara-pair-export")
        fn=app.function(image=cpu_img,cpu=.25,memory=512,timeout=90,volumes={LAB:lab},**common)(export_pair)
        with app.run():sealed,q=fn.remote(pem,pair)
        atomic_write(a.sealed_output,sealed);report["quality"]=q;report["status"]="complete"
    except Exception as e:
        report["status"]="failed";report["failure_type"]=type(e).__name__
        raise SystemExit("Private paired test failed. No retry or fallback.") from None
    finally:
        report["runner_client_wall_seconds"]=vox.secs(start);report["runner_process_peak_rss_mib"]=vox.rss_mib()
        atomic_write(a.metrics,canonical(report));print(json.dumps(report,indent=2))

if __name__=="__main__":main()
