"""One-time encrypted transfer into the existing private Modal lab volume.
Only a public key and an opaque encrypted, unreferenced Git blob cross GitHub.
The private key is created and consumed exclusively in Modal.
"""
import argparse
import base64
import hashlib
import io
import subprocess
import tempfile
import zipfile
import json
import os
from pathlib import Path
import re
import time
import urllib.request
import uuid
import wave
import zlib

LAB=Path("/voice-lab")
VOLUME="webline-voice-lab-private-v1"
AAD=b"techwestnews-voice-lab-oct10-v1"
MAGIC=b"VLAB1"
LIMIT=5_000_000
def rsa_key_path(key_id):
    if not re.fullmatch("[0-9a-f]{32}",key_id):
        raise ValueError("Invalid key id")
    return LAB/"staging"/(key_id+".pem")

def make_key():
    import modal
    from cryptography.hazmat.primitives.asymmetric import rsa
    from cryptography.hazmat.primitives import serialization
    volume=modal.Volume.from_name(VOLUME)
    volume.reload()
    key_id=uuid.uuid4().hex
    path=rsa_key_path(key_id)
    path.parent.mkdir(parents=True,exist_ok=True)
    # Remove stale one-time keys only; never delete reference/weights/checkpoints.
    for old in path.parent.glob("*.pem"):
        if time.time()-old.stat().st_mtime>3600:
            old.unlink()
    key=rsa.generate_private_key(public_exponent=65537,key_size=3072)
    data=key.private_bytes(serialization.Encoding.PEM,serialization.PrivateFormat.PKCS8,
                           serialization.NoEncryption())
    fd=os.open(path,os.O_CREAT|os.O_EXCL|os.O_WRONLY,0o600)
    with os.fdopen(fd,"wb") as out: out.write(data)
    volume.commit()
    pub=key.public_key().public_bytes(serialization.Encoding.PEM,serialization.PublicFormat.SubjectPublicKeyInfo)
    return {"key_id":key_id,"public_key_b64":base64.b64encode(pub).decode(),
            "expires_after_seconds":3600}

def accept_envelope(key_id,sealed,reference="oct10",current_ref_sha=""):
    if reference not in ("oct10","hq-raw"):
        raise ValueError("Unrecognized private reference target")
    import modal
    from cryptography.hazmat.primitives import hashes,serialization
    from cryptography.hazmat.primitives.asymmetric import padding
    from cryptography.hazmat.primitives.ciphers.aead import AESGCM
    from voice_engine.lab_cache import atomic_write
    volume=modal.Volume.from_name(VOLUME)
    volume.reload()
    path=rsa_key_path(key_id)
    if not path.is_file() or time.time()-path.stat().st_mtime>3600:
        raise ValueError("One-time key missing or expired")
    if not sealed.startswith(MAGIC) or not 420<len(sealed)<LIMIT+1024:
        raise ValueError("Invalid encrypted envelope")
    key=serialization.load_pem_private_key(path.read_bytes(),password=None)
    wrapped=sealed[5:389]; nonce=sealed[389:401]; ciphertext=sealed[401:]
    data_key=key.decrypt(wrapped,padding.OAEP(mgf=padding.MGF1(algorithm=hashes.SHA256()),
                        algorithm=hashes.SHA256(),label=None))
    compressed=AESGCM(data_key).decrypt(nonce,ciphertext,AAD)
    d=zlib.decompressobj()
    data=d.decompress(compressed,LIMIT+1)
    if len(data)>LIMIT or not d.eof or d.unused_data:
        raise ValueError("Invalid bounded compressed WAV")
    expected_rate=48000 if reference=="hq-raw" else 24000
    with wave.open(io.BytesIO(data),"rb") as w:
        if (w.getnchannels(),w.getsampwidth(),w.getframerate())!=(1,2,expected_rate):
            raise ValueError("Unexpected mono PCM16 reference rate")
        duration=w.getnframes()/w.getframerate()
        if not 3<=duration<=15 or len(w.readframes(w.getnframes()))!=w.getnframes()*2:
            raise ValueError("Invalid reference duration or size")
    if reference=="hq-raw":
        from voice_engine.indicf5_benchmark import MODEL_REVISION
        baseline=modal.Volume.from_name("webline-indicf5-cache")
        baseline.reload()
        if not re.fullmatch("[0-9a-f]{64}",current_ref_sha) or abs(duration-13.3)>.01:
            raise ValueError("HQ reference must align to verified existing transcript")
        transcript=(Path("/model-cache")/f"personal-v1-{MODEL_REVISION}-{current_ref_sha}.txt").read_text().strip()
        if not transcript or len(transcript)>2000:
            raise ValueError("Invalid existing transcript")
        txt=LAB/"references"/"hq-raw.txt"
        if txt.exists() and txt.read_text()!=transcript:
            raise ValueError("Refusing conflicting transcript")
        if not txt.exists(): atomic_write(txt,transcript.encode())
    target=LAB/"references"/(reference+".wav")
    if target.exists():
        if hashlib.sha256(target.read_bytes()).digest()!=hashlib.sha256(data).digest():
            raise ValueError("Existing private reference differs; refusing overwrite")
    else:
        atomic_write(target,data)
    path.unlink()
    volume.commit()
    return {"status":"staged-private-reference","duration_seconds":round(duration,3),"sample_rate":expected_rate,"bytes":len(data)}
def get_opaque_blob(sha):
    if not re.fullmatch("[0-9a-f]{40}",sha):
        raise ValueError("Invalid blob SHA")
    url="https://api.github.com/repos/whoisnavneet/hinglishvoiceover/git/blobs/"+sha
    token=os.environ.get("GH_TOKEN","")
    headers={"Accept":"application/vnd.github+json","User-Agent":"Private-Voice-Lab"}
    if token: headers["Authorization"]="Bearer "+token
    with urllib.request.urlopen(urllib.request.Request(url,headers=headers),timeout=30) as response:
        payload=json.loads(response.read(8_000_000))
    if payload.get("sha")!=sha or payload.get("encoding")!="base64":
        raise ValueError("Unexpected encrypted blob")
    data=base64.b64decode(payload["content"])
    digest=hashlib.sha1(("blob "+str(len(data))+"\0").encode()+data).hexdigest()
    if digest!=sha: raise ValueError("Encrypted blob digest mismatch")
    return data

def export_result(pem):
    import modal
    from cryptography.hazmat.primitives import hashes,serialization
    from cryptography.hazmat.primitives.asymmetric import padding,rsa
    from cryptography.hazmat.primitives.ciphers.aead import AESGCM
    from voice_engine.lab_cache import read_checkpoint
    vol=modal.Volume.from_name(VOLUME)
    vol.reload()
    public=serialization.load_pem_public_key(pem)
    if not isinstance(public,rsa.RSAPublicKey) or public.key_size!=3072:
        raise ValueError("Expected ephemeral 3072-bit RSA public key")
    matches=[]
    for path in (LAB/"batches"/"voxcpm2"/"oct10").glob("*.json"):
        record=json.loads(path.read_text())
        if record.get("seed")==42 and record.get("rate")==48000 and len(record.get("keys",[]))==1:
            matches.append(record)
    if len(matches)!=1:
        raise ValueError("Expected one unique successful one-segment batch")
    key=matches[0]["keys"][0]
    if not re.fullmatch("[0-9a-f]{64}",key):
        raise ValueError("Invalid result key")
    root=LAB/"results"
    quality=read_checkpoint(root,key,48000)
    if quality is None:
        raise ValueError("Private output failed checkpoint verification")
    data=(root/key/"audio.wav").read_bytes()
    data_key=AESGCM.generate_key(bit_length=256)
    nonce=os.urandom(12)
    wrapped=public.encrypt(data_key,padding.OAEP(mgf=padding.MGF1(algorithm=hashes.SHA256()),
                          algorithm=hashes.SHA256(),label=None))
    sealed=MAGIC+wrapped+nonce+AESGCM(data_key).encrypt(nonce,zlib.compress(data,9),
            b"techwestnews-voice-lab-result-v1")
    return sealed,{"status":"sealed-private-result","quality":quality,"ciphertext_bytes":len(sealed)}

def prepare_compare(current):
    import modal
    from voice_engine.lab_cache import atomic_write
    from voice_engine.indicf5_benchmark import MODEL_REVISION
    lab=modal.Volume.from_name(VOLUME)
    lab.reload()
    baseline=modal.Volume.from_name("webline-indicf5-cache")
    baseline.reload()
    references=LAB/"references"
    original=references/"oct10.wav"
    clean=references/"oct10-clean.wav"
    if not original.is_file():
        raise ValueError("Approved October reference not staged")
    with wave.open(io.BytesIO(current),"rb") as w:
        if (w.getnchannels(),w.getsampwidth(),w.getframerate())!=(1,2,24000):
            raise ValueError("Unexpected current reference encoding")
    refsha=hashlib.sha256(current).hexdigest()
    cached=Path("/model-cache")/f"personal-v1-{MODEL_REVISION}-{refsha}.txt"
    if not cached.is_file():
        raise ValueError("Current IndicF5 reference transcript cache not found; no GPU started")
    transcript=cached.read_text().strip()
    if not transcript or len(transcript)>2000:
        raise ValueError("Invalid existing transcript; no GPU started")
    if not clean.is_file():
        with tempfile.TemporaryDirectory() as temp:
            path=Path(temp)/"clean.wav"
            subprocess.run(["ffmpeg","-hide_banner","-loglevel","error","-y","-i",str(original),
                            "-af","highpass=f=70,afftdn=nr=9:nf=-35:tn=1",
                            "-ac","1","-ar","24000","-c:a","pcm_s16le",str(path)],check=True)
            data=path.read_bytes()
            with wave.open(io.BytesIO(data),"rb") as w:
                if (w.getnchannels(),w.getsampwidth(),w.getframerate())!=(1,2,24000) or not 9.3<=w.getnframes()/w.getframerate()<=9.5:
                    raise ValueError("Unexpected cleaned reference format")
            atomic_write(clean,data)
    for target,data in [(references/"current-compare.wav",current),
                        (references/"current-compare.txt",transcript.encode())]:
        if target.exists() and target.read_bytes()!=data:
            raise ValueError("Refusing to overwrite existing comparison reference")
        if not target.exists(): atomic_write(target,data)
    lab.commit()
    return {"status":"comparison-references-ready","vox_reference":"October light denoise",
            "indic_reference":"current production reference with cached transcript","gpu_used":False}

def export_comparison(pem,reference="oct10"):
    if reference not in ("oct10","hq-raw"): raise ValueError("Unknown comparison reference set")
    import modal
    from cryptography.hazmat.primitives import hashes,serialization
    from cryptography.hazmat.primitives.asymmetric import padding,rsa
    from cryptography.hazmat.primitives.ciphers.aead import AESGCM
    from voice_engine.lab_cache import read_checkpoint
    vol=modal.Volume.from_name(VOLUME)
    vol.reload()
    public=serialization.load_pem_public_key(pem)
    if not isinstance(public,rsa.RSAPublicKey) or public.key_size!=3072:
        raise ValueError("Expected ephemeral 3072-bit RSA public key")
    out=io.BytesIO()
    summary={}
    with zipfile.ZipFile(out,"w",compression=zipfile.ZIP_DEFLATED) as package:
        for engine,name,rate in [("voxcpm2","hq-raw" if reference=="hq-raw" else "oct10-clean",48000),("indicf5","hq-raw" if reference=="hq-raw" else "current-compare",24000)]:
            records=[]
            for path in (LAB/"batches"/engine/name).glob("*.json"):
                record=json.loads(path.read_text())
                if record.get("seed")==42 and record.get("rate")==rate and len(record.get("keys",[]))==1:
                    records.append(record)
            if len(records)!=1:
                raise ValueError("Expected unique comparison result")
            key=records[0]["keys"][0]
            if not re.fullmatch("[0-9a-f]{64}",key):
                raise ValueError("Invalid result key")
            root=LAB/"results"
            quality=read_checkpoint(root,key,rate)
            if quality is None: raise ValueError("Invalid checkpoint")
            package.writestr(engine+".wav",(root/key/"audio.wav").read_bytes())
            summary[engine]=quality
    raw=out.getvalue()
    data_key=AESGCM.generate_key(bit_length=256)
    nonce=os.urandom(12)
    wrapped=public.encrypt(data_key,padding.OAEP(mgf=padding.MGF1(algorithm=hashes.SHA256()),
                          algorithm=hashes.SHA256(),label=None))
    sealed=MAGIC+wrapped+nonce+AESGCM(data_key).encrypt(nonce,raw,
            b"techwestnews-voice-lab-comparison-v1")
    return sealed,{"status":"sealed-private-comparison","quality":summary,"ciphertext_bytes":len(sealed)}

def export_voice(pem,texts):
    import modal
    from cryptography.hazmat.primitives import hashes,serialization
    from cryptography.hazmat.primitives.asymmetric import padding,rsa
    from cryptography.hazmat.primitives.ciphers.aead import AESGCM
    from voice_engine.lab_benchmark import keys_for
    from voice_engine.lab_cache import read_checkpoint
    vol=modal.Volume.from_name(VOLUME)
    vol.reload()
    public=serialization.load_pem_public_key(pem)
    if not isinstance(public,rsa.RSAPublicKey) or public.key_size!=3072:
        raise ValueError("Expected ephemeral 3072-bit RSA public key")
    keys=keys_for("voxcpm2","hq-raw","",len(texts),42,texts)
    out=io.BytesIO()
    summary=[]
    with zipfile.ZipFile(out,"w",compression=zipfile.ZIP_DEFLATED) as package:
        for i,key in enumerate(keys):
            root=LAB/"results"
            quality=read_checkpoint(root,key,48000)
            if quality is None: raise ValueError("Missing or invalid checkpoint")
            package.writestr(f"segment-{i:02d}.wav",(root/key/"audio.wav").read_bytes())
            summary.append(quality)
    data_key=AESGCM.generate_key(bit_length=256)
    nonce=os.urandom(12)
    wrapped=public.encrypt(data_key,padding.OAEP(mgf=padding.MGF1(algorithm=hashes.SHA256()),algorithm=hashes.SHA256(),label=None))
    sealed=MAGIC+wrapped+nonce+AESGCM(data_key).encrypt(nonce,out.getvalue(),b"techwestnews-voice-lab-custom-v1")
    return sealed,{"status":"sealed-private-voice","quality":summary,"ciphertext_bytes":len(sealed)}

def main():
    p=argparse.ArgumentParser()
    p.add_argument("action",choices=["key","stage","export","prepare-compare","export-compare","export-voice"])
    p.add_argument("--key-id")
    p.add_argument("--reference",choices=["oct10","hq-raw"],default="oct10")
    p.add_argument("--blob")
    p.add_argument("--script-blob")
    p.add_argument("--metrics",type=Path,required=True)
    p.add_argument("--sealed-output",type=Path)
    args=p.parse_args()
    if os.environ.get("GITHUB_ACTIONS")=="true" and os.environ.get("GITHUB_REF")!="refs/heads/voice-model-lab":
        p.error("Isolated branch only")
    for name in ("MODAL_TOKEN_ID","MODAL_TOKEN_SECRET"):
        if name in os.environ:
            os.environ[name]=os.environ[name].strip().strip(chr(34)+chr(39)).strip()
    import modal
    app=modal.App("webline-voice-lab-private-stage")
    volume=modal.Volume.from_name(VOLUME,create_if_missing=True)
    image=(modal.Image.debian_slim(python_version="3.11")
           .pip_install("cryptography==45.0.7")
           .add_local_python_source("voice_engine.lab_stage","voice_engine.lab_cache"))
    opts=dict(image=image,cpu=.25,memory=512,min_containers=0,max_containers=1,
              scaledown_window=2,retries=0,timeout=120,serialized=True,volumes={str(LAB):volume})
    if args.action=="key":
        fn=app.function(**opts)(make_key)
        with app.run(): result=fn.remote()
    elif args.action=="stage":
        sealed=get_opaque_blob(args.blob)
        if not args.key_id: p.error("key ID required")
        if args.reference=="hq-raw":
            baseline=modal.Volume.from_name("webline-indicf5-cache")
            image=image.add_local_python_source("voice_engine.indicf5_benchmark")
            stage_opts=dict(opts,image=image,volumes={str(LAB):volume,"/model-cache":baseline})
            current_sha=hashlib.sha256(Path("voice_engine/voice_samples/indicf5_voice_reference.wav").read_bytes()).hexdigest()
            fn=app.function(**stage_opts)(accept_envelope)
            with app.run(): result=fn.remote(args.key_id,sealed,args.reference,current_sha)
        else:
            fn=app.function(**opts)(accept_envelope)
            with app.run(): result=fn.remote(args.key_id,sealed)
    elif args.action=="prepare-compare":
        # Tiny CPU-only image; reuse the production reference and cached transcript.
        baseline=modal.Volume.from_name("webline-indicf5-cache")
        cpu_image=(modal.Image.debian_slim(python_version="3.11").apt_install("ffmpeg")
                   .add_local_python_source("voice_engine.lab_stage","voice_engine.lab_cache","voice_engine.indicf5_benchmark"))
        prepare_opts=dict(opts,image=cpu_image,cpu=1,memory=1024,
                          volumes={str(LAB):volume,"/model-cache":baseline})
        fn=app.function(**prepare_opts)(prepare_compare)
        with app.run():
            result=fn.remote(Path("voice_engine/voice_samples/indicf5_voice_reference.wav").read_bytes())
    else:
        if not args.sealed_output: p.error("Encrypted output path required")
        pem=get_opaque_blob(args.blob)
        if args.action=="export-voice":
            texts=json.loads(get_opaque_blob(args.script_blob))
            export_opts=dict(opts,image=image.add_local_python_source("voice_engine.lab_benchmark"))
            fn=app.function(**export_opts)(export_voice)
            with app.run(): sealed,result=fn.remote(pem,texts)
        else:
            fn=app.function(**opts)(export_comparison if args.action=="export-compare" else export_result)
            with app.run():
                if args.action=="export-compare": sealed,result=fn.remote(pem,args.reference)
                else: sealed,result=fn.remote(pem)
        args.sealed_output.parent.mkdir(parents=True,exist_ok=True)
        args.sealed_output.write_bytes(sealed)
    args.metrics.write_text(json.dumps(result,indent=2))
    print(json.dumps(result,indent=2)) # public key or aggregate confirmation ONLY
if __name__=="__main__": main()
