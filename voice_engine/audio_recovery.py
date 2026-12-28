"""Compare PCM, not WAV metadata; generate reproducible retry seeds."""
import hashlib
import secrets
import wave

def pcm_fingerprint(path):
    with wave.open(str(path),"rb") as f:
        params=f.getparams()
        h=hashlib.sha256(repr(params[:4]).encode())
        while True:
            block=f.readframes(65536)
            if not block:break
            h.update(block)
        return h.hexdigest()

def new_seed(previous=()):
    used=set(previous)
    while True:
        seed=secrets.randbelow(2**31-1)+1
        if seed!=42 and seed not in used:return seed

def changed_segments(before,after):
    if set(before)!=set(after):raise ValueError("Missing replacement segments")
    return sorted(i for i in before if before[i]!=after[i])
