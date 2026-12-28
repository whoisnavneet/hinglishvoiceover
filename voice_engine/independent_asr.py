"""Independent, unprompted Hindi ASR for investigating suspect acoustic timings."""
import json, sys, wave, os
from pathlib import Path
import numpy as np
from faster_whisper import WhisperModel
p=Path(sys.argv[1])
parts=json.loads((p/"narration.json").read_text())["segments"]
bounds=json.loads((p/"segments.json").read_text())
with wave.open(str(p/"audio.wav"),"rb") as f:
    assert f.getnchannels()==1 and f.getsampwidth()==2
    sr=f.getframerate()
    audio=np.frombuffer(f.readframes(f.getnframes()),dtype="<i2").astype(np.float32)/32768.0
# Whisper uses 16k PCM. Do not provide a transcript or expected values as a prompt.
from scipy.signal import resample_poly
from math import gcd
g=gcd(sr,16000)
model_name=os.getenv("ASR_MODEL","large-v3-turbo")
assert model_name in ("large-v3-turbo","large-v3")
model=WhisperModel(model_name,device="cpu",compute_type="int8",cpu_threads=4,num_workers=1)
results=[]
for i,(a,b) in enumerate(bounds):
    pcm=resample_poly(audio[round(a*sr):round(b*sr)],16000//g,sr//g).astype(np.float32)
    segments,info=model.transcribe(pcm,language="hi",task="transcribe",beam_size=5,temperature=0,word_timestamps=True,condition_on_previous_text=False,vad_filter=False)
    spans=list(segments)
    words=[{"word":w.word.strip(),"start":round(a+w.start,3),"end":round(a+w.end,3),"probability":round(w.probability,4)} for s in spans for w in s.words or []]
    result={"segment":i,"expected":parts[i]["spoken"],"recognized":" ".join(s.text.strip() for s in spans),"words":words,"mean_logprob":[s.avg_logprob for s in spans]}
    results.append(result)
    print(json.dumps(result,ensure_ascii=False),flush=True)
(p/"independent-asr.json").write_text(json.dumps({"model":"faster-whisper/"+model_name,"language":"hi","segments":results,"note":"Independent ASR diagnostic, not approved timing data"},ensure_ascii=False,indent=2),encoding="utf-8")
