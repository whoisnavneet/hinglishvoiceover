"""MMS CTC forced alignment on final PCM. Explicit spoken/display mapping."""
import json, re, sys, wave, math
from pathlib import Path
import torch, torchaudio, uroman
from torchaudio.pipelines import MMS_FA
from voice_engine.reel import stamp
p=Path(sys.argv[1])
parts=json.loads((p/"narration.json").read_text())["segments"]
bounds=json.loads((p/"segments.json").read_text())
torch.set_num_threads(4)
model=MMS_FA.get_model().eval(); tokenizer=MMS_FA.get_tokenizer(); aligner=MMS_FA.get_aligner()
roman=uroman.Uroman()
with wave.open(str(p/"audio.wav"),"rb") as wav:
    assert wav.getsampwidth()==2 and wav.getnchannels()==1, "Expected mono PCM16"
    sr=wav.getframerate()
    waveform=torch.frombuffer(bytearray(wav.readframes(wav.getnframes())),dtype=torch.int16).float().unsqueeze(0)/32768.0
assert len(parts)==len(bounds)==7
out=[]; captions=[]
for i,(part,(a,b)) in enumerate(zip(parts,bounds)):
    clip=waveform[:,round(a*sr):round(b*sr)]
    clip=torchaudio.functional.resample(clip,sr,MMS_FA.sample_rate)
    spoken=part["spoken"].split()
    tokens=[re.sub("[^a-z']","",roman.romanize_string(s).lower()) for s in spoken]
    if any(not t for t in tokens): raise ValueError(f"Unsupported word in segment {i}")
    with torch.inference_mode(): emission,_=model(clip)
    spans=aligner(emission[0],tokenizer(tokens))
    assert len(spans)==len(spoken)
    ratio=clip.shape[-1]/MMS_FA.sample_rate/emission.shape[1]
    voice=[]
    for word,ss in zip(spoken,spans):
        score=sum(float(s.score)*(s.end-s.start) for s in ss)/sum(s.end-s.start for s in ss)
        voice.append({"word":word,"start":round(a+ss[0].start*ratio,4),"end":round(min(b,a+ss[-1].end*ratio),4),"confidence":round(score,4)})
    # Low-confidence speech blocks production, no invented offsets.
    if min(x["confidence"] for x in voice)<0.025 or sum(x["confidence"] for x in voice)/len(voice)<0.20:
        raise RuntimeError(f"Low-confidence alignment in segment {i}")
    groups=[]; k=0
    for display,said in part["mapping"]:
        n=len(said.split()); ss=voice[k:k+n]; k+=n
        groups.append({"text":display,"start":ss[0]["start"],"end":ss[-1]["end"]})
    assert k==len(voice)
    # Preserve multiword spoken forms (e.g. ₹23,999) as one display highlight.
    chunks=[]
    for g in groups:
        if not chunks or len(chunks[-1])>=5 or sum(len(x["text"]) for x in chunks[-1])+len(g["text"])>40: chunks.append([])
        chunks[-1].append(g)
    for c in chunks:
        captions.append(f"{len(captions)+1}\n{stamp(c[0]['start'],True)} --> {stamp(c[-1]['end'],True)}\n{' '.join(x['text'] for x in c)}\n")
    out.append({"start":a,"end":b,"words":groups,"voice_words":voice,"captions":chunks})
(p/"timings.json").write_text(json.dumps({"method":"MMS_FA_CTC","segments":out,"sample_rate":sr,"frame_step_seconds":ratio,"accuracy_note":"acoustic estimates, not independently verified +/-50 ms"},ensure_ascii=False,indent=2))
(p/"captions.srt").write_text("\n".join(captions),encoding="utf-8")
