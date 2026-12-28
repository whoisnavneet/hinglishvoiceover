"""MMS CTC forced alignment on final PCM. Explicit spoken/display mapping."""
import json, re, sys, wave, math
from pathlib import Path
import torch, torchaudio, uroman
from torchaudio.pipelines import MMS_FA
from voice_engine.reel import stamp
from voice_engine.hindi_ctc import HindiAligner, ALIGNMENT_VERSION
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

# Uroman sometimes uses a Sanskrit transliteration for a phonetic English
# borrowing. These are alternative spellings of the SAME spoken word.
ALIASES={
    "नौ":["nau","no","naw","nou"],
    "सौ":["sau","so","saw","sou"],
    "पाँच":["panch","paanch","panc","paanchh","paanch"],
    "हज़ार":["hazar","hazaar","hajar","hajaar","hzaar","hzar"],
    "हजार":["hazar","hazaar","hajar","hajaar","hzaar","hzar"],
    "ने":["ne","ney","nae","nee"],
    "पचास":["pachaas","pachas","pacaas","pacas"],
    "दो":["do","dou","doo"],
    "नथिंग":["nothing","nathing","nathinga"],
    "फोन":["phone","fon","phon"],
    "फोर":["four","for","phor"],
    "सी":["see","si","cee"],
    "लॉन्च":["launch","lonch","lanch"],
    "मेगापिक्सल":["megapixel","megapiksal","megapiksəl"],
    "एमएएच":["emayech","mah","emaeh","emaaech"],
    "बैटरी":["battery","batari","baitari","bateri"],
    "तेईस":["teis","teees","teisa"],
    "निन्यानवे":["ninyanve","ninyanave","ninyaanave"],
    "रुपये":["rupaye","rupye","rupaya"],
    "सिक्योरिटी":["security","sikyoriṭi","sikyuriti"],
    "एन्क्रिप्शन":["encryption","enkripshan","enkripshn"],
    "गार्डरेल्स":["guardrails","gardrels","gardrails"],
    "स्मार्टफोन":["smartphone","smartfon"],
    "फाइव":["five","faiv","phaiv"],
    "जियो":["jio","jiyo"],
    "एआई":["ai","aiai","eeai"],
    "वीआई":["vi","viai","veeai"],
    "टेकवेस्टन्यूज़":["techwestnews","tekvestnyuz","tekvestnews"]
}
def clean(s):
    return re.sub("[^a-z']","",s.lower())
def variants(word, token):
    key=re.sub(r"[।,?!]+$","",word)
    v=[token]+[clean(x) for x in ALIASES.get(key,[])]
    # A terminal inherent 'a' in written Hindi is frequently silent.
    if token.endswith("a") and len(token)>2: v.append(token[:-1])
    if "ph" in token: v.append(token.replace("ph","f"))
    if "j" in token and "़" in key: v.append(token.replace("j","z"))
    return list(dict.fromkeys(x for x in v if x))
def evaluate(emission,tokens):
    spans=aligner(emission[0],tokenizer(tokens))
    scores=[sum(float(s.score)*(s.end-s.start) for s in ss)/sum(s.end-s.start for s in ss) for ss in spans]
    # Prefer fewer weak words, then overall log confidence. Never change gates.
    objective=(-sum(s<0.025 for s in scores),sum(math.log(max(s,1e-8)) for s in scores)/len(scores))
    return objective,spans,scores
diagnostics=[]
failed=[]
hindi=None
used_native=False
max_step=0

out=[]; captions=[]
for i,(part,(a,b)) in enumerate(zip(parts,bounds)):
    clip=waveform[:,round(a*sr):round(b*sr)]
    clip=torchaudio.functional.resample(clip,sr,MMS_FA.sample_rate)
    spoken=part["spoken"].split()
    tokens=[re.sub("[^a-z']","",roman.romanize_string(s).lower()) for s in spoken]
    if any(not t for t in tokens): raise ValueError(f"Unsupported word in segment {i}")
    with torch.inference_mode(): emission,_=model(clip)
    objective,spans,scores=evaluate(emission,tokens)
    baseline=scores[:]
    # Try independent lexical spelling variants, but keep acoustic evidence as
    # the selection criterion. All candidates preserve the spoken words.
    for sweep in range(2):
        if min(scores)>=0.025 and sum(scores)/len(scores)>=0.20: break
        changed=False
        for j in sorted(range(len(tokens)),key=lambda k:scores[k]):
            if scores[j]>=0.20: continue
            best=(objective,spans,scores,tokens)
            for v in variants(spoken[j],tokens[j]):
                if v==tokens[j]: continue
                trial=tokens[:]; trial[j]=v
                try: obj,sp,sc=evaluate(emission,trial)
                except (ValueError,RuntimeError): continue
                if obj>best[0]: best=(obj,sp,sc,trial)
            if best[0]>objective:
                objective,spans,scores,tokens=best
                changed=True
        if not changed: break
    ratio=clip.shape[-1]/MMS_FA.sample_rate/emission.shape[1]
    voice=[]
    for word,ss,score in zip(spoken,spans,scores):
        voice.append({"word":word,"start":round(a+ss[0].start*ratio,4),"end":round(min(b,a+ss[-1].end*ratio),4),"confidence":round(score,4)})
    ok=min(scores)>=0.025 and sum(scores)/len(scores)>=0.20
    max_step=max(max_step,ratio)
    # Fail closed: native Hindi model must clear the SAME per-word and mean gates.
    if not ok:
        print(f"Segment {i}: trying native Hindi CTC on CPU",flush=True)
        if hindi is None:hindi=HindiAligner()
        candidate,native_step=hindi.recover(clip,part,a,b,voice)
        if candidate:
            voice=candidate
            scores=[w["confidence"] for w in voice]
            ok=min(scores)>=.025 and sum(scores)/len(scores)>=.20
            used_native=used_native or ok
            max_step=max(max_step,native_step)
    diag={"segment":i,"passed":ok,"min_confidence":min(scores),"mean_confidence":sum(scores)/len(scores),"baseline_min":min(baseline),"words":[dict(w,roman=t) for w,t in zip(voice,tokens)]}
    diagnostics.append(diag)
    print(json.dumps({"segment":i,"passed":ok,"min":min(scores),"mean":sum(scores)/len(scores),"weak":[w for w in diag["words"] if w["confidence"]<0.025]},ensure_ascii=False),flush=True)
    if not ok: failed.append(i)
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
(p/"alignment-diagnostics.json").write_text(json.dumps({"segments":diagnostics,"failed_segments":failed,"alignment_version":ALIGNMENT_VERSION},ensure_ascii=False,indent=2),encoding="utf-8")
if failed:
    # Save diagnostic candidates, never pass them off as approved timings.
    (p/"alignment-candidate.json").write_text(json.dumps({"segments":out},ensure_ascii=False,indent=2),encoding="utf-8")
    raise RuntimeError(f"Low-confidence alignment in segments {failed}; inspect diagnostics or independent ASR")
(p/"timings.json").write_text(json.dumps({"method":"MMS_FA_CTC+HINDI_CTC" if used_native else "MMS_FA_CTC","alignment_version":ALIGNMENT_VERSION,"segments":out,"sample_rate":sr,"frame_step_seconds":max_step,"accuracy_note":"acoustic estimates, not independently verified +/-50 ms"},ensure_ascii=False,indent=2))
(p/"captions.srt").write_text("\n".join(captions),encoding="utf-8")
