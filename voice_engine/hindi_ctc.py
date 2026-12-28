"""CPU-only native Hindi CTC fallback; never invent word timestamps."""
from dataclasses import dataclass
import re
import unicodedata

MODEL="theainerd/Wav2Vec2-large-xlsr-hindi"
REVISION="3020b7d543a987afd986f1a5a241d47c588fe865"
ALIGNMENT_VERSION="hindi-ctc-v1"

def variants(word):
    # Preserve lexical meaning; alternatives differ only in standard Hindi
    # spelling/loanword orthography. No dropped numbers or substituted facts.
    word=re.sub(r"[।॥,.?!]+$","",unicodedata.normalize("NFC",word))
    candidates=[word]
    candidates.append(word.replace("़",""))
    candidates.append(word.replace("ँ","ं"))
    candidates.append(word.replace("ं","ँ"))
    candidates.append(word.replace("हज़ार","हजार"))
    return list(dict.fromkeys(x for x in candidates if x))

def word_groups(part):
    k=0
    for display,spoken in part["mapping"]:
        n=len(spoken.split())
        yield display,k,k+n
        k+=n

def acceptable(words):
    if not words:return False
    scores=[w["confidence"] for w in words]
    return min(scores)>=.025 and sum(scores)/len(scores)>=.20 and all(w["start"]<w["end"] for w in words) and all(a["end"]<=b["start"]+.00011 for a,b in zip(words,words[1:]))

class HindiAligner:
    def __init__(self):
        import torch
        from transformers import AutoModelForCTC, AutoProcessor
        self.torch=torch
        self.processor=AutoProcessor.from_pretrained(MODEL,revision=REVISION,trust_remote_code=False)
        self.model=AutoModelForCTC.from_pretrained(MODEL,revision=REVISION,use_safetensors=True,trust_remote_code=False).eval().to("cpu")
        self.vocab=self.processor.tokenizer.get_vocab()
        self.blank=self.model.config.pad_token_id
        assert self.blank==self.processor.tokenizer.pad_token_id
        assert "|" in self.vocab
    def emission(self,clip):
        # Input clip is already mono 16 kHz.
        inputs=self.processor(clip.squeeze(0).numpy(),sampling_rate=16000,return_tensors="pt")
        with self.torch.inference_mode():
            e=self.model(input_values=inputs.input_values).logits.log_softmax(-1)
        return e,clip.shape[-1]/16000/e.shape[1]
    def encode(self,word):
        out=[]
        for s in variants(word):
            for spelling in (unicodedata.normalize("NFD",s),s):
                if all(c in self.vocab and self.vocab[c]!=self.blank for c in spelling):
                    ids=[self.vocab[c] for c in spelling]
                    if ids and ids not in out:out.append(ids)
        return out
    def align(self,emission,ratio,spoken,a,lo=0,hi=None):
        import torchaudio
        hi=emission.shape[1] if hi is None else hi
        if hi<=lo:return None
        options=[self.encode(w) for w in spoken]
        if any(not x for x in options):return None
        def evaluate(ids):
            # Delimiters constrain whole-word paths; only lexical character
            # emissions contribute to word confidence.
            target=[];ranges=[]
            for j,w in enumerate(ids):
                if j:target.append(self.vocab["|"])
                start=len(target);target.extend(w);ranges.append((start,len(target)))
            t=self.torch.tensor([target],dtype=self.torch.int32)
            try:
                path,log=torchaudio.functional.forced_align(emission[:,lo:hi,:].contiguous(),t,blank=self.blank)
                spans=torchaudio.functional.merge_tokens(path[0],log[0].exp(),blank=self.blank)
            except (RuntimeError,ValueError):return None
            if [s.token for s in spans]!=target:return None
            words=[]
            for word,(j,k) in zip(spoken,ranges):
                group=spans[j:k]
                weight=sum(s.end-s.start for s in group)
                if not weight:return None
                score=sum(float(s.score)*(s.end-s.start) for s in group)/weight
                words.append({"word":word,"start":round(a+(lo+group[0].start)*ratio,4),"end":round(a+(lo+group[-1].end)*ratio,4),"confidence":score,"aligner":"native_hindi_ctc"})
            return words
        def objective(words):
            import math
            if not words:return (-999,-999)
            scores=[w["confidence"] for w in words]
            return (-sum(s<.025 for s in scores),sum(math.log(max(s,1e-8)) for s in scores)/len(scores))
        ids=[x[0] for x in options]
        best=evaluate(ids)
        for _ in range(2):
            if acceptable(best):break
            changed=False
            for j,choices in enumerate(options):
                if best and best[j]["confidence"]>=.20:continue
                for alt in choices:
                    if alt==ids[j]:continue
                    trial=ids[:];trial[j]=alt;candidate=evaluate(trial)
                    if objective(candidate)>objective(best):
                        best=candidate;ids=trial;changed=True
            if not changed:break
        return best
    def recover(self,clip,part,a,b,baseline):
        import math
        e,ratio=self.emission(clip)
        spoken=part["spoken"].split()
        # First, use the language-specific model on the whole segment.
        whole=self.align(e,ratio,spoken,a)
        if acceptable(whole) and whole[0]["start"]>=a and whole[-1]["end"]<=b+.00011:
            return whole,ratio
        # If the native model struggles with English loanwords, retain strong
        # MMS anchors and re-align only failed display groups in native Hindi.
        words=[dict(w) for w in baseline]
        for _,j,k in word_groups(part):
            if min(w["confidence"] for w in words[j:k])>=.025:continue
            left=words[j-1]["end"] if j else a
            right=words[k]["start"] if k<len(words) else b
            lo=max(0,math.ceil((left-a)/ratio-1e-6))
            hi=min(e.shape[1],math.floor((right-a)/ratio+1e-6))
            candidate=self.align(e,ratio,spoken[j:k],a,lo,hi)
            if candidate and min(w["confidence"] for w in candidate)>=.025 and candidate[0]["start"]>=left-.00011 and candidate[-1]["end"]<=right+.00011:
                words[j:k]=candidate
        return (words,ratio) if acceptable(words) else (None,ratio)
