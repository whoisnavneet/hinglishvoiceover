"""Hash-bound editorial plan; timestamps and values always come from the approved script."""
import hashlib, json, math, re, wave
from pathlib import Path
from urllib.parse import urlparse

FPS=30
VERSION='broadcast-v3.0'
CATEGORIES={'phone','space','security','ai_security','telecom','ai','chip','cloud','data','studio'}
MEDIA_TYPES={'photo','screenshot','brand','footage','motion'}
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p): return json.loads(Path(p).read_text(encoding='utf-8'))
def write(p,obj):
    p=Path(p); p.parent.mkdir(parents=True,exist_ok=True)
    tmp=p.with_suffix(p.suffix+'.tmp'); tmp.write_text(json.dumps(obj,ensure_ascii=False,indent=2)+'\n',encoding='utf-8'); tmp.replace(p)
def require(ok,msg):
    if not ok: raise ValueError(msg)
def category(part):
    directive=part.get('visual_plan',{})
    if directive.get('category'):
        require(directive['category'] in CATEGORIES,'Unsupported editorial category');return directive['category']
    s=(part['title']+' '+part['text']).casefold()
    if 'encryption' in s and ('gemini' in s or re.search(r'\bai\b',s)):return 'ai_security'
    for pattern,key in [(r'phone|smartphone|स्मार्टफोन|फोन|handset','phone'),(r'satellite|orbit|spacecraft|चंद्र|उपग्रह','space'),(r'cyber|encryption|security|ransomware|सुरक्षा','security'),(r'5g|telecom|mobile network','telecom'),(r'gpu|parameter|\bai\b|neural|machine learning','ai'),(r'chip|semiconductor|processor','chip'),(r'cloud|data cent[er]+|server','cloud'),(r'market|revenue|profit|stock|finance','data')]:
        if re.search(pattern,s):return key
    return {'gpu_cluster':'ai','chip_architecture':'chip','cyber_shield':'security','biometric_scan':'security','satellite_orbit':'space','market_chart':'data'}.get(part.get('scene'),'studio')
def caption_groups(words):
    out=[]; group=[]
    for w in words:
        group.append(w)
        if len(group)>=5 or (len(group)>=3 and re.search(r'[।!?]$',w['text'])):
            out.append(group); group=[]
    if group:
        if len(group)<3 and out and len(out[-1])+len(group)<=5:out[-1]+=group
        else:out.append(group)
    return out

def build(edition,production,media):
    p,m=Path(production),Path(media); h=read(p/'render-handoff.json'); d=read(p/'narration.json'); t=read(p/'timings.json'); v=read(m/'verified.json'); diag=read(p/'alignment-diagnostics.json')
    require(h['edition']==edition==v['edition'] and h['status']=='ready','Wrong edition or unverified handoff')
    for name,key in [('audio.wav','audio_sha256'),('narration.json','script_sha256'),('timings.json','timings_sha256')]:require(sha(p/name)==h[key],f'Input hash mismatch: {name}')
    require(t['method'] in ('MMS_FA_CTC','MMS_FA_CTC+HINDI_CTC') and not diag['failed_segments'],'Alignment not approved')
    with wave.open(str(p/'audio.wav'),'rb') as f:
        require(f.getparams()[:3]==(1,2,24000),'Expected original PCM16 mono 24 kHz'); duration=f.getnframes()/f.getframerate()
    parts,segments=d['segments'],t['segments']; require(len(parts)==len(segments)==len(diag['segments']) and all(x['passed'] for x in diag['segments']),'Incomplete segmentation')
    assets={a['story']:a for a in v['assets']}; require(len(assets)==len(v['assets']),'Duplicate asset identifiers')
    manifest=read(m/'manifest.json');require(manifest['edition']==edition and len(manifest['assets'])==len(assets),'Asset manifest edition/count mismatch')
    for approved in manifest['assets']:
        actual=assets.get(approved['story'],{});require(all(actual.get(k)==value for k,value in approved.items()),'Verified asset metadata differs from approved manifest')
        require(approved['type'] in MEDIA_TYPES,'Unsupported asset type')
        if approved['type']=='motion':require(bool(approved.get('reason')),'Concept requires explicit editorial reason')
    asr=read(p/'independent-asr.json');require(len(asr['segments'])==len(parts),'Independent ASR coverage missing')
    review_required=[]
    source_text=(p/'sources.txt').read_text(encoding='utf-8'); scenes=[]; cursor=0; frame=0
    for i,(part,s) in enumerate(zip(parts,segments)):
        require(abs(s['start']-cursor)<1/24000+1e-6 and s['end']>s['start'],'Non-contiguous narration');cursor=s['end']
        recognized=asr['segments'][i];require(recognized['segment']==i and recognized['expected']==part['spoken'] and recognized.get('recognized','').strip() and recognized.get('mean_logprob') and all(math.isfinite(float(v)) and float(v)>=-1. for v in recognized['mean_logprob']),'Independent ASR failed or does not match script')
        voice=s['voice_words']; require([w['word'] for w in voice]==part['spoken'].split(),'Spoken words changed')
        require(all(math.isfinite(w['confidence']) and w['confidence']>=.025 for w in voice) and sum(w['confidence'] for w in voice)/len(voice)>=.20,'Low-confidence word timing')
        words=s['words']; require(' '.join(w['text'] for w in words)==part['text'],'Display caption mismatch')
        require([w['text'] for w in words]==[x[0] for x in part['mapping']],'Mapping mismatch')
        k=0
        for w,(_,spoken) in zip(words,part['mapping']):
            n=len(spoken.split());g=voice[k:k+n];k+=n
            require(g and abs(g[0]['start']-w['start'])<.0002 and abs(g[-1]['end']-w['end'])<.0002,'Display interval differs from spoken mapping')
        require(k==len(voice) and all(s['start']-.0002<=w['start']<w['end']<=s['end']+.0002 for w in words) and all(a['end']<=b['start']+.0002 for a,b in zip(words,words[1:])),'Invalid caption timing')
        if 0<i<len(parts)-1:
            url=part.get('url',''); require(urlparse(url).scheme=='https' and url in source_text,f'Missing verified story URL: {i}')
            require(i in assets,f'Missing editorial asset decision: {i}')
        else:url=part.get('url','')
        a=assets.get(i,{'type':'motion','reason':'Branded intro/outro'})
        if a['type']!='motion':
            file=m/a['file'];require(file.resolve().is_relative_to(m.resolve()) and file.is_file() and sha(file)==a['sha256'],'Asset hash mismatch')
            require(all(a.get(x) for x in ('source','license','label','credit')),'Missing licensing/attribution')
        end_frame=round(s['end']*FPS); require(end_frame>frame,'Empty scene')
        # Prefer actual word boundaries nearest three seconds, keeping 2-4 second beats where possible.
        starts=[s['start']]; end=s['end']
        while end-starts[-1]>4.0:
            candidates=[w['start'] for w in words if 2<=w['start']-starts[-1]<=4 and end-w['start']>=1.5]
            nxt=min(candidates,key=lambda x:abs(x-starts[-1]-3)) if candidates else min(starts[-1]+3,end)
            starts.append(nxt)
        beats=[]
        directives=part.get('visual_plan',{}).get('beats',[])
        # The editorial planner may supply scene-specific intent keyed to display
        # word indices; time is derived exclusively from approved acoustic spans.
        if directives:
            idx=[x['word_index'] for x in directives];require(idx[0]==0 and idx==sorted(set(idx)) and all(type(x) is int and 0<=x<len(words) for x in idx),'Invalid editorial beat indices')
            starts=[s['start']]+[words[k]['start'] for k in idx[1:]]
            require(all(0<b-a<=4.5 for a,b in zip(starts,starts[1:]+[end])),'Editorial beat duration exceeds 4.5 seconds')
        for j,(b,e) in enumerate(zip(starts,starts[1:]+[end])):
            spoken=[w['text'] for w in words if b<=w['start']<e]; phrase=' '.join(spoken)
            values=re.findall(r'₹\s*\d[\d,]*|\b\d[\d,]*(?:\.\d+)?\s?(?:mAh|MP|GB|TB|GHz|Hz|Trillion|Billion|%)\b',phrase,re.I)
            instruction=directives[j] if directives else {};composition=instruction.get('composition',j%3);transition=instruction.get('transition',['match','drift','light'][j%3]);require(composition in (0,1,2) and transition in ('match','drift','light','focus','slide'),'Unknown shot direction')
            beats.append({'start':b,'end':e,'phrase':phrase,'value':values[0] if values else '', 'composition':composition,'transition':transition,'intent':instruction.get('intent','Editorial focus on this spoken phrase')})
        kind=category(part)
        if 0<i<len(parts)-1 and kind=='studio' and a['type']=='motion':review_required.append({'scene':i,'reason':'No supported contextual visualization or approved real asset'})
        scenes.append({'index':i,'title':part['title'],'text':part['text'],'stat':part.get('stat',''),'source':url,'category':kind,'asset':a,'start':s['start'],'end':s['end'],'first_frame':frame,'last_frame':end_frame,'beats':beats,'captions':caption_groups(words),'words':words,'transition':['match','slide','light','focus'][i%4]});frame=end_frame
    require(abs(cursor-duration)<1/24000+1e-6 and frame==round(duration*FPS),'Narration duration mismatch')
    # Hook borrows the highest-overlap verified story subject, not an invented fact.
    hook=set(re.findall(r'[a-z0-9]+',parts[0]['text'].casefold())); candidates=scenes[1:-1]
    if candidates:
        def score(s):return len(hook&set(re.findall(r'[a-z0-9]+',s['text'].casefold())))+3*int(s['category']=='phone' and ('smartphone' in hook or 'phone' in hook))+int(s['asset']['type']=='photo')
        scenes[0]['hook_story']=max(candidates,key=score)['index']
    return {'version':VERSION,'edition':edition,'fps':FPS,'duration':duration,'frames':frame,'inputs':h,'scenes':scenes,'review_required':review_required}
