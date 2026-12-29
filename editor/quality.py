"""Fail-closed automated technical QA. Not a claim of human visual review."""
import hashlib, json, math, re, subprocess, unicodedata, wave
from pathlib import Path
import numpy as np
from scipy.signal import correlate
from fontTools.ttLib import TTFont
import uharfbuzz as hb
from voice_engine.presenter_profile import loudness_ok

def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def load(p):
    return json.loads(Path(p).read_text(encoding="utf-8"))

def require(ok, message):
    if not ok:
        raise ValueError(message)

def command(*args):
    return subprocess.check_output(list(map(str,args)))

def probe(p):
    return json.loads(command("ffprobe","-v","error","-show_streams","-show_format","-of","json",p))

def installed_font(family):
    # Resolve actual installed bold face through fontconfig, never fetch
    # binaries from the repository or silently accept a different family.
    info=command("fc-match","-f","%{family}\t%{style}\t%{file}\n",family+":style=Bold").decode().strip().split("\t")
    require(len(info)==3 and family in info[0].split(",") and "Bold" in info[1],f"Required bold font not installed: {family}")
    path=Path(info[2])
    require(path.is_file(),f"Installed font file missing: {family}")
    return path

def verify_fonts(data, media):
    files=[installed_font("Noto Sans"),installed_font("Noto Sans Devanagari")]
    fonts=[]
    for path in files:
        with TTFont(path) as tt:
            cmap=tt.getBestCmap()
        font=hb.Font(hb.Face(path.read_bytes()))
        hb.ot_font_set_funcs(font)
        fonts.append((cmap,font))
    texts=["India के 5G Startups में $2B Investment","TECHWESTNEWS","DAILY TECH BRIEF","STORY 01 / 05","THE DAILY UPDATE","STAY CURIOUS","TECH","5G","Jio","Vi","Airtel","Illustrative device schematic","0123456789-"]
    for s in data["segments"]:
        texts.extend([s["title"],s["text"],s.get("stat","")])
        texts.extend(m[0] for m in s["mapping"])
    for m in media:
        texts.extend([m.get("label",""),m.get("credit","")])
    count=0
    for text in texts:
        runs=[]
        for ch in text:
            if ch in "\r\n\t":
                ch=" "
            require(ch not in "\ufffd\u25a0\u25a1","Replacement/missing glyph in display text")
            cp=ord(ch)
            if unicodedata.category(ch)=="Cf":
                require(bool(runs),"Orphan formatting character")
                runs[-1][1].append(ch);continue
            preferred=1 if 0x0900<=cp<=0x097f else 0
            choice=next((i for i in [preferred,1-preferred] if cp in fonts[i][0]),None)
            require(choice is not None,f"Runner-installed fonts lack U+{cp:04X}")
            if not runs or runs[-1][0]!=choice:
                runs.append((choice,[]))
            runs[-1][1].append(ch)
        for i,chars in runs:
            buf=hb.Buffer()
            buf.add_str("".join(chars));buf.guess_segment_properties()
            hb.shape(fonts[i][1],buf)
            require(all(x.codepoint!=0 for x in buf.glyph_infos),"HarfBuzz emitted .notdef")
            count+=len(buf.glyph_infos)
    return {"passed":True,"method":"font cmap plus HarfBuzz shaping","glyphs":count,"fonts":{p.name:sha(p) for p in files}}

def normal(s):
    return re.sub(r"[\W_]+","",unicodedata.normalize("NFKC",s).casefold(),flags=re.UNICODE)

def numbers(s):
    # Normalize comma-separated Arabic/Devanagari digit groups, without
    # concatenating unrelated values or accepting a partial number match.
    s=unicodedata.normalize("NFKC",s)
    return {str(int(x.replace(",",""))) for x in re.findall(r"\d+(?:,\d+)*",s)}

def speech_issues(parts,report):
    recognized=report.get("segments",[])
    require(len(recognized)==len(parts)==7,"Independent ASR does not cover seven segments")
    issues={}
    for i,(part,r) in enumerate(zip(parts,recognized)):
        require(r.get("segment")==i and r.get("expected")==part["spoken"],"ASR transcript does not match source script")
        heard=r.get("recognized","")
        scores=r.get("mean_logprob",[])
        if not heard.strip() or not scores or not all(math.isfinite(float(s)) for s in scores) or min(scores)<-1.0:
            issues.setdefault(i,[]).append("Independent speech recognition confidence insufficient")
        heard_numbers=numbers(heard)
        for display,spoken in part["mapping"]:
            # Numeric amounts and hardware specs are editorially sensitive.
            if not re.search(r"₹\s*\d|\d[\d,]*(?:MP|mAh|GB|TB|GHz|Hz|W)\b",display,re.I):
                continue
            if not numbers(display).issubset(heard_numbers) and normal(spoken) not in normal(heard):
                issues.setdefault(i,[]).append("Unconfirmed spoken numeric claim: "+display)
    return issues

def timing_check(p):
    p=Path(p)
    data=load(p/"narration.json")["segments"]
    t=load(p/"timings.json")
    bounds=load(p/"segments.json")
    diag=load(p/"alignment-diagnostics.json")
    require(t["method"] in ("MMS_FA_CTC","MMS_FA_CTC+HINDI_CTC") and len(t["segments"])==len(bounds)==len(data)==7,"Invalid timing schema")
    require(not diag["failed_segments"] and len(diag["segments"])==7 and all(x["passed"] for x in diag["segments"]),"Alignment gate failed")
    with wave.open(str(p/"audio.wav"),"rb") as f:
        require(f.getparams()[:3]==(1,2,24000),"Expected mono PCM16 24 kHz")
        sr=f.getframerate();duration=f.getnframes()/sr
    eps=1/sr+1e-7
    prev=0
    count=0
    for i,(s,(a,b),part) in enumerate(zip(t["segments"],bounds,data)):
        require(abs(a-prev)<=eps and abs(s["start"]-a)<=eps and abs(s["end"]-b)<=eps and b>a,f"Segment {i} boundaries inconsistent")
        prev=b
        voice=s["voice_words"]
        require([w["word"] for w in voice]==part["spoken"].split(),f"Segment {i} spoken sequence mismatch")
        scores=[float(w["confidence"]) for w in voice]
        require(bool(scores) and all(math.isfinite(c) and c>=.025 for c in scores) and sum(scores)/len(scores)>=.20,f"Segment {i} confidence below original thresholds")
        cursor=a
        for w in voice:
            require(cursor-.00011<=w["start"]<w["end"]<=b+.00011,f"Segment {i} word timestamps invalid")
            cursor=w["end"]
        groups=s["words"];mapping=part["mapping"]
        require(len(groups)==len(mapping) and " ".join(x["text"] for x in groups)==part["text"],f"Segment {i} display mismatch")
        k=0
        for group,(display,spoken) in zip(groups,mapping):
            n=len(spoken.split());v=voice[k:k+n];k+=n
            require(bool(v) and group["text"]==display and abs(group["start"]-v[0]["start"])<.0002 and abs(group["end"]-v[-1]["end"])<.0002,"Caption does not follow aligned word span")
        require(k==len(voice) and [w for c in s["captions"] for w in c]==groups,"Caption coverage mismatch")
        count+=len(groups)
    require(abs(prev-duration)<=eps,"Final PCM duration disagrees with segments")
    require(0<float(t["frame_step_seconds"])<=.05,"Acoustic frame resolution exceeds 50 ms")
    require((p/"captions.srt").stat().st_size>0,"Missing captions")
    q=load(p/"audio-qc.json")
    require(abs(q["duration"]-duration)<=eps and loudness_ok(q["integrated_lufs"], q["true_peak_db"], q.get("target_lufs",-14.0)),"Audio mastering check failed")
    require(not speech_issues(data,load(p/"independent-asr.json")),"Independent ASR flags speech claims")
    return {"passed":True,"duration":duration,"caption_groups":count,"max_segment_boundary_error_seconds":eps,"acoustic_frame_step_seconds":t["frame_step_seconds"],"accuracy_note":"Boundary consistency and CTC confidence verified; word-level absolute +/-50 ms accuracy is not independently proven."}

def preview_check(p):
    p=Path(p)
    report=load(p/"preview"/"glyph-qc.json")
    require(report.get("passed") is True and report.get("browser_fonts_verified") is True,"Browser glyph preflight missing or failed")
    require(report.get("audio_sha256")==sha(p/"audio.wav") and report.get("timings_sha256")==sha(p/"timings.json") and report.get("script_sha256")==sha(p/"narration.json"),"Stale preview input hashes")
    layout_path=p/"preview"/"layout-qc.json"
    layout=load(layout_path)
    timing=load(p/"timings.json")
    count=math.ceil(timing["segments"][-1]["end"]*30)
    require(report.get("layout_sha256")==sha(layout_path) and layout.get("html_sha256")==sha("editor/broadcast.html") and layout.get("timings_sha256")==sha(p/"timings.json") and layout.get("script_sha256")==sha(p/"narration.json"),"Stale full timeline layout report")
    require(layout.get("passed") is True and layout.get("fps")==30 and layout.get("expected_frames")==layout.get("checked_frames")==count and len(layout.get("scene_frames",[]))==7 and all(n>0 for n in layout["scene_frames"]) and sum(layout["scene_frames"])==count and not layout.get("failures"),"Full timeline layout validation incomplete")
    paths=[p/"preview"/"glyph.png"]+[p/"preview"/f"keyframe-{i}.png" for i in range(7)]
    for i,path in enumerate(paths):
        s=probe(path)["streams"][0]
        require(s["codec_name"]=="png" and s["width"]>0 and s["height"]>0,"Invalid preview PNG")
        if i:
            require((s["width"],s["height"])==(1080,1920),"Wrong keyframe dimensions")
        subprocess.run(["ffmpeg","-v","error","-xerror","-i",str(path),"-f","null","-"],check=True)
    require(len({sha(x) for x in paths[1:]})==7,"Duplicate keyframes")
    return {"passed":True,"preview_files":{x.name:sha(x) for x in paths},"glyph":report,"layout":layout,"sync":timing_check(p)}

def final_check(folder, production):
    folder=Path(folder);production=Path(production)
    video=folder/"reel.mp4"; sync=timing_check(production);duration=sync["duration"]
    manifest=load(folder/"verification.json")
    require(0<video.stat().st_size<45_000_000 and manifest["sha256"]==sha(video),"Video size or SHA check failed")
    info=probe(video)
    v=[s for s in info["streams"] if s["codec_type"]=="video"]
    a=[s for s in info["streams"] if s["codec_type"]=="audio"]
    require(len(v)==len(a)==1 and len(info["streams"])==2,"Expected one video and one audio stream")
    v,a=v[0],a[0]
    require((v["width"],v["height"],v["r_frame_rate"],v["codec_name"],v["pix_fmt"])==(1080,1920,"30/1","h264","yuv420p"),"Video stream format invalid")
    require(a["codec_name"]=="aac" and a["sample_rate"]=="48000","Audio stream format invalid")
    require(v["avg_frame_rate"]=="30/1","Video average frame rate invalid")
    require(abs(int(v["nb_frames"])-math.ceil(duration*30))<=1,"Frame count disagrees with narration")
    require(all(abs(float(s.get("start_time",0)))<=.05 and abs(float(s["duration"])-duration)<=.05 for s in (v,a)),"Muxed audio/video duration or start offset exceeds 50 ms")
    subprocess.run(["ffmpeg","-v","error","-xerror","-i",str(video),"-f","null","-"],check=True)
    # Correlate decoded AAC audio with the exact original PCM at three
    # points to catch drift, wrong audio, or offset, not merely container duration.
    def pcm(path):
        return np.frombuffer(command("ffmpeg","-v","error","-i",path,"-vn","-ac","1","-ar","24000","-f","f32le","-"),dtype="<f4")
    x=pcm(production/"audio.wav");y=pcm(video);sr=24000
    require(abs(len(x)-len(y))/sr<=.05,"Decoded audio duration mismatch")
    measurements=[]
    for frac in (.12,.50,.85):
        start=int((len(x)-sr)*frac); end=start+sr
        target=x[start:end].astype(np.float64)
        lo=max(0,start-int(.1*sr));hi=min(len(y),end+int(.1*sr))
        window=y[lo:hi].astype(np.float64)
        require(len(window)>=len(target) and np.linalg.norm(target)>1e-4,"Audio correlation window invalid")
        corr=correlate(window,target,mode="valid",method="fft")
        k=int(np.argmax(corr)); candidate=window[k:k+len(target)]
        score=float(corr[k]/(np.linalg.norm(target)*max(np.linalg.norm(candidate),1e-12)))
        offset=(lo+k-start)/sr
        require(score>=.75 and abs(offset)<=.05,"Encoded audio content/sync mismatch")
        measurements.append({"position_seconds":start/sr,"offset_seconds":offset,"correlation":score})
    return {"passed":True,"sha256":sha(video),"bytes":video.stat().st_size,"probe":info,"audio_sync":measurements,"review_type":"automated technical QA; not human visual review"}
