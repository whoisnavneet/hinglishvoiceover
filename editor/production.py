"""One resumable TechWestNews production controller. No secrets in checkpoints."""
import datetime as dt, hashlib, json, os, re, shutil, subprocess, sys, tempfile, time, wave, zipfile
from pathlib import Path
from zoneinfo import ZoneInfo
import requests
from voice_engine.morning_audio import read
from voice_engine.reel import generate, merge
from editor.quality import speech_issues, preview_check, final_check
from editor.gpu_retry_policy import GpuPolicy
from voice_engine.audio_recovery import pcm_fingerprint,new_seed,changed_segments
from voice_engine.hindi_ctc import ALIGNMENT_VERSION

DAY=os.environ["EDITION"]
assert dt.date.fromisoformat(DAY).isoformat()==DAY
D=Path("news")/DAY
P=D/"production"
S=P/"state.json"
P.mkdir(parents=True,exist_ok=True)
state=json.loads(S.read_text()) if S.exists() else {"edition":DAY,"stage":"research","repairs":{},"initial_attempts":0}
assert state["edition"]==DAY
GPU_POLICY=GpuPolicy(os.environ.get("GITHUB_EVENT_NAME",""),os.environ.get("DECISION",""),os.environ.get("GITHUB_RUN_ID",""),os.environ.get("GITHUB_RUN_ATTEMPT","1"))
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save_json(p,v):
    p=Path(p); tmp=p.with_suffix(p.suffix+".tmp"); tmp.write_text(json.dumps(v,ensure_ascii=False,indent=2)+"\n",encoding="utf-8"); tmp.replace(p)
def run(*args,**kwargs):
    return subprocess.run(list(map(str,args)),check=True,**kwargs)
def checkpoint(stage=None,**extra):
    if stage: state["stage"]=stage
    state.update(extra); state["updated_at"]=dt.datetime.now(dt.timezone.utc).isoformat()
    save_json(S,state)
    run("git","add","--",D)
    if subprocess.run(["git","diff","--cached","--quiet"]).returncode:
        run("git","commit","-m",f"TechWestNews {DAY}: {state['stage']}")
        run("git","pull","--rebase","origin","main")
        run("git","push","origin","HEAD:main")
def alert(kind,message):
    # A Telegram text alert is allowed for a blocker, never supporting files.
    key=hashlib.sha256((kind+message).encode()).hexdigest()
    if state.get("last_alert")==key: return
    token=os.environ.get("TELEGRAM_BOT_TOKEN","").strip()
    chat=os.environ.get("TELEGRAM_CHAT_ID","").strip()
    if not token or not chat: print("Telegram alert credentials missing"); return
    try:
        resp=requests.post("https://api.telegram.org/bot"+token+"/sendMessage",data={"chat_id":chat,"text":f"TechWestNews {DAY}\n{message}\nhttps://github.com/{os.environ['GITHUB_REPOSITORY']}/actions/runs/{os.environ['GITHUB_RUN_ID']}"},timeout=30)
        if resp.ok and resp.json().get("ok"):
            checkpoint(last_alert=key)
        else: print("Telegram alert failed HTTP",resp.status_code)
    except requests.RequestException:
        print("Telegram alert transport failed")
def wait(stage,message):
    checkpoint(stage,detail=message)
    alert(stage,message)
    return
def download(id,dest):
    assert isinstance(id,int) and id>0
    with tempfile.TemporaryDirectory() as t:
        f=Path(t)/"artifact.zip"
        with f.open("wb") as out: run("gh","api",f"repos/{os.environ['GITHUB_REPOSITORY']}/actions/artifacts/{id}/zip",stdout=out)
        with zipfile.ZipFile(f) as z:
            for n in z.namelist():
                target=(dest/n).resolve()
                assert target.is_relative_to(dest.resolve())
            z.extractall(dest)
def copy_inputs():
    for name in ["narration.json","voice_script.txt","sources.txt","caption.txt"]:
        shutil.copy2(D/name,P/name)
    (P/"script.txt").write_text("\n\n".join(p["text"] for p in parts),encoding="utf-8")
def extract_segments(src,bounds,dest):
    dest.mkdir(parents=True,exist_ok=True)
    with wave.open(str(src),"rb") as f:
        assert f.getparams()[:3]==(1,2,24000)
        for i,(a,b) in enumerate(bounds):
            f.setpos(round(a*24000)); data=f.readframes(round(b*24000)-round(a*24000))
            assert len(data)==2*(round(b*24000)-round(a*24000))
            with wave.open(str(dest/f"{i}-final.wav"),"wb") as out:
                out.setparams((1,2,24000,0,"NONE","not compressed"));out.writeframes(data)
def remaster():
    # Keep all unaffected segment files byte-for-byte. Global normalization, if
    # necessary, is a constant gain (no timing change).
    tmp=P/"merged.tmp.wav"
    times=merge(parts,P/"segments",tmp)
    def measure(path):
        v=run("ffmpeg","-hide_banner","-i",path,"-af","loudnorm=I=-14:TP=-1.5:LRA=7:print_format=json","-f","null","-",capture_output=True,text=True).stderr
        return json.loads(v[v.rfind("{"):v.rfind("}")+1])
    q=measure(tmp)
    if abs(float(q["input_i"])+14)>1:
        gain=min(-14-float(q["input_i"]),-1.5-float(q["input_tp"]))
        norm=P/"normalized.tmp.wav"
        run("ffmpeg","-v","error","-y","-i",tmp,"-af",f"volume={gain}dB","-c:a","pcm_s16le",norm)
        tmp.unlink();norm.replace(tmp);q=measure(tmp)
    assert abs(float(q["input_i"])+14)<=1 and float(q["input_tp"])<=-1.0, "Audio loudness or peak out of range"
    tmp.replace(P/"audio.wav")
    save_json(P/"segments.json",times)
    save_json(P/"audio-qc.json",{"duration":times[-1][1],"integrated_lufs":float(q["input_i"]),"true_peak_db":float(q["input_tp"])})
    for name in ["timings.json","captions.srt","alignment-diagnostics.json","alignment-candidate.json","independent-asr.json"]:
        (P/name).unlink(missing_ok=True)
    shutil.rmtree(P/"preview",ignore_errors=True)
    shutil.rmtree(P/"render",ignore_errors=True)
def make_initial():
    reason=GPU_POLICY.reserve(state,"initial")
    if reason:return wait("intervention",reason)
    seed=new_seed(state.get("gpu_seeds",[]));state.setdefault("gpu_seeds",[]).append(seed)
    checkpoint("initial_audio",gpu_mode="manual" if GPU_POLICY.manual else "automatic",gpu_seed=seed)
    with tempfile.TemporaryDirectory() as t:
        tmp=Path(t);generate(parts,tmp,seed=seed)
        (P/"segments").mkdir(exist_ok=True)
        for i in range(7): shutil.copy2(tmp/f"{i}-final.wav",P/"segments"/f"{i}-final.wav")
    remaster();checkpoint("audio_ready",audio_sha=sha(P/"audio.wav"))
def repair(indices):
    indices=sorted(set(indices))
    assert indices and all(type(i)==int and 0<=i<7 for i in indices)
    reason=GPU_POLICY.reserve(state,"repair",indices)
    if reason:
        wait("intervention",reason)
        return False
    seed=new_seed(state.get("gpu_seeds",[]));state.setdefault("gpu_seeds",[]).append(seed)
    before={i:pcm_fingerprint(P/"segments"/f"{i}-final.wav") for i in indices}
    # Reserve seed and retry before GPU; the model/reference cache stays intact.
    checkpoint("repair_audio",pending_repair=indices,gpu_mode="manual" if GPU_POLICY.manual else "automatic",gpu_seed=seed)
    with tempfile.TemporaryDirectory() as t:
        tmp=Path(t);generate([parts[i] for i in indices],tmp,seed=seed)
        after={i:pcm_fingerprint(tmp/f"{j}-final.wav") for j,i in enumerate(indices)}
        changed=changed_segments(before,after)
        duplicates=[i for i in indices if i not in changed]
        state.setdefault("gpu_results",[]).append({"seed":seed,"changed":changed,"identical":duplicates,"before":before,"after":after})
        if not changed:
            # No remaster, ASR or CTC rerun on byte-identical PCM.
            return wait("intervention",f"Fresh seed {seed} returned identical PCM for segments {duplicates}; no further automatic GPU retry.") or False
        for j,i in enumerate(indices):
            if i in changed:shutil.copy2(tmp/f"{j}-final.wav",P/"segments"/f"{i}-final.wav")
    remaster();checkpoint("audio_ready",audio_sha=sha(P/"audio.wav"),pending_repair=[])
    return True

def review(name,expected):
    f=D/name
    if not f.is_file():return None
    v=json.loads(f.read_text())
    if any(v.get(k)!=x for k,x in expected.items()):return None
    return v
def fingerprint_preview():
    return hashlib.sha256(("".join(sha(P/"preview"/n) for n in ["glyph.png"]+[f"keyframe-{i}.png" for i in range(7)]+["layout-qc.json"])).encode()).hexdigest()
def telegram_decision():
    decision=os.environ.get("DECISION","")
    if not decision:return False
    assert decision in ("APPROVED","REJECTED")
    assert (D/"telegram-receipt.json").is_file() and (D/"reel.mp4").is_file()
    receipt=json.loads((D/"telegram-receipt.json").read_text())
    assert str(receipt["message_id"])==os.environ["MESSAGE_ID"] and receipt["sha256"]==sha(D/"reel.mp4"), "Decision does not match delivered video"
    assert state.get("stage") in ("delivered","approved","rejected"), "Video not in approval stage"
    target=decision.lower()
    if state.get("stage")==target:return True
    assert state.get("stage")=="delivered", "Conflicting prior decision requires explicit intervention"
    save_json(D/"publication-handoff.json",{"edition":DAY,"decision":decision,"video_sha256":receipt["sha256"],"message_id":receipt["message_id"],"reel":str(D/"reel.mp4"),"caption":str(D/"caption.txt"),"publication":"pending authorized browser" if decision=="APPROVED" else "do not publish"})
    checkpoint(target,detail="Awaiting authorized Dot Browser" if decision=="APPROVED" else "Awaiting revision instructions")
    return True
def revision():
    f=D/"revision-input.json"
    if not f.exists() or state.get("revision_input_sha")==sha(f):return
    v=json.loads(f.read_text())
    assert state.get("stage")=="rejected" and (D/"reel.mp4").is_file()
    assert v["previous_sha256"]==sha(D/"reel.mp4") and v.get("reason"), "Revision must identify rejected video and feedback"
    assert v.get("keep_audio") is True, "Script/audio changes require a new verified editorial input"
    rev=state.get("revision",0)+1
    archive=D/"revisions"/f"v{rev}";archive.mkdir(parents=True,exist_ok=False)
    for name in ["reel.mp4","verification.json","thumbnail.png","telegram-receipt.json","publication-handoff.json","preview-review.json","final-review.json"]:
        if (D/name).is_file():shutil.move(D/name,archive/name)
    shutil.rmtree(P/"preview",ignore_errors=True);shutil.rmtree(P/"render",ignore_errors=True)
    checkpoint("revision",revision=rev,revision_input_sha=sha(f),delivery_started=False,last_alert=None)
def controller():
    global parts
    if telegram_decision():return
    revision()
    if not all((D/n).is_file() for n in ["narration.json","voice_script.txt","sources.txt","caption.txt","media/manifest.json"]):
        return wait("research_required","Today's verified news, dual-track scripts or media manifest are missing. Research handoff required.")
    parts=read(DAY)
    # Bind all checkpoints to scripts; a changed edition must be reviewed,
    # not silently combined with a previous recording.
    script_sha=sha(D/"narration.json")
    if state.get("script_sha",script_sha)!=script_sha:
        return wait("intervention","Script changed after production started; explicit revision required.")
    if state.get("stage") in ["delivered","approved","published","rejected"] and (D/"reel.mp4").exists():
        return print("Already delivered; no duplicate send.")
    if not (D/"media/verified.json").is_file():
        run(sys.executable,"editor/fetch_media.py",D/"media")
    verified=json.loads((D/"media/verified.json").read_text())
    assert verified["edition"]==DAY and len(verified["assets"])==5
    for x in verified["assets"]:
        if x["type"]!="motion":
            assert x["width"]>=720 and sha(D/"media"/x["file"])==x["sha256"]
    copy_inputs()
    checkpoint(script_sha=script_sha)
    if not (P/"audio.wav").exists():
        seed=D/"production-input.json"
        if seed.exists():
            v=json.loads(seed.read_text())
            with tempfile.TemporaryDirectory() as t:
                source=Path(t);download(v["raw_artifact_id"],source)
                assert sha(source/"narration.json")==script_sha
                shutil.copy2(source/"audio.wav",P/"original-audio.wav")
                shutil.copy2(source/"audio.wav",P/"audio.wav")
                shutil.copy2(source/"segments.json",P/"segments.json")
                shutil.copy2(source/"audio-qc.json",P/"audio-qc.json")
                extract_segments(P/"audio.wav",json.loads((P/"segments.json").read_text()),P/"segments")
            checkpoint("audio_ready",audio_sha=sha(P/"audio.wav"),pending_repair=v.get("repair_segments",[]))
        else: make_initial()
        if not (P/"audio.wav").exists():return
    # Revalidate existing audio when alignment code changes, before any GPU call.
    # This migrates an already exhausted edition without resetting its counters.
    if state.get("alignment_version")!=ALIGNMENT_VERSION:
        for n in ("timings.json","captions.srt","alignment-diagnostics.json","alignment-candidate.json"):
            (P/n).unlink(missing_ok=True)
        shutil.rmtree(P/"preview",ignore_errors=True)
        checkpoint("cpu_alignment_recovery",alignment_version=ALIGNMENT_VERSION,pending_repair=[])
    # A failed GPU attempt leaves pending_repair reserved and safely resumable.
    for cycle in range(4):
        pending=state.get("pending_repair",[])
        if pending and state.get("gpu_results") and not GPU_POLICY.manual:
            previous=state["gpu_results"][-1]
            if not previous["changed"] and set(pending).issubset(previous["identical"]):
                return wait("intervention","Identical PCM on previous fresh-seed repair; automatic GPU retry stopped. Manual run can try again.")
        if pending:
            if not repair(pending):return
        audio_sha=sha(P/"audio.wav")
        if state.get("audio_sha")!=audio_sha:raise RuntimeError("Audio checkpoint mismatch")
        if not (P/"independent-asr.json").exists():
            run(sys.executable,"-m","voice_engine.independent_asr",P,env=dict(os.environ,ASR_MODEL="large-v3"))
            checkpoint("speech_checked")
        issues=speech_issues(json.loads((P/"narration.json").read_text())["segments"],json.loads((P/"independent-asr.json").read_text()))
        if issues:
            save_json(P/"speech-issues.json",issues)
            checkpoint("pronunciation_retry",pending_repair=sorted(issues))
            continue
        (P/"speech-issues.json").unlink(missing_ok=True)
        if not (P/"timings.json").exists():
            (P/"alignment-diagnostics.json").unlink(missing_ok=True)
            rc=subprocess.run([sys.executable,"-m","voice_engine.align_words",str(P)]).returncode
            if rc:
                diag=P/"alignment-diagnostics.json"
                if not diag.exists():raise RuntimeError("Alignment execution failed before diagnostics")
                failed=json.loads(diag.read_text())["failed_segments"]
                if not failed:raise RuntimeError("Alignment execution failed without failed segments")
                checkpoint("alignment_retry",pending_repair=failed)
                continue
            checkpoint("aligned")
        # Editorial semantic review can request only specific segment retries.
        audio_review=review("audio-review.json",{"audio_sha256":audio_sha,"script_sha256":script_sha})
        if audio_review and audio_review.get("repair_segments"):
            checkpoint("pronunciation_retry",pending_repair=audio_review["repair_segments"])
            continue
        break
    else:
        return wait("intervention","Audio alignment/repair loop exhausted; review saved diagnostics.")
    if not (P/"timings.json").exists():return wait("intervention","Word alignment not verified.")
    if not (P/"preview"/"glyph-qc.json").exists() or not (P/"preview"/"layout-qc.json").exists():
        shutil.rmtree(P/"preview",ignore_errors=True)
        run(sys.executable,"editor/broadcast.py",DAY,P,P/"preview","--preview")
    preview_qa=preview_check(P)
    fp=fingerprint_preview()
    save_json(P/"preview-qa.json",preview_qa)
    save_json(D/"preview-review.json",{"audio_sha256":audio_sha,"script_sha256":script_sha,"timings_sha256":sha(P/"timings.json"),"preview_sha256":fp,"approved":True,"speech_verified":True,"review_type":"automated technical QA"})
    checkpoint("preview_passed",preview_sha256=fp,timings_sha256=sha(P/"timings.json"),detail="Automated glyph, preview and audio-sync checks passed")
    # Review is bound to the exact render inputs, not just a date.
    if not (D/"reel.mp4").exists():
        dest=P/"render";shutil.rmtree(dest,ignore_errors=True)
        run(sys.executable,"editor/broadcast.py",DAY,P,dest)
        assert sha(dest/"reel.mp4")==json.loads((dest/"verification.json").read_text())["sha256"]
        for n in ["reel.mp4","verification.json","thumbnail.png","audio.wav","timings.json","captions.srt","audio-qc.json"]:
            shutil.copy2(dest/n,D/n)
        checkpoint("rendered",video_sha256=sha(D/"reel.mp4"))
    video_sha=sha(D/"reel.mp4")
    final_qa=final_check(D,P)
    save_json(P/"final-qa.json",final_qa)
    save_json(D/"final-review.json",{"video_sha256":video_sha,"preview_sha256":fp,"approved":True,"review_type":"automated technical QA"})
    checkpoint("final_passed",video_sha256=video_sha,detail="Automated ffprobe, decode, size and audio-content sync checks passed")
    receipt=D/"telegram-receipt.json"
    if receipt.exists():
        assert json.loads(receipt.read_text())["sha256"]==video_sha
        checkpoint("delivered");return
    if state.get("delivery_started"):
        return wait("intervention","Previous Telegram send outcome is uncertain. Reconcile receipt before retrying to avoid duplicates.")
    checkpoint("delivery_started",delivery_started=True)
    run(sys.executable,"editor/send_video.py",D,DAY)
    assert receipt.exists()
    checkpoint("delivered",telegram_message_id=json.loads(receipt.read_text())["message_id"],detail="Awaiting explicit APPROVED")
if __name__=="__main__":
    try:controller()
    except Exception as e:
        # Do not leak tokens or response bodies. Detailed child-process logs stay
        # in Actions; only a sanitized alert is sent to Telegram.
        detail=type(e).__name__
        if isinstance(e,ValueError): detail+=": "+str(e)[:300]
        if isinstance(e,subprocess.CalledProcessError):detail+=f" (exit {e.returncode})"
        print("Production stage failed:",state.get("stage"),detail,flush=True)
        try:checkpoint(last_error=detail);alert("error",f"Stage {state.get('stage')} failed: {detail}. Next recovery check will resume checkpoint.")
        except Exception:print("Unable to persist failure/alert")
        raise
