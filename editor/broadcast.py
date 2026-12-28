"""Chromium renderer; preview and encode are distinct review gates."""
import argparse, contextlib, functools, hashlib, http.server, json, math, os, shutil, subprocess, threading
from pathlib import Path
from playwright.sync_api import sync_playwright
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from editor.quality import verify_fonts
ap=argparse.ArgumentParser(); ap.add_argument("edition"); ap.add_argument("folder",type=Path); ap.add_argument("output",type=Path); ap.add_argument("--preview",action="store_true"); args=ap.parse_args()
p=args.folder; out=args.output; out.mkdir(parents=True,exist_ok=True)
data=json.loads((p/"narration.json").read_text()); timing=json.loads((p/"timings.json").read_text()); assert timing["method"] in ("MMS_FA_CTC","MMS_FA_CTC+HINDI_CTC")
end=timing["segments"][-1]["end"]
class Quiet(http.server.SimpleHTTPRequestHandler):
    def log_message(self,*args): pass
srv=http.server.ThreadingHTTPServer(("127.0.0.1",0),functools.partial(Quiet,directory=str(Path.cwd())))
threading.Thread(target=srv.serve_forever,daemon=True).start()
with sync_playwright() as pw:
    browser=pw.chromium.launch(headless=True,args=["--no-sandbox","--disable-dev-shm-usage"])
    page=browser.new_page(viewport={"width":1080,"height":1920},device_scale_factor=1)
    page.goto(f"http://127.0.0.1:{srv.server_port}/editor/broadcast.html")
    page.evaluate("""async()=>{await Promise.all([document.fonts.load('700 57px "Noto Sans"','India 5G'),document.fonts.load('700 57px "Noto Sans Devanagari"','के में क्ष त्र ज्ञ हज़ार')]);await document.fonts.ready;}""")
    assert page.evaluate("document.querySelector('header img').naturalWidth>0"), "Brand logo failed to load"
    page.evaluate("""async()=>{let d=document.createElement('div');d.id='glyph';d.style.cssText="position:absolute;left:64px;top:1040px;width:952px;padding:20px;background:#070B14;color:white;font:700 57px 'Noto Sans','Noto Sans Devanagari',sans-serif";let s=document.createElement('span');s.id='mixed-glyph';s.textContent='India के 5G Startups में $2B Investment';d.append(s);document.body.append(d);await document.fonts.ready;d.getBoundingClientRect();}""")
    cdp=page.context.new_cdp_session(page)
    cdp.send("DOM.enable");cdp.send("CSS.enable")
    root=cdp.send("DOM.getDocument")["root"]["nodeId"]
    node=cdp.send("DOM.querySelector",{"nodeId":root,"selector":"#mixed-glyph"})["nodeId"]
    browser_fonts=cdp.send("CSS.getPlatformFontsForNode",{"nodeId":node})["fonts"]
    print("Actual Chromium fonts:",json.dumps(browser_fonts),flush=True)
    actual={f["familyName"]:f for f in browser_fonts if f["glyphCount"]>0}
    assert set(actual)=={"Noto Sans","Noto Sans Devanagari"}, "Mixed script used unexpected font fallback"
    assert all("Bold" in f.get("postScriptName","") for f in actual.values()), "Expected bold runner-installed fonts"
    page.locator("#glyph").screenshot(path=str(out/"glyph.png"));page.locator("#glyph").evaluate("(el)=>el.remove()")
    entries=[]
    media_dir=Path("news")/args.edition/"media"
    if (media_dir/"manifest.json").exists():
        verified=json.loads((media_dir/"verified.json").read_text())
        assert verified["edition"]==args.edition
        manifest=json.loads((media_dir/"manifest.json").read_text())
        assert len(verified["assets"])==len(manifest["assets"])
        entries=[]
        for m in verified["assets"]:
            if m["type"]=="motion": continue
            asset=media_dir/m["file"]
            assert asset.parent==media_dir and asset.is_file()
            assert hashlib.sha256(asset.read_bytes()).hexdigest()==m["sha256"]
            entries.append(dict(m,local="/"+asset.as_posix()))
        page.evaluate("async entries=>await loadMedia(entries)",entries)
    glyph_qc=verify_fonts(data,entries)
    glyph_qc.update({"browser_fonts_verified":True,"browser_fonts":browser_fonts,"audio_sha256":hashlib.sha256((p/"audio.wav").read_bytes()).hexdigest(),"timings_sha256":hashlib.sha256((p/"timings.json").read_bytes()).hexdigest(),"script_sha256":hashlib.sha256((p/"narration.json").read_bytes()).hexdigest()})
    page.evaluate("([d,t,day])=>loadEdition(d,t,day)",[data,timing,args.edition])
    for i,s in enumerate(timing["segments"][:6]):
        ts=(s["start"]+s["end"])/2
        assert all(page.evaluate("t=>drawFrame(t)",ts).values()),f"Preview overflow {i}"
        page.screenshot(path=str(out/f"keyframe-{i}.png"))
    (out/"glyph-qc.json").write_text(json.dumps(glyph_qc,ensure_ascii=False,indent=2))
    if not args.preview:
        frames=out/"frames";frames.mkdir()
        for j in range(math.ceil(end*30)):
            ts=min(j/30,end-0.0001)
            assert all(page.evaluate("t=>drawFrame(t)",ts).values()),f"Frame overflow {j}"
            page.screenshot(path=str(frames/f"frame_{j:05d}.png"),animations="disabled")
        dest=out/"reel.mp4"
        for crf in [21,24,27]:
            subprocess.run(["ffmpeg","-hide_banner","-loglevel","error","-y","-framerate","30","-i",str(frames/"frame_%05d.png"),"-i",str(p/"audio.wav"),"-c:v","libx264","-profile:v","high","-pix_fmt","yuv420p","-crf",str(crf),"-preset","medium","-c:a","aac","-b:a","192k","-ar","48000","-shortest","-movflags","+faststart",str(dest)],check=True)
            if dest.stat().st_size<45_000_000: break
        assert dest.stat().st_size<45_000_000
        info=json.loads(subprocess.check_output(["ffprobe","-v","error","-show_streams","-show_format","-of","json",str(dest)]))
        video=next(s for s in info["streams"] if s["codec_type"]=="video"); audio=next(s for s in info["streams"] if s["codec_type"]=="audio")
        assert (video["width"],video["height"],video["r_frame_rate"],video["codec_name"],video["pix_fmt"])==(1080,1920,"30/1","h264","yuv420p")
        assert audio["codec_name"]=="aac" and audio["sample_rate"]=="48000"
        assert abs(float(info["format"]["duration"])-end)<.10
        subprocess.run(["ffmpeg","-v","error","-xerror","-i",str(dest),"-f","null","-"],check=True)
        (out/"verification.json").write_text(json.dumps({"probe":info,"bytes":dest.stat().st_size,"sha256":hashlib.sha256(dest.read_bytes()).hexdigest(),"alignment":timing["method"],"visual_review":"automated glyph and layout checks; final technical QA follows"},indent=2))
        shutil.rmtree(frames)
        shutil.copy2(out/"keyframe-0.png",out/"thumbnail.png")
        for n in ["audio.wav","voice_script.txt","script.txt","sources.txt","caption.txt","narration.json","timings.json","captions.srt","audio-qc.json"]: shutil.copy2((Path("news")/args.edition/n) if n=="caption.txt" and (Path("news")/args.edition/n).exists() else p/n,out/n)
    browser.close()
srv.shutdown()
