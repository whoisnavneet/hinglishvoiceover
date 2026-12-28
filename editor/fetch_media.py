"""Download explicitly researched and license-reviewed static media, never stock APIs."""
import sys,json,hashlib,subprocess,urllib.request,urllib.parse,tempfile
from pathlib import Path
p=Path(sys.argv[1]); d=json.loads((p/"manifest.json").read_text())
assert p.name=="media" and p.parent.name==d["edition"]
results=[]
for a in d["assets"]:
    if a["type"]=="motion":
        results.append(a); continue
    name=a["file"]; assert name in [f"story_{a['story']}.jpg",f"story_{a['story']}.png"]
    assert urllib.parse.urlparse(a["url"]).hostname in ("upload.wikimedia.org","thumb.wikimedia.org")
    dest=p/name
    if not dest.exists():
        req=urllib.request.Request(a["url"],headers={"User-Agent":"TechWestNews editorial media/1.0 (github.com/whoisnavneet/hinglishvoiceover)"})
        with urllib.request.urlopen(req,timeout=60) as r:
            assert urllib.parse.urlparse(r.geturl()).hostname in ("upload.wikimedia.org","thumb.wikimedia.org")
            blob=r.read(16_000_001)
        assert 0<len(blob)<=16_000_000
        with tempfile.NamedTemporaryFile(dir=p,suffix=dest.suffix,delete=False) as f: f.write(blob); tmp=Path(f.name)
        try:
            meta=json.loads(subprocess.check_output(["ffprobe","-v","error","-select_streams","v:0","-show_entries","stream=width,height,codec_name","-of","json",str(tmp)]))["streams"][0]
            assert meta["width"]>=d["min_width"] and meta["codec_name"] in ("mjpeg","png"), meta
            tmp.replace(dest)
        finally: tmp.unlink(missing_ok=True)
    meta=json.loads(subprocess.check_output(["ffprobe","-v","error","-select_streams","v:0","-show_entries","stream=width,height,codec_name","-of","json",str(dest)]))["streams"][0]
    assert meta["width"]>=d["min_width"] and meta["codec_name"] in ("mjpeg","png")
    results.append(dict(a,**meta,bytes=dest.stat().st_size,sha256=hashlib.sha256(dest.read_bytes()).hexdigest()))
    print(name,meta,flush=True)
(p/"verified.json").write_text(json.dumps({"edition":d["edition"],"assets":results},indent=2,ensure_ascii=False)+"\n",encoding="utf8")
