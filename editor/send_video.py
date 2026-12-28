"""Send only the reviewed MP4; never log bot credentials or public chat metadata."""
import os, sys, time, json, hashlib
from pathlib import Path
import requests
p=Path(sys.argv[1]); video=p/"reel.mp4"; receipt=p/"telegram-receipt.json"
if receipt.exists():
    assert json.loads(receipt.read_text())["sha256"]==hashlib.sha256(video.read_bytes()).hexdigest()
    print("Already delivered"); sys.exit(0)
assert video.stat().st_size<45_000_000
manifest=json.loads((p/"verification.json").read_text())
assert manifest["sha256"]==hashlib.sha256(video.read_bytes()).hexdigest()
token=os.environ["TELEGRAM_BOT_TOKEN"].strip(); chat=os.environ["TELEGRAM_CHAT_ID"].strip()
for attempt in range(3):
    try:
        with video.open("rb") as f:
            r=requests.post("https://api.telegram.org/bot"+token+"/sendVideo",data={"chat_id":chat,"supports_streaming":"true","width":1080,"height":1920,"caption":f"TechWestNews {sys.argv[2]} — reply APPROVED to publish."},files={"video":("reel.mp4",f,"video/mp4")},timeout=120)
    except requests.RequestException:
        # A timeout after upload is ambiguous; retrying could duplicate delivery.
        raise SystemExit("Telegram delivery uncertain; reconcile before retrying") from None
    payload=r.json()
    if r.ok and payload.get("ok"):
        result=payload["result"]
        receipt.write_text(json.dumps({"sha256":manifest["sha256"],"message_id":result["message_id"],"ok":True}))
        print(json.dumps({"ok":True,"message_id":result["message_id"],"video":{k:v for k,v in result.get("video",{}).items() if k in ["width","height","duration","file_size","mime_type"]}}))
        break
    if attempt==2 or r.status_code not in [429,500,502,503,504]: raise RuntimeError("Telegram API failed: "+str(r.status_code))
    time.sleep(max(2**(attempt+1),payload.get("parameters",{}).get("retry_after",0)))
