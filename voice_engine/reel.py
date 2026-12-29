"""Daily TechWestNews voice and kinetic typography reel. Run from the repo root."""
from concurrent.futures import ThreadPoolExecutor
import datetime as dt
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import wave

from voice_engine.hindi import hindi_date, hindi_text
from voice_engine.presenter_profile import SPEED

FILES = ('script.txt', 'sources.txt', 'audio.wav', 'captions.srt', 'reel.mp4')


def load_edition(folder):
    day = dt.date.fromisoformat(folder.name)
    if day.isoformat() != folder.name or folder.is_symlink():
        raise ValueError("Expected a YYYY-MM-DD directory")
    if any((folder / name).exists() for name in FILES):
        raise FileExistsError("This date already has output. Refusing to overwrite it.")
    data = json.loads((folder / 'reel.json').read_text(encoding='utf-8'))
    parts = data['segments']
    if len(parts) != 7:
        raise ValueError("Expected intro, five stories and outro")
    for i, part in enumerate(parts):
        for field, limit in [('title', 48), ('text', 360), ('spoken', 450)]:
            s = part[field].strip()
            if not s or len(s) > limit or re.search(r'[{}\\\r\n]', s):
                raise ValueError(f"Invalid {field} in segment {i}")
            part[field] = hindi_text(s, f"segment {i} {field}")
        if part['text'] != part['spoken']:
            raise ValueError(f"Segment {i}: captions must match the Hindi narration")
        if 1 <= i <= 5 and not re.fullmatch(r'https://[^\s]+', part['url']):
            raise ValueError("Missing source")
    return parts


def generate(parts, tmp, *, seed=42):
    # Use the same module layout and credentials as the tested Studio runner.
    for name in ('MODAL_TOKEN_ID', 'MODAL_TOKEN_SECRET', 'HF_TOKEN'):
        os.environ[name] = os.environ[name].strip().strip(chr(34)+chr(39)).strip()
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import indicf5_benchmark as engine
    from voice_engine.presenter_post import finish
    reference = engine.validate_reference(Path('voice_engine/voice_samples/indicf5_voice_reference.wav').read_bytes())
    revision = engine.MODEL_REVISION
    with engine.app.run():
        models = engine.prepare_models.remote(revision, os.environ['HF_TOKEN'])
        clips, metrics, _ = engine.synthesize.remote(
            [p['spoken'] for p in parts], reference, '', revision, *models, SPEED,
            cache_personal=True, seed=seed)
    print('Voice timing:', json.dumps(metrics))
    if len(clips) != len(parts):
        raise ValueError('Missing voice segments')

    def master(i):
        src = tmp / f'{i}.wav'
        src.write_bytes(clips[i])
        finish(src, tmp / f'{i}-final.wav', energetic=True)

    # Only CPU work remains. Preserve the original index for captions and merging.
    with ThreadPoolExecutor(max_workers=min(3, os.cpu_count() or 1)) as pool:
        list(pool.map(master, range(len(clips))))


def merge(parts, tmp, destination):
    times = []
    with wave.open(str(destination), 'wb') as out:
        out.setparams((1, 2, 24000, 0, 'NONE', 'not compressed'))
        for i in range(len(parts)):
            with wave.open(str(tmp / f'{i}-final.wav'), 'rb') as src:
                if src.getparams()[:3] != (1, 2, 24000) or src.getnframes() < 4800:
                    raise ValueError('Bad narration')
                start = out.tell() / 24000
                out.writeframes(src.readframes(src.getnframes()))
                times.append((start, out.tell() / 24000))
    return times


def stamp(t, srt=False):
    unit = 1000 if srt else 100
    seconds, fraction = divmod(round(t * unit), unit)
    mins, sec = divmod(seconds, 60)
    h, m = divmod(mins, 60)
    if srt:
        return f'{h:02}:{m:02}:{sec:02},{fraction:03}'
    return f'{h}:{m:02}:{sec:02}.{fraction:02}'


def render(folder, parts, times, tmp):
    ass = ["""[Script Info]
ScriptType: v4.00+
PlayResX: 1080
PlayResY: 1920
WrapStyle: 0
ScaledBorderAndShadow: yes
[V4+ Styles]
Format: Name,Fontname,Fontsize,PrimaryColour,SecondaryColour,OutlineColour,BackColour,Bold,Italic,Underline,StrikeOut,ScaleX,ScaleY,Spacing,Angle,BorderStyle,Outline,Shadow,Alignment,MarginL,MarginR,MarginV,Encoding
Style: Main,Noto Sans Devanagari,60,&H00FFFFFF,&H00FFFFFF,&H00190E09,&H00000000,-1,0,0,0,100,100,0,0,1,0,0,5,115,115,0,1
[Events]
Format: Layer,Start,End,Style,Name,MarginL,MarginR,MarginV,Effect,Text"""]
    captions = []
    end = times[-1][1]
    accent = '61F8BD'

    def add(a, b, tags, value, layer=1):
        ass.append(f'Dialogue: {layer},{stamp(a)},{stamp(b)},Main,,0,0,0,,{{{tags}}}{value}')

    def box(a, b, position, width, height, color):
        add(a, b, rf'\an7{position}\1c&H{color}&\p1', f'm 0 0 l {width} 0 {width} {height} 0 {height}', 0)

    add(0, end, r'\an4\pos(115,240)\fs58', r'टेकवेस्ट{\1c&H61F8BD&}न्यूज़')
    add(0, end, r'\an6\pos(940,240)\fs31', hindi_date(dt.date.fromisoformat(folder.name)))
    box(0, end, r'\pos(115,300)', 825, 6, '49382C')
    box(0, end, rf'\move(-710,300,115,300,0,{round(end*1000)})\clip(115,300,940,306)', 825, 6, accent)
    add(0, end, r'\fnDejaVu Sans\pos(520,1500)\fs32\fsp5\1c&H61F8BD&', 'TECHWESTNEWS.COM')
    labels = ('आज की पाँच खबरें', 'पहली खबर', 'दूसरी खबर', 'तीसरी खबर',
              'चौथी खबर', 'पाँचवीं खबर', 'हमसे जुड़े रहिए')
    for i, (p, (a, b)) in enumerate(zip(parts, times)):
        label = labels[i]
        num = ('०५', '०१', '०२', '०३', '०४', '०५', '✓')[i]
        add(a, b, rf'\move(520,585,520,520)\fs365\1c&H443226&\fad(180,100)', num)
        add(a, b, r'\pos(520,724)\fs48\1c&H61F8BD&\fad(130,80)', label)
        size = 100 if len(p['title']) <= 28 else 76
        add(a, b, rf'\move(520,955,520,908,0,300)\fs{size}\fad(140,90)', p['title'])
        words = p['text'].split()
        groups = []
        for word in words:
            if not groups or len(groups[-1]) + len(word) > 29 or len(groups[-1].split()) >= 5:
                groups.append(word)
            else:
                groups[-1] += ' ' + word
        total = sum(map(len, groups))
        left = a
        for line in groups:
            right = left + (b-a) * len(line) / total
            captions.append(f'{len(captions)+1}\n{stamp(left,True)} --> {stamp(right,True)}\n{line}\n')
            add(left, right, r'\pos(520,1240)\fs62\fad(50,35)\1c&HDBEFFF&', line)
            left = right
    (folder / 'captions.srt').write_text('\n'.join(captions), encoding='utf-8')
    (tmp / 'video.ass').write_text('\n'.join(ass)+'\n', encoding='utf-8')
    subprocess.run(['ffmpeg','-loglevel','error','-y','-f','lavfi','-i',
                    'color=c=0x091526:s=1080x1920:r=30','-i',str((folder/'audio.wav').resolve()),
                    '-t',str(end),'-vf','ass=video.ass','-c:v','libx264','-preset','veryfast',
                    '-crf','19','-pix_fmt','yuv420p','-c:a','aac','-b:a','160k',
                    '-movflags','+faststart',str((folder/'reel.mp4').resolve())], cwd=tmp,check=True)


def deliver(folder):
    import requests
    base = 'https://api.telegram.org/bot' + os.environ['TELEGRAM_BOT_TOKEN'].strip()
    with requests.Session() as http:
        _send_files(http, base, folder)


def _send_files(http, base, folder):
    """Legacy manual delivery: only the MP4, never supporting files."""
    import time
    video = folder / 'reel.mp4'
    if video.stat().st_size >= 45_000_000:
        raise ValueError('Video exceeds 45 MB')
    for attempt in range(3):
        with video.open('rb') as f:
            try:
                r = http.post(base + '/sendVideo', timeout=120,
                    data={'chat_id':os.environ['TELEGRAM_CHAT_ID'].strip(),
                          'caption':f'TechWestNews • {folder.name} — reply APPROVED',
                          'supports_streaming':'true','width':1080,'height':1920},
                    files={'video':('reel.mp4',f,'video/mp4')})
            except Exception:
                raise RuntimeError('Telegram delivery uncertain; verify before retry') from None
        if r.ok and r.json().get('ok'):
            print('Telegram sendVideo confirmed')
            return
        if attempt == 2 or r.status_code not in (429, 500, 502, 503, 504):
            raise RuntimeError(f'Telegram delivery failed: {r.status_code}')
        time.sleep(max(2**(attempt+1),r.json().get('parameters',{}).get('retry_after',0)))


if __name__ == '__main__':
    date = os.environ['EDITION']
    if not re.fullmatch(r'\d{4}-\d\d-\d\d', date):
        raise ValueError('Bad edition date')
    folder = Path('news') / date
    if os.getenv('DELIVER') == 'yes':
        deliver(folder)
    else:
        parts = load_edition(folder)
        (folder/'script.txt').write_text('\n\n'.join(p['text'] for p in parts), encoding='utf-8')
        (folder/'sources.txt').write_text('\n\n'.join(p['title']+'\n'+p['url'] for p in parts[1:6]), encoding='utf-8')
        with tempfile.TemporaryDirectory() as work:
            tmp = Path(work)
            generate(parts, tmp)
            render(folder, parts, merge(parts, tmp, folder/'audio.wav'), tmp)
