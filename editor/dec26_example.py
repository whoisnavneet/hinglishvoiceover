"""Local ChatGPT edit example for December 26. Replace art() for each new script.
Usage: python example.py DIRECTORY [preview] with reel.json, audio.wav and captions.srt.
"""
from PIL import Image, ImageDraw, ImageFont
from pathlib import Path
import math, json, re, subprocess, sys
from functools import lru_cache
from math import sin, cos, pi
p = Path(sys.argv[1])
parts = json.loads((p / 'reel.json').read_text())['segments']

def secs(s):
    h, m, s = re.split(':', s)
    return int(h) * 3600 + int(m) * 60 + float(s.replace(',', '.'))
caps = [(secs(a), secs(b), c) for a, b, c in re.findall('([\\d:,]+) --> ([\\d:,]+)\\n([^\\n]+)', (p / 'captions.srt').read_text())]
starts = []
k = 0
for part in parts:
    starts.append(caps[k][0])
    words = []
    while len(words) < len(part['text'].split()):
        words.extend(caps[k][2].split())
        k += 1
    assert words == part['text'].split()
end = caps[-1][1]
starts.append(end)

@lru_cache(None)
def font(n):
    return ImageFont.truetype('/usr/share/fonts/truetype/noto/NotoSansDevanagari-Bold.ttf', n)
bg = '#081329'
white = '#fff8e8'
teal = '#50ead4'
yellow = '#ffbc54'
blue = '#3568fc'
red = '#ff6851'
dark = '#13294b'

def label(x, y, s, n, col=white, w=440):
    while font(n).getlength(s) > w:
        n -= 1
    f = font(n)
    a, b, c, e = f.getbbox(s)
    d.text((x - (c + a) / 2, y - (b + e) / 2), s, font=f, fill=col)

def box(x, y, w, h, c, r=8):
    d.rounded_rectangle((x, y, x + w, y + h), r, fill=c)

def line(points, c=white, w=4):
    d.line(points, fill=c, width=w, joint='curve')

def dot(x, y, r, c):
    d.ellipse((x - r, y - r, x + r, y + r), fill=c)

def phone(x, y):
    box(x - 51, y - 95, 102, 190, white, 18)
    box(x - 45, y - 89, 90, 178, bg, 15)
    box(x - 14, y - 81, 28, 5, white)
    dot(x, y - 17, 27, teal)
    dot(x, y - 23, 9, bg)
    box(x - 15, y - 11, 30, 13, bg, 6)
    dot(x - 20, y + 52, 12, red)
    dot(x + 20, y + 52, 12, teal)

def art(i, t, u):
    x = 255
    y = 383
    v = sin(t * 3) * 6
    for j in range(3):
        r = 102 + j * 28 + int(v)
        d.ellipse((x - r, y - r, x + r, y + r), outline='#244169', width=2)
    if i == 0:
        for j in range(3):
            r = 80 + j * 24 + int(t * 35) % 24
            for a in [-29, 151]:
                d.arc((x - r, y - r, x + r, y + r), a, a + 58, teal, 5)
        phone(x, y + v)
        dot(309, 318 + v, 26, yellow)
        label(309, 318 + v, '?', 33, bg)
    elif i == 1:
        dot(153, y, 78, blue)
        for a in [26, 54, 76]:
            d.ellipse((153 - a, y - 77, 153 + a, y + 77), outline=teal, width=2)
        for a in [-37, 0, 37]:
            line([(87, y + a), (219, y + a)], teal, 2)
        phone(371, y)

        def path(f):
            return (155 + 209 * f, y - 104 * sin(pi * f))
        line([path(z / 100) for z in range(101)], yellow, 4)
        dot(*path(t * 0.56 % 1), 10, white)
    elif i == 2:
        d.polygon([(105, 345), (230, 276), (355, 345)], fill=teal)
        box(110, 352, 240, 12, white)
        for a in range(130, 340, 58):
            box(a, 371, 25, 73, white, 3)
        box(102, 450, 258, 17, teal)
        dot(230, 320, 17, bg)
        label(230, 320, '₹', 23)
        yy = 397 + v
        d.polygon([(286, yy), (350, yy - 22), (414, yy), (406, yy + 62), (350, yy + 103), (294, yy + 62)], fill=blue)
        line([(319, yy + 35), (342, yy + 57), (383, yy + 9)], white, 10)
    elif i == 3:
        box(125, 289, 260, 197, white, 22)
        box(125, 289, 260, 52, red, 14)
        for a in [177, 333]:
            box(a, 269, 14, 41, teal)
        label(x, 410, 'चौदह दिन', 43, bg)
        dot(368, 469, 51, blue)
        dot(368, 469, 42, bg)
        line([(368, 440), (368, 469), (368 + 33 * cos(t * 2), 469 + 33 * sin(t * 2))], yellow, 5)
    elif i == 4:
        for j in range(8):
            a = 65 + j * 48
            h = 48 + j * 73 % 102
            box(a, 430 - h, 43, h, '#244779', 3)
            for b in range(440 - h, 420, 21):
                box(a + 9, b, 8, 7, yellow, 1)
        line([(53, 470), (455, 470)], white)
        for a in range(7):
            box(46 + a * 64 - int(95 * t) % 64, 488, 34, 5, teal)
        a = 118 + u * 50
        box(a, 349, 227, 102, yellow, 18)
        for j in range(4):
            box(a + 12 + j * 53, 361, 44, 43, bg, 6)
        for j in [43, 182]:
            dot(a + j, 449, 22, bg)
            dot(a + j, 449, 11, white)
        dot(340, 282 + v, 26, red)
        d.polygon([(316, 292 + v), (364, 292 + v), (340, 330 + v)], fill=red)
        dot(340, 282 + v, 10, white)
    elif i == 5:
        for j in range(12):
            a = j * pi / 6
            pts = [(x + r * cos(a), y + r * sin(a)) for r in (72, 143)]
            line(pts, blue, 5)
            dot(*pts[1], 9, teal)
            r = 76 + (t * 52 + j * 21) % 66
            dot(x + r * cos(a), y + r * sin(a), 5, yellow)
        box(174, 302, 162, 162, teal, 22)
        box(182, 310, 146, 146, bg, 16)
        label(x, y, 'ए आई', 39)
    else:
        for j in range(19):
            h = 20 + abs(sin(t * 4 + j * 0.51)) * 125 * (1 - abs(j - 9) / 12)
            box(89 + 18 * j, y - h / 2, 10, h, teal if j % 3 else yellow)

def frame(t):
    global d
    im = Image.new('RGB', (540, 960), bg)
    d = ImageDraw.Draw(im)
    i = max((z for z in range(7) if starts[z] <= t))
    a = starts[i]
    u = (t - a) / (starts[i + 1] - a)
    for j in range(7):
        box(40 + 62 * j, 75, 56, 4, teal if j < i else dark, 2)
    box(40 + 62 * i, 75, 56 * u, 4, teal, 2)
    label(156, 125, 'टेकवेस्टन्यूज़', 32, white)
    box(43, 107, 8, 35, teal)
    label(402, 126, ['पाँच खबरें', 'पहली खबर', 'दूसरी खबर', 'तीसरी खबर', 'चौथी खबर', 'पाँचवीं खबर', 'जुड़े रहिए'][i], 21, yellow)
    art(i, t - a, u)
    label(255, 591 + 15 * max(0, 1 - (t - a) * 5), parts[i]['title'], 38, white, 438)
    box(219, 635, 72, 5, teal)
    s = next((s for l, r, s in caps if l <= t < r), caps[-1][2])
    label(255, 704, s, 31, yellow, 432)
    return im
for j in range(7):
    frame(starts[j] + 1).save(p / f'{j}.png')
if len(sys.argv) > 2:
    sys.exit()
proc = subprocess.Popen(['ffmpeg', '-loglevel', 'error', '-n', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', '540x960', '-r', '30', '-i', '-', '-i', str(p / 'audio.wav'), '-vf', 'scale=1080:1920:flags=lanczos', '-pix_fmt', 'yuv420p', '-c:v', 'libx264', '-threads', '6', '-crf', '21', '-preset', 'veryfast', '-c:a', 'aac', '-b:a', '128k', '-movflags', '+faststart', '-shortest', str(p / 'reel.mp4')], stdin=subprocess.PIPE)
for j in range(math.ceil(end * 30)):
    proc.stdin.write(frame(j / 30).tobytes())
proc.stdin.close()
assert proc.wait() == 0
