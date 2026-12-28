import json, math, re, sys, subprocess, wave
from pathlib import Path
from functools import lru_cache
from PIL import Image, ImageDraw, ImageFont, ImageFilter
p=Path(sys.argv[1]); out=Path(sys.argv[2]); out.mkdir(parents=True,exist_ok=True)
parts=json.loads((p/'reel.json').read_text())['segments']; times=json.loads((p/'timings.json').read_text())
assert len(parts)==len(times)==7
def mixed(s):
    for a,b in [('टेकवेस्टन्यूज़','TechWestNews'),('इंस्टाग्राम','Instagram'),('यूपीआई','UPI'),('ए आई','AI'),('जियो','Jio'),('एयरटेल','Airtel'),('इंटरनेट','Internet'),('मोबाइल','Mobile'),('नेटवर्क','Network'),('वीडियो','Video'),('ऐप','App'),('बैंक','Bank'),('कैमरे','कैमरे')]: s=s.replace(a,b)
    return s
def stamp(s):
    h,m,s=s.split(':');return int(h)*3600+int(m)*60+float(s.replace(',','.'))
raw=(p/'captions.srt').read_text()
caps=[(stamp(a),stamp(b),mixed(c)) for a,b,c in re.findall(r'([\d:,]+) --> ([\d:,]+)\n([^\n]+)',raw)]
for n in ['audio.wav','script.txt','sources.txt','timings.json']:
    (out/n).write_bytes((p/n).read_bytes())
(out/'captions.srt').write_text(mixed(raw),encoding='utf8')
(out/'caption.txt').write_text('Five tech updates that matter to you: '+ ' • '.join(mixed(x['title']) for x in parts[1:6])+'\nFollow TechWestNews for daily technology news.\n#TechWestNews #TechNews #IndiaTech #CyberSecurity #Technology',encoding='utf8')
W,H=1080,1920
@lru_cache(None)
def font(n): return ImageFont.truetype('/usr/share/fonts/truetype/noto/NotoSansDevanagari-Bold.ttf',n)
@lru_cache(None)
def latin(n): return ImageFont.truetype('/usr/share/fonts/truetype/noto/NotoSans-Bold.ttf',n)
logo=Image.open('assets/logo/twn-horizontal-logo.png').convert('RGBA'); logo=logo.crop(logo.getbbox());logo.thumbnail((365,122))
bg=Image.new('RGB',(W,H)); d=ImageDraw.Draw(bg)
for y in range(H):
    q=y/H;d.line((0,y,W,y),fill=(int(9+9*q),int(15+13*q),int(34+18*q)))
for x in range(0,W,72):d.line((x,250,x,1530),fill='#17263f',width=1)
for y in range(250,1530,72):d.line((0,y,W,y),fill='#17263f',width=1)
A='#49f5d0'; B='#f4b64f'; C='#608cff'; F='#f1f6ff'; D='#172b47'
def frame(t):
    im=bg.copy();d=ImageDraw.Draw(im)
    i=next((j for j,(a,b) in enumerate(times) if a<=t<b),6);a,b=times[i];u=max(0,min(1,(t-a)/(b-a)));v=t-a
    accent=[A,B,A,C,B,C,A][i]
    def rr(box,c,r=26):d.rounded_rectangle(box,r,fill=c)
    def ln(points,c=F,w=7):d.line(points,fill=c,width=w,joint='curve')
    def dot(x,y,r,c):d.ellipse((x-r,y-r,x+r,y+r),fill=c)
    def txt(x,y,s,n=60,c=F,f=None,maxw=930):
        f=f or font
        while n>20 and d.textlength(s,font=f(n))>maxw:n-=2
        d.text((x,y),s,font=f(n),fill=c,anchor='mm')
    im.paste(logo,(72,70),logo)
    txt(905,130,'27 DEC 2026',28,F,latin)
    for j in range(7):
        x=74+j*135;rr((x,224,x+115,232),accent if j<i else D,4)
        if j==i:rr((x,224,x+max(1,115*u),232),accent,4)
    txt(540,330,'DAILY TECH / '+('0'+str(i) if 0<i<6 else 'NEWS'),31,accent,latin)
    cy=795; cx=540; bounce=12*math.sin(v*3)
    for j in range(3):
        r=200+j*65+12*math.sin(v*2+j);d.ellipse((cx-r,cy-r,cx+r,cy+r),outline='#294462',width=3)
    def phone(x,y):
        rr((x-104,y-190,x+104,y+190),F,35);rr((x-94,y-180,x+94,y+180),D,28)
        rr((x-35,y-171,x+35,y-159),F,5)
    def bank(x,y):
        d.polygon([(x-170,y-95),(x,y-185),(x+170,y-95)],fill=accent)
        rr((x-170,y-90,x+170,y-67),F,5)
        for k in [-120,-40,40,120]:rr((x+k-19,y-56,x+k+19,y+90),F,5)
        rr((x-180,y+100,x+180,y+128),accent,6)
    if i==0:
        bank(325,cy);phone(760,cy+bounce);dot(760,cy,54,accent);txt(760,cy,'?',72,D,latin)
        ln([(480,cy),(650,cy)],accent,9);dot(480+170*(v%1),cy,12,F)
    elif i==1:
        bank(540,cy-30); rr((250,cy+160,830,cy+275),D);txt(540,cy+218,'₹5,30,000',72,accent,latin)
        for k in range(4):
            x=250+580*((v*.45+k*.23)%1);dot(x,cy-220+30*math.sin(v*2+k),18,accent)
        txt(540,cy-250,'RECOVERED',42,accent,latin)
    elif i==2:
        phone(540,cy); 
        for j in range(3):
            yy=cy-90+j*95;dot(484,yy,22,accent if u*3>=j else '#64758c');ln([(473,yy),(483,yy+10),(496,yy-11)],D,5);rr((520,yy-8,604,yy+8),F,5)
        txt(540,cy+250,'JAN SAMVAD',47,accent,latin)
    elif i==3:
        for j,(name,col) in enumerate([('Jio',C),('Airtel','#ff6671')]):
            yy=cy-105+j*170;txt(230,yy,name,48,col,latin);rr((345,yy-22,860,yy+22),D,18)
            length=(440 if j==0 else 310)*min(1,v*1.3);rr((345,yy-22,345+max(1,length),yy+22),col,18)
        txt(540,cy+220,'LOWER LATENCY',43,accent,latin)
    elif i==4:
        rr((300,cy-135,715,cy+40),F,30);d.polygon([(715,cy-100),(820,cy-155),(820,cy+60),(715,cy+8)],fill=accent);dot(390,cy-48,55,D);dot(390,cy-48,26,C)
        ln([(560,cy+45),(560,cy+150),(710,cy+150)],F,14)
        for j in range(4):
            x=220+j*180;yy=cy+235;rr((x,yy,x+90,yy+90),D);dot(x+45,yy+45,18,accent)
        txt(540,cy-245,'450 AI CAMERAS',54,accent,latin)
    elif i==5:
        phone(300,cy);rr((225,cy-70,375,cy+65),'#b54984');txt(300,cy,'!',78,F,latin)
        bank(760,cy);ln([(410,cy),(580,cy)],accent,10);dot(410+170*(v%1),cy,12,F)
        txt(540,cy+250,'APPEAL / PROPOSAL',42,accent,latin)
    else:
        for j in range(23):
            h=20+abs(math.sin(v*4+j*.55))*200;rr((125+j*36,cy-h/2,145+j*36,cy+h/2),accent if j%3 else B,8)
        txt(540,cy+250,'FOLLOW FOR DAILY TECH',43,accent,latin)
    txt(540,1200+int(24*max(0,1-v*4)),mixed(parts[i]['title']),72,F)
    rr((440,1280,640,1288),accent,4)
    cap=next((s for l,r,s in caps if l<=t<r),'')
    rr((68,1380,1012,1535),'#101e35',35);txt(540,1458,cap,53,accent,maxw=850)
    txt(540,1680,'TECHWESTNEWS.COM',30,F,latin)
    return im
end=times[-1][1]
frame(1).save(out/'thumbnail.png')
for i,(a,b) in enumerate(times):frame((a+b)/2).resize((270,480)).save(out/f'qa-{i}.png')
cmd=['ffmpeg','-v','error','-n','-f','rawvideo','-pix_fmt','rgb24','-s','1080x1920','-r','30','-i','-','-i',str(p/'audio.wav'),'-c:v','libx264','-threads','4','-preset','veryfast','-crf','20','-pix_fmt','yuv420p','-c:a','aac','-b:a','160k','-movflags','+faststart','-shortest',str(out/'reel.mp4')]
proc=subprocess.Popen(cmd,stdin=subprocess.PIPE)
for j in range(math.ceil(end*30)):proc.stdin.write(frame(j/30).tobytes())
proc.stdin.close();assert proc.wait()==0
info=json.loads(subprocess.check_output(['ffprobe','-v','error','-show_streams','-show_format','-of','json',str(out/'reel.mp4')]))
v=next(s for s in info['streams'] if s['codec_type']=='video'); au=next(s for s in info['streams'] if s['codec_type']=='audio')
assert (v['width'],v['height'],v['r_frame_rate'])==(1080,1920,'30/1')
assert abs(float(info['format']['duration'])-end)<.15
(out/'verification.json').write_text(json.dumps({'video':v,'audio':au,'duration':end,'caption_alignment':'segment-aligned, estimated phrase timings; not word-level verified','visual_qa':'seven preview frames generated; human review pending'},indent=2))
