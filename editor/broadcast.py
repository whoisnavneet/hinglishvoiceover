"""External renderer: validated storyboard, Chromium text, Blender/real assets, FFmpeg master."""
import argparse,base64,contextlib,hashlib,json,math,os,shutil,subprocess,sys,time,wave
from pathlib import Path
from fractions import Fraction
import cv2,numpy as np
from scipy.signal import resample_poly,correlate
from scipy.ndimage import uniform_filter1d
from playwright.sync_api import sync_playwright
sys.path.insert(0,str(Path(__file__).resolve().parent))
from storyboard import build,read,write,sha,require,FPS,VERSION
W,H=1080,1920
HERE=Path(__file__).resolve().parent

def run(*args,**kw):return subprocess.run(list(map(str,args)),check=True,**kw)
def probe(p):return json.loads(subprocess.check_output(['ffprobe','-v','error','-show_streams','-show_format','-of','json',str(p)]))
def uri(p):return 'data:image/png;base64,'+base64.b64encode(Path(p).read_bytes()).decode()
def visual_key(s):return hashlib.sha256(json.dumps([VERSION,s['category'],s['last_frame']-s['first_frame'],s['text'],sha(HERE/'blender_scene.py')],ensure_ascii=False).encode()).hexdigest()[:24]
def select_visuals(plan,media,cache,backend,art):
    jobs=[];visuals=[]
    for s in plan['scenes']:
        a=s['asset'];n=s['last_frame']-s['first_frame'];key=visual_key(s)
        if a['type'] in ('photo','screenshot'):v={'path':str(media/a['file']),'kind':'photo','credit':a['label']+' | '+a['credit']}
        elif a['type']=='footage':
            source=media/a['file'];dest=cache/('footage-'+a['sha256'][:16]+'-'+str(n)+'-'+str(a.get('clip_start',0)).replace('.','_')+'.mp4');offset=float(a.get('clip_start',0));require(math.isfinite(offset) and offset>=0,'Invalid approved footage start')
            if not dest.exists():
                meta=probe(source);require(float(meta['format']['duration'])>=offset+n/FPS,'Approved footage is shorter than its intended shot; no looping or fabricated frames')
                tmp=dest.with_name(dest.stem+'.tmp.mp4');run('ffmpeg','-v','error','-y','-ss',offset,'-i',source,'-map','0:v:0','-an','-vf','scale=1080:1920:force_original_aspect_ratio=increase,crop=1080:1920,fps=30,setsar=1','-frames:v',n,'-c:v','libx264','-crf','12','-pix_fmt','yuv420p',tmp);tmp.replace(dest)
            v={'path':str(dest),'kind':'footage','credit':a['label']+' | '+a['credit']}
        elif backend=='review':
            path=art/(s['category']+'.jpg');require(path.is_file(),f'Missing explicitly labeled review art: {path}');v={'path':str(path),'kind':'illustration','credit':'Concept illustration • not news footage'+(' | '+a['credit'] if a.get('credit') else '')}
        else:
            dest=cache/(key+'.mp4');v={'path':str(dest),'kind':'blender','credit':'Conceptual Blender reconstruction • not news footage'+(' | '+a['credit'] if a.get('credit') else '')}
            if not dest.exists():jobs.append((s['category'],n,int(key[:8],16),str(dest)))
        visuals.append(v)
    if jobs:
        if backend=='modal':
            from modal_render import render_batch
            render_batch(jobs)
        else:
            from blender_scene import render_clip
            for category,n,seed,dest in jobs:render_clip(category,n,Path(dest),gpu=False,seed=seed)
    for s,v in zip(plan['scenes'],visuals):
        if v['kind'] in ('blender','footage'):
            stream=probe(v['path'])['streams'][0];require((stream['width'],stream['height'],int(stream['nb_frames']))==(W,H,s['last_frame']-s['first_frame']),'Blender clip dimensions or length mismatch')
    if 'hook_story' in plan['scenes'][0]:
        candidate=visuals[plan['scenes'][0]['hook_story']]
        if candidate['kind'] in ('photo','illustration'):visuals[0]=dict(candidate,credit='Coming up • '+candidate['credit'],hook_story=plan['scenes'][0]['hook_story'])
    return visuals

def layer(png,x=0,y=0):
    a=cv2.imdecode(np.frombuffer(png,np.uint8),cv2.IMREAD_UNCHANGED);require(a is not None and a.shape[2]==4,'Expected RGBA overlay');nz=cv2.findNonZero(a[:,:,3]);
    if nz is None:return None
    u,v,w,h=cv2.boundingRect(nz);a=a[v:v+h,u:u+w];alpha=a[:,:,3:4].astype(np.float32)/255
    return x+u,y+v,a[:,:,:3].astype(np.float32)*alpha,1-alpha

def blend(frame,o):
    if o is None:return
    x,y,fg,inv=o;h,w=fg.shape[:2];require(0<=x and x+w<=W and 0<=y and y+h<=H,'Overlay outside canvas');roi=frame[y:y+h,x:x+w];roi[:]=(roi*inv+fg).astype(np.uint8)

def overlays(plan,visuals,media,gsap,review):
    headers={};caps={};metrics=[]
    with sync_playwright() as pw:
        browser=pw.chromium.launch(executable_path=os.environ.get('CHROMIUM_BIN') or shutil.which('chromium') or None,headless=True,args=['--no-sandbox','--disable-dev-shm-usage']);page=browser.new_page(viewport={'width':W,'height':H},device_scale_factor=1);page.set_content((HERE/'broadcast.html').read_text());page.evaluate('document.fonts.ready')
        if gsap.is_file():page.add_script_tag(path=str(gsap))
        require(review or page.evaluate('!!window.gsap'),'GSAP dependency unavailable')
        page.evaluate("""()=>{let e=document.createElement('span');e.id='fontprobe';e.textContent='Tech के 5G में';e.style.font='700 62px Noto Sans,Noto Sans Devanagari';document.body.append(e);e.getBoundingClientRect()}""");cdp=page.context.new_cdp_session(page);cdp.send('DOM.enable');cdp.send('CSS.enable');root=cdp.send('DOM.getDocument')['root']['nodeId'];node=cdp.send('DOM.querySelector',{'nodeId':root,'selector':'#fontprobe'})['nodeId'];fonts=cdp.send('CSS.getPlatformFontsForNode',{'nodeId':node})['fonts'];require({'Noto Sans','Noto Sans Devanagari'}<={x['familyName'] for x in fonts if x['glyphCount']>0},'Unexpected font fallback');page.locator('#fontprobe').evaluate('(e)=>e.remove()')
        def snap(y,h):return layer(page.screenshot(clip={'x':0,'y':y,'width':W,'height':h},omit_background=True),0,y)
        for s,v in zip(plan['scenes'],visuals):
            i=s['index'];brand=uri(media/s['asset']['file']) if s['asset']['type']=='brand' else ''
            for j,b in enumerate(s['beats']):
                samples=[]
                for progress in (0,.5,1):
                    q=page.evaluate('x=>header(x)',{'scene':s,'beat':b,'day':plan['edition'],'brand':brand,'credit':v['credit'],'hook':i==0,'outro':i==len(visuals)-1,'progress':progress});require(q['passed'],f'Header overflow {i}/{j}: {q}');page.evaluate("async()=>{const x=document.querySelector('.brandimg');if(!x.hidden)await x.decode()}");samples.append(snap(0,1180));metrics.append({'scene':i,'beat':j,'progress':progress,**q})
                headers[i,j]=(samples,snap(1510,160))
            for j,g in enumerate(s['captions']):
                for active in range(-1,len(g)):
                    q=page.evaluate('x=>caption(x)',{'words':[w['text'] for w in g],'active':active,'amber':i%2==0});require(q['passed'],f'Caption overflow {i}/{j}/{active}');caps[i,j,active]=snap(1200,280);metrics.append({'scene':i,'caption':j,'active':active,**q})
            print(f'Layout states generated: scene {i}',flush=True)
        browser.close()
    return headers,caps,metrics,fonts

def prepare_image(path):
    im=cv2.imread(str(path));require(im is not None,'Unreadable visual');h,w=im.shape[:2];scale=max(W/w,H/h)*1.24;return cv2.resize(im,(max(W,round(w*scale)),max(H,round(h*scale))),interpolation=cv2.INTER_CUBIC)
def photo_frame(im,p,u,i):
    h,w=im.shape[:2];z=1+.12*p+.045*math.sin(math.pi*u);dx=(w-W/z)*(.5+.29*math.sin(p*math.pi+i));dy=(h-H/z)*(.5+.20*math.cos(p*math.pi+i*.7));return cv2.warpAffine(im,np.float32([[z,0,-dx*z],[0,z,-dy*z]]),(W,H),flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)

def mix_audio(p,plan,out):
    with wave.open(str(p),'rb') as f:voice=np.frombuffer(f.readframes(f.getnframes()),'<i2').astype(np.float32)/32768
    voice=resample_poly(voice,2,1).astype(np.float32);n=len(voice);sr=48000;t=np.arange(n,dtype=np.float32)/sr;energy=np.sqrt(np.maximum(0,uniform_filter1d(voice*voice,size=4800)));duck=.2+.8*np.exp(-energy*25);bed=np.zeros(n,np.float32)
    chords=[(55,82.407,110),(65.406,98,130.813),(49,73.416,98),(55,82.407,110)]
    for k,notes in enumerate(chords):
        a=k*n//4;b=(k+1)*n//4;tt=t[a:b];env=np.sin(np.pi*np.linspace(0,1,b-a,dtype=np.float32)).clip(0)**.6
        for f in notes:bed[a:b]+=.004*np.sin(2*np.pi*f*tt+.16*np.sin(2*np.pi*.19*tt))*env
    bed+=.002*np.sin(2*np.pi*220*t)*(.5+.5*np.sin(2*np.pi*1.5*t))**8
    for s in plan['scenes'][1:]:
        a=max(0,round((s['start']-.12)*sr));b=min(n,a+round(.38*sr));x=np.arange(b-a,dtype=np.float32)/sr;bed[a:b]+=.009*np.sin(2*np.pi*(150*x+1400*x*x))*np.sin(np.pi*np.linspace(0,1,b-a))**2
    bed*=duck*np.minimum(1,np.minimum(t*2,(t[-1]-t)*2));gain=min(1.,max(0.,(.995-np.max(np.abs(voice)))/(np.max(np.abs(bed))+1e-9)));mix=np.clip(voice+gain*bed,-.999,.999)
    with wave.open(str(out),'wb') as f:f.setparams((2,2,sr,0,'NONE','not compressed'));f.writeframes((np.repeat(mix[:,None],2,axis=1)*32767).astype('<i2').tobytes())
    rms=np.array([np.sqrt(np.mean(voice[j*1600:min(n,(j+1)*1600)]**2)) for j in range(math.ceil(n/1600))]);return voice,rms

def encode_scene(s,v,headers,caps,rms,dest,preview):
    n=s['last_frame']-s['first_frame'];i=s['index'];capture=cv2.VideoCapture(v['path']) if v['kind'] in ('blender','footage') else None;im=None if capture else prepare_image(v['path']);start=time.monotonic();alpha=np.interp(np.arange(H)/H,[0,.38,.72,1],[.82,.25,.88,1]).astype(np.float32).reshape(H,1,1);shade=1-alpha;dark=alpha*np.array([18,10,6],np.float32);grain=np.random.default_rng(i+701).integers(-2,3,(H,W,3),dtype=np.int16);tmp=dest.with_name(dest.stem+'.tmp.mp4')
    args=['ffmpeg','-hide_banner','-loglevel','error','-y','-f','rawvideo','-pix_fmt','bgr24','-s:v',f'{W}x{H}','-r','30','-i','pipe:0','-an','-vf','scale=in_range=full:out_range=tv:out_color_matrix=bt709','-c:v','libx264','-profile:v','high','-preset','slow','-crf','16','-threads','4','-pix_fmt','yuv420p','-color_range','tv','-colorspace','bt709','-color_primaries','bt709','-color_trc','bt709','-movflags','+faststart',str(tmp)]
    proc=subprocess.Popen(args,stdin=subprocess.PIPE);last=None;motion=[]
    try:
        for j in range(n):
            k=s['first_frame']+j;t=min(k/FPS,s['end']-.000001);jbeat=next((b for b,x in enumerate(s['beats']) if x['start']<=t<x['end']),0 if t<s['start'] else len(s['beats'])-1);b=s['beats'][jbeat];u=max(0,min(1,(t-b['start'])/(b['end']-b['start'])));p=j/max(1,n-1)
            if capture:
                ok,frame=capture.read();require(ok and frame.shape[:2]==(H,W),'Missing Blender frame')
            else:frame=photo_frame(im,p,u,i)
            frame=(frame.astype(np.float32)*shade+dark).astype(np.uint8);frame=cv2.add(frame,grain,dtype=cv2.CV_8U)
            transition=min(j,n-1-j)/10.5
            if transition<1 and i>0:
                strength=(1-max(0,transition))**2
                if s['transition']=='slide':frame=cv2.warpAffine(frame,np.float32([[1,0,45*strength],[0,1,0]]),(W,H),borderMode=cv2.BORDER_REPLICATE)
                elif s['transition']=='focus':frame=cv2.GaussianBlur(frame,(15,15),5*strength+.1)
                elif s['transition']=='light':frame=cv2.addWeighted(frame,1.,np.full_like(frame,(255,217,0)),.10*strength,0)
                else:frame=cv2.addWeighted(frame,1.,np.full_like(frame,(18,10,6)),.08*strength,0)
            cv2.line(frame,(70,36),(940,36),(48,46,39),4);cv2.line(frame,(70,36),(70+round(870*(j+1)/n),36),(255,217,0),5)
            hs,credit=headers[i,jbeat];phase=min(2,int(max(0,t-b['start'])*10));blend(frame,hs[phase]);blend(frame,credit)
            groups=s['captions'];gidx=next((g for g,x in enumerate(groups) if t<=x[-1]['end']),len(groups)-1);g=groups[gidx];active=next((a for a,x in enumerate(g) if x['start']<=t<x['end']),-1);blend(frame,caps[i,gidx,active])
            for bar in range(24):
                idx=max(0,min(len(rms)-1,k-12+bar));h=max(2,min(30,int(rms[idx]*185)));x=70+bar*13;cv2.line(frame,(x,1490-h),(x,1490+h),(255,217,0),3)
            small=cv2.resize(frame,(54,96),interpolation=cv2.INTER_AREA);motion.append(float(np.mean(cv2.absdiff(small,last))) if last is not None else 1.);last=small
            if j in (n//3,2*n//3):cv2.imwrite(str(preview/f'scene-{i}-{j}.jpg'),frame)
            proc.stdin.write(frame.tobytes())
        proc.stdin.close();require(proc.wait()==0,'FFmpeg scene encode failed');tmp.replace(dest)
    except BaseException:
        with contextlib.suppress(Exception):proc.stdin.close();proc.kill();proc.wait()
        tmp.unlink(missing_ok=True);raise
    finally:
        if capture:capture.release()
    require(int(probe(dest)['streams'][0]['nb_frames'])==n,'Scene frame count mismatch');print(f'Scene {i}: {n} frames, {time.monotonic()-start:.1f}s',flush=True);return {'scene':i,'frames':n,'mean_frame_motion':float(np.mean(motion)),'sha256':sha(dest)}

def verify(video,plan,voice,layout,visuals,mode):
    info=probe(video);v=next(x for x in info['streams'] if x['codec_type']=='video');a=next(x for x in info['streams'] if x['codec_type']=='audio');require((v['width'],v['height'],v['avg_frame_rate'],v['r_frame_rate'],v['codec_name'],v['pix_fmt'],v['profile'],int(v['nb_frames']))==(W,H,'30/1','30/1','h264','yuv420p','High',plan['frames']),'Master video format mismatch');require(v.get('color_space')=='bt709' and v.get('color_range')=='tv' and v.get('color_primaries')=='bt709' and v.get('color_transfer')=='bt709','Rec.709 metadata missing');require(a['codec_name']=='aac' and a['sample_rate']=='48000','Master audio format mismatch');require(abs(float(a['duration'])-plan['duration'])<=1/FPS and abs(float(v['duration'])-plan['duration'])<=1/FPS,'Master duration mismatch')
    pts=json.loads(subprocess.check_output(['ffprobe','-v','error','-select_streams','v:0','-show_frames','-show_entries','frame=best_effort_timestamp','-of','json',str(video)]))['frames'];base=Fraction(v['time_base']);require(len(pts)==plan['frames'] and all(Fraction(int(f['best_effort_timestamp']))*base==Fraction(i,FPS) for i,f in enumerate(pts)),'Frame timestamps are not exact CFR')
    scan=run('ffmpeg','-hide_banner','-v','info','-xerror','-i',video,'-vf','blackdetect=d=0.10:pix_th=0.10:pic_th=0.98,freezedetect=n=-50dB:d=0.75','-f','null','-',capture_output=True,text=True).stderr;failures=[x for x in scan.splitlines() if 'black_start:' in x or 'freeze_start:' in x];require(not failures,'Black/frozen frames: '+str(failures[:4]));actual=np.frombuffer(subprocess.check_output(['ffmpeg','-v','error','-i',str(video),'-map','0:a:0','-ac','1','-ar','48000','-f','f32le','-']),np.float32);sync=[]
    for fraction in (.12,.5,.85):
        k=round(len(voice)*fraction);n=min(24000,len(voice)-k-2400);pad=2400;x=voice[k:k+n];y=actual[k-pad:k+n+pad];c=correlate(y,x,mode='valid',method='fft');idx=int(np.argmax(c));z=y[idx:idx+n];r=float(np.corrcoef(x,z)[0,1]);off=(idx-pad)/48000;require(r>=.9 and abs(off)<=1/FPS,'Audio sync mismatch');sync.append({'fraction':fraction,'offset_seconds':off,'correlation':r})
    return {'technical_passed':True,'publication_ready':mode!='review','mode':mode,'edition':plan['edition'],'frames':plan['frames'],'duration':plan['duration'],'bytes':video.stat().st_size,'sha256':sha(video),'layout_states_checked':len(layout),'all_frame_timestamps_verified':True,'black_or_frozen_frames':failures,'audio_sync':sync,'visual_sources':[x['kind'] for x in visuals],'probe':info,'limitations':['Editorial truth and licensing depend on approved sources; technical checks do not prove journalistic truth or visual taste.']+(['Blender and GSAP unavailable in offline review; illustrative stills are not genuine 3D animation.'] if mode=='review' else [])}

def main():
    ap=argparse.ArgumentParser();ap.add_argument('edition');ap.add_argument('folder',type=Path);ap.add_argument('output',type=Path);ap.add_argument('--media',type=Path);ap.add_argument('--backend',choices=['local','modal','review'],default='modal');ap.add_argument('--review-art',type=Path);ap.add_argument('--gsap',type=Path,default=HERE.parent/'node_modules/gsap/dist/gsap.min.js');ap.add_argument('--preview',action='store_true');args=ap.parse_args();p=args.folder.resolve();out=args.output.resolve();out.mkdir(parents=True,exist_ok=True);media=(args.media or p.parent/'media').resolve();cache=out/'render-cache';cache.mkdir(exist_ok=True);cv2.setNumThreads(2)
    plan=build(args.edition,p,media);write(out/'storyboard.json',plan);require(args.backend=='review' or not plan['review_required'],'Unresolved contextual or factual visual decisions; see storyboard.json');require(args.backend!='review' or args.review_art is not None,'Review mode needs explicitly labeled art');require(args.backend=='review' or args.gsap.is_file(),'GSAP missing; no production render started');visuals=select_visuals(plan,media,cache,args.backend,args.review_art)
    write(out/'asset-attribution.json',[{'scene':s['index'],'story_source':s['source'],'asset':s['asset'],'visual_kind':v['kind'],'credit':v['credit'],'visual_sha256':sha(v['path']),'hook_source':plan['scenes'][v['hook_story']]['asset'] if 'hook_story' in v else None} for s,v in zip(plan['scenes'],visuals)])
    headers,caps,layout,fonts=overlays(plan,visuals,media,args.gsap,args.backend=='review');write(out/'layout-qc.json',{'passed':True,'states':layout,'fonts':fonts,'html_sha256':sha(HERE/'broadcast.html')});voice,rms=mix_audio(p/'audio.wav',plan,cache/'mix.wav')
    for s,v in zip(plan['scenes'],visuals):
        i=s['index'];im=prepare_image(v['path']) if v['kind'] not in ('blender','footage') else None
        if im is not None:frame=photo_frame(im,.25,.25,i)
        else:
            cap=cv2.VideoCapture(v['path']);cap.set(cv2.CAP_PROP_POS_FRAMES,(s['last_frame']-s['first_frame'])//3);ok,frame=cap.read();cap.release();require(ok,'Missing preview frame')
        shade=np.interp(np.arange(H)/H,[0,.38,.72,1],[.82,.25,.88,1]).astype(np.float32)[:,None,None];frame=(frame*(1-shade)+shade*np.array([18,10,6],np.float32)).astype(np.uint8);blend(frame,headers[i,0][0][2]);blend(frame,headers[i,0][1]);blend(frame,caps[i,0,0]);cv2.imwrite(str(out/f'preview-{i}.jpg'),frame)
    if args.preview:return
    clips=[];logs=[]
    for s,v in zip(plan['scenes'],visuals):
        key=hashlib.sha256(json.dumps([VERSION,plan['inputs'],s,sha(v['path']),sha(HERE/'broadcast.html'),sha(__file__),args.backend,sha(args.gsap) if args.gsap.is_file() else 'offline'],ensure_ascii=False).encode()).hexdigest()[:24];dest=cache/(f'scene-{s["index"]}-{key}.mp4');stamp=dest.with_suffix('.json');log=None
        if dest.exists() and stamp.exists():
            candidate=read(stamp)
            if candidate.get('sha256')==sha(dest):log=candidate
        if log is None:
            for attempt in range(2):
                try:log=encode_scene(s,v,headers,caps,rms,dest,out);write(stamp,log);break
                except Exception:
                    dest.unlink(missing_ok=True)
                    if attempt:raise
        clips.append(dest);logs.append(log)
    write(out/'render-log.json',logs);concat=cache/'concat.txt';concat.write_text(''.join("file '"+x.name+"'\n" for x in clips));name=f'TechWestNews-{"review" if args.backend=="review" else "final"}-{args.edition}.mp4';dest=out/name;tmp=out/('encoding-'+name)
    run('ffmpeg','-hide_banner','-loglevel','error','-y','-f','concat','-safe','0','-i',concat,'-i',cache/'mix.wav','-map','0:v:0','-map','1:a:0','-c:v','copy','-bsf:v','h264_metadata=video_full_range_flag=0:colour_primaries=1:transfer_characteristics=1:matrix_coefficients=1','-color_range','tv','-color_primaries','bt709','-color_trc','bt709','-colorspace','bt709','-c:a','aac','-b:a','320k','-ar','48000','-movflags','+faststart+write_colr',tmp)
    try:report=verify(tmp,plan,voice,layout,visuals,args.backend)
    except Exception as exc:
        write(out/'quality-validation.json',{'technical_passed':False,'publication_ready':False,'mode':args.backend,'error':str(exc)});raise
    tmp.replace(dest);write(out/'quality-validation.json',report);print(f'Completed: {dest} ({report["bytes"]} bytes); publication_ready={report["publication_ready"]}',flush=True)
if __name__=='__main__':main()
