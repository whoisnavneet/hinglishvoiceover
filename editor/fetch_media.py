"""Fetch only explicitly approved, attributed editorial assets; no stock/AI news footage."""
import hashlib,ipaddress,json,re,socket,subprocess,sys,tempfile,urllib.parse,urllib.request
from pathlib import Path
from storyboard import require,write
WIKI={'upload.wikimedia.org','thumb.wikimedia.org'}
TYPES={'photo':{'jpg','jpeg','png','webp'},'screenshot':{'jpg','png','webp'},'brand':{'png'},'footage':{'mp4','webm'}}

def fetch(folder):
    p=Path(folder);d=json.loads((p/'manifest.json').read_text());require(p.name=='media' and p.parent.name==d['edition'],'Incorrect dated media folder');hosts=WIKI|set(d.get('approved_asset_hosts',[]));results=[]
    def check_url(url):
        u=urllib.parse.urlsplit(url);require(u.scheme=='https' and u.hostname in hosts and u.port in (None,443) and not u.username and not u.password,'Unapproved asset URL');return u.hostname
    class Redirect(urllib.request.HTTPRedirectHandler):
        def redirect_request(self,req,fp,code,msg,headers,newurl):
            check_url(newurl);return super().redirect_request(req,fp,code,msg,headers,newurl)
    opener=urllib.request.build_opener(Redirect)
    for a in d['assets']:
        if a['type']=='motion':require(bool(a.get('reason')),'Motion decision requires explanation');results.append(a);continue
        typ=a['type'];name=a['file'];require(typ in TYPES and re.fullmatch(r'story_'+str(int(a['story']))+r'\.[a-z]+',name) and name.rsplit('.',1)[-1] in TYPES[typ],'Unexpected asset type or name');host=check_url(a['url']);require(all(a.get(k) for k in ('source','author','license','label','credit')),'Missing provenance or license');require(host in WIKI or (a.get('license_reviewed') is True and bool(a.get('permission_basis')) and bool(a.get('license_url'))),'Official asset needs explicit reuse permission')
        dest=p/name;limit=100_000_000 if typ=='footage' else 16_000_000
        def metadata(f):
            r=json.loads(subprocess.check_output(['ffprobe','-v','error','-select_streams','v:0','-show_entries','stream=width,height,codec_name,duration:format=duration','-of','json',str(f)]));s=r['streams'][0];require(s['width']>=max(720,d.get('min_width',720)) and s['height']>0,'Insufficient editorial resolution');codecs=('h264','vp8','vp9','av1','hevc') if typ=='footage' else ('mjpeg','png','webp');require(s['codec_name'] in codecs,'Unexpected asset codec')
            if typ=='footage':
                dur=float(r['format']['duration']);require(0<dur<=180,'Footage duration outside approved limit');subprocess.run(['ffmpeg','-v','error','-xerror','-i',str(f),'-map','0:v:0','-f','null','-'],check=True);s['duration']=dur
            return s
        if not dest.is_file():
            require(all(ipaddress.ip_address(x[4][0]).is_global for x in socket.getaddrinfo(host,443,type=socket.SOCK_STREAM)),'Asset host did not resolve to public IP');req=urllib.request.Request(a['url'],headers={'User-Agent':'TechWestNews editorial media/3.0'});tmp=None
            try:
                with opener.open(req,timeout=60) as r:
                    check_url(r.geturl());blob=r.read(limit+1)
                require(0<len(blob)<=limit,'Asset download size outside limit')
                with tempfile.NamedTemporaryFile(dir=p,suffix=dest.suffix,delete=False) as f:f.write(blob);tmp=Path(f.name)
                metadata(tmp);tmp.replace(dest)
            finally:
                if tmp:tmp.unlink(missing_ok=True)
        require(0<dest.stat().st_size<=limit,'Asset size outside limit');meta=metadata(dest);digest=hashlib.sha256(dest.read_bytes()).hexdigest();require(not a.get('expected_sha256') or a['expected_sha256']==digest,'Official asset hash mismatch');results.append(dict(a,**meta,bytes=dest.stat().st_size,sha256=digest));print(name,meta,flush=True)
    write(p/'verified.json',{'edition':d['edition'],'assets':results})
if __name__=='__main__':fetch(sys.argv[1])
