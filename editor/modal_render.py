"""Bounded, opt-in Modal GPU scene renderer. No narration or credentials are sent."""
import hashlib,os,tempfile
from pathlib import Path
import modal
HERE=Path(__file__).resolve().parent
app=modal.App('techwestnews-cinematic-blender')
volume=modal.Volume.from_name('techwestnews-blender-cache',create_if_missing=True)
image=(modal.Image.debian_slim(python_version='3.11').apt_install('ffmpeg','libgl1','libegl1','libx11-6','libxi6','libxrender1','libxfixes3','libxkbcommon0','libsm6').pip_install('bpy==4.5.15').add_local_file(str(HERE/'blender_scene.py'),remote_path='/opt/twn/blender_scene.py'))
@app.function(image=image,gpu='L4',cpu=4,memory=16384,timeout=3600,max_containers=2,min_containers=0,scaledown_window=10,retries=0,volumes={'/scene-cache':volume})
def scene(category,frames,seed):
    import sys
    sys.path.insert(0,'/opt/twn');from blender_scene import render_clip
    volume.reload();key=hashlib.sha256(Path('/opt/twn/blender_scene.py').read_bytes()+f'{category}:{frames}:{seed}:1080x1920:30'.encode()).hexdigest();p=Path('/scene-cache')/(key+'.mp4')
    if not p.exists():render_clip(category,frames,p,gpu=True,seed=seed);volume.commit()
    return p.read_bytes()

def render_batch(jobs):
    if not jobs:return
    # Paid rendering must be explicitly enabled in the external runner.
    if os.environ.get('TWN_ALLOW_MODAL_GPU')!='1':raise RuntimeError('Modal rendering requires TWN_ALLOW_MODAL_GPU=1')
    with app.run():
        for job,data in zip(jobs,scene.starmap([(k,n,s) for k,n,s,_ in jobs])):
            p=Path(job[-1]);tmp=p.with_suffix('.tmp');tmp.write_bytes(data);tmp.replace(p)
