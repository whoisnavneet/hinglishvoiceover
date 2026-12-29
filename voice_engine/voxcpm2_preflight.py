"""One-time cache-only production integration preflight. Never starts a GPU."""
import argparse,json,tempfile
from pathlib import Path
from voice_engine.lab_stage import get_opaque_blob
from voice_engine.voxcpm2_production import generate
from voice_engine.reel import merge
from voice_engine.presenter_profile import master_merged

def main():
    p=argparse.ArgumentParser();p.add_argument('--script-blob',required=True);p.add_argument('--metrics',type=Path,required=True);a=p.parse_args()
    parts=[{'spoken':s} for s in json.loads(get_opaque_blob(a.script_blob))]
    with tempfile.TemporaryDirectory() as d:
        tmp=Path(d)
        metrics=generate(parts,tmp,cache_only=True)
        assert metrics['gpu_generated']==0 and metrics['segment_cache_hits']==len(parts)
        target=tmp/'audio.wav'
        times=merge(parts,tmp,target)
        quality=master_merged(target)
        print('Cache-only production format verified',json.dumps({'duration':times[-1][1],**quality}))
        a.metrics.write_text(json.dumps({'duration_seconds':times[-1][1],**quality,**metrics},indent=2))
if __name__=='__main__': main()
