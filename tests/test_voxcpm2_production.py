import io,json,sys,tempfile,unittest,wave
from pathlib import Path
from unittest.mock import MagicMock,patch
from voice_engine import reel
from voice_engine import voxcpm2_production as vox
from voice_engine.lab_cache import sha,wav_quality

def fixture():
    import math,array
    out=io.BytesIO()
    samples=array.array('h',(int(9000*math.sin(i*2*math.pi*220/48000)) for i in range(48000*2)))
    with wave.open(out,'wb') as w:
        w.setparams((1,2,48000,0,'NONE','not compressed'));w.writeframes(samples.tobytes())
    return out.getvalue()
class TestVoxProduction(unittest.TestCase):
    def test_same_adapter_both_paths(self):
        for count in (4,7,10):
            parts=[{'spoken':'विंडोज़ टेस्ट '+str(i)} for i in range(count)]
            with patch.object(vox,'generate') as g:
                reel.generate(parts,Path('/tmp'),seed=42)
                g.assert_called_once_with(parts,Path('/tmp'),seed=42)
    def test_cache_hit_and_verified_result(self):
        data=fixture();key='a'*64
        meta=json.dumps({'rate':48000,'key':key,'sha256':sha(data),'quality':wav_quality(data,48000)}).encode()
        mod=MagicMock()
        mod.Volume.from_name.return_value.read_file.side_effect=lambda p:[meta if p.endswith('json') else data]
        with patch.dict(sys.modules,modal=mod),patch.object(vox.runtime,'run_plan',return_value={'keys':[key],'missing':[]}),patch.object(vox.runtime,'run_gpu') as gpu:
            clips,metrics=vox.synthesize([{'spoken':'विंडोज़ टेस्ट'}],cache_only=True)
            self.assertEqual(clips,[data]);self.assertEqual(metrics['gpu_generated'],0);gpu.assert_not_called()
    def test_cache_only_fail_closed(self):
        with patch.dict(sys.modules,modal=MagicMock()),patch.object(vox.runtime,'run_plan',return_value={'keys':['a'*64],'missing':[0]}),patch.object(vox.runtime,'run_gpu') as gpu:
            with self.assertRaises(RuntimeError): vox.synthesize([{'spoken':'विंडोज़ टेस्ट'}],cache_only=True)
            gpu.assert_not_called()
    def test_reject_invalid_checkpoint(self):
        vol=MagicMock();vol.read_file.return_value=[b'{"key":"bad"}']
        with self.assertRaises(ValueError): vox.fetch_clip(vol,'a'*64)
    def test_master_duration_and_format(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp);(p/'raw.wav').write_bytes(fixture())
            vox.finish_clip(p/'raw.wav',p/'0-final.wav',tail_gap=True)
            with wave.open(str(p/'0-final.wav'),'rb') as w:
                self.assertEqual(w.getparams()[:3],(1,2,24000));self.assertEqual(w.getnframes(),50880)
    def test_no_legacy_fallback(self):
        with patch.object(vox.runtime,'run_plan',side_effect=ValueError('bad ref')),patch.dict(sys.modules,modal=MagicMock()):
            with self.assertRaises(ValueError): vox.synthesize([{'spoken':'विंडोज़ टेस्ट'}])
if __name__=='__main__': unittest.main()
