import io
import math
import tempfile
import unittest
import wave
import struct
from pathlib import Path
from voice_engine.lab_cache import segment_key, read_checkpoint, write_checkpoint, plan, wav_quality

def signal(n=24000, amp=6000):
    b=io.BytesIO()
    with wave.open(b,"wb") as w:
        w.setparams((1,2,24000,0,"NONE","not compressed"))
        w.writeframes(b"".join(struct.pack("<h",round(amp*math.sin(2*math.pi*220*i/24000))) for i in range(n)))
    return b.getvalue()
class CacheTests(unittest.TestCase):
    def test_stable_and_sensitive(self):
        a=segment_key("A","ref","transcript","text",42,{"speed":1})
        self.assertEqual(a,segment_key("A","ref","transcript","text",42,{"speed":1}))
        for args in [("B","ref","transcript","text",42,{"speed":1}),
                     ("A","new","transcript","text",42,{"speed":1}),
                     ("A","ref","new","text",42,{"speed":1}),
                     ("A","ref","transcript","new",42,{"speed":1}),
                     ("A","ref","transcript","text",43,{"speed":1}),
                     ("A","ref","transcript","text",42,{"speed":1.15})]:
            self.assertNotEqual(a,segment_key(*args))
    def test_cold_warm_partial_corrupt(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.assertEqual(plan(tmp,["a","b"],24000),[0,1])
            write_checkpoint(tmp,"a",24000,signal())
            self.assertEqual(plan(tmp,["a","b"],24000),[1])
            write_checkpoint(tmp,"b",24000,signal())
            self.assertEqual(plan(tmp,["a","b"],24000),[])
            self.assertEqual(plan(tmp,["a","c"],24000),[1])
            (Path(tmp)/"b"/"audio.wav").write_bytes(b"bad")
            self.assertEqual(plan(tmp,["a","b"],24000),[1])
    def test_metadata_missing_and_wrong_rate(self):
        with tempfile.TemporaryDirectory() as tmp:
            write_checkpoint(tmp,"a",24000,signal())
            self.assertIsNone(read_checkpoint(tmp,"a",48000))
            (Path(tmp)/"a"/"complete.json").unlink()
            self.assertIsNone(read_checkpoint(tmp,"a",24000))
    def test_reject_silence_clip_bad_duration(self):
        for data in [signal(amp=0),signal(amp=32767),signal(n=100),b"broken",signal()[:-5]]:
            with self.assertRaises((ValueError, wave.Error, EOFError)):
                wav_quality(data,24000)
    def test_verified_checkpoint_no_overwrite_unrelated(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            write_checkpoint(root,"a",24000,signal())
            saved=(root/"a"/"audio.wav").read_bytes()
            write_checkpoint(root,"b",24000,signal(amp=9000))
            self.assertEqual(saved,(root/"a"/"audio.wav").read_bytes())
if __name__=="__main__": unittest.main()
