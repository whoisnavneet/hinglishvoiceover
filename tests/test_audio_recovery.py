import tempfile, unittest, wave
from pathlib import Path
from voice_engine.audio_recovery import pcm_fingerprint,new_seed,changed_segments
from voice_engine.hindi_ctc import acceptable,variants,word_groups

class RecoveryTests(unittest.TestCase):
    def test_seed(self):
        seed=new_seed([42])
        self.assertNotEqual(seed,42)
        self.assertNotEqual(new_seed([seed]),seed)

    def test_pcm_fingerprint(self):
        with tempfile.TemporaryDirectory() as t:
            paths=[Path(t)/f"{i}.wav" for i in range(3)]
            for p,v in zip(paths,[1,1,2]):
                with wave.open(str(p),"wb") as f:
                    f.setparams((1,2,24000,0,"NONE","not compressed"))
                    f.writeframes(v.to_bytes(2,"little",signed=True)*240)
            self.assertEqual(pcm_fingerprint(paths[0]),pcm_fingerprint(paths[1]))
            self.assertNotEqual(pcm_fingerprint(paths[0]),pcm_fingerprint(paths[2]))
    def test_duplicates(self):
        self.assertEqual(changed_segments({2:"a",4:"b"},{2:"a",4:"c"}),[4])
        self.assertEqual(changed_segments({2:"a"},{2:"a"}),[])
        with self.assertRaises(ValueError):changed_segments({2:"a"},{})

    def test_hindi_numbers_remain_exact(self):
        self.assertIn("हजार",variants("हज़ार"))
        self.assertNotIn("तीस",variants("तेईस"))
        self.assertEqual(list(word_groups({"mapping":[["₹23,999","तेईस हज़ार नौ सौ निन्यानवे रुपये"],["की","की"]]})),[("₹23,999",0,6),("की",6,7)])

    def test_confidence_gates(self):
        self.assertTrue(acceptable([{"confidence":.3,"start":1,"end":2}]))
        self.assertFalse(acceptable([{"confidence":.024,"start":1,"end":2}]))
        self.assertFalse(acceptable([{"confidence":.19,"start":1,"end":2}]))
        self.assertFalse(acceptable([{"confidence":.9,"start":1,"end":2},{"confidence":.9,"start":1.5,"end":3}]))

if __name__=="__main__":unittest.main()
