import copy,json,tempfile,unittest,wave
from pathlib import Path
from editor.storyboard import build,caption_groups,category,sha,write

class CinematicStoryboardTests(unittest.TestCase):
    def fixture(self,root):
        p=root/'production';m=root/'media';p.mkdir();m.mkdir();edition='2030-01-02';src='https://example.com/verified-story';parts=[];segments=[];asr=[]
        for i in range(3):
            text='AI मॉडल नई जानकारी देता है।';spoken='एआई मॉडल नई जानकारी देता है।';mapping=list(map(list,zip(text.split(),spoken.split())));part={'title':'AI मॉडल','text':text,'spoken':spoken,'mapping':mapping,'scene':'gpu_cluster','url':src if i==1 else ''};parts.append(part)
            a=i*3.;b=a+3.;vw=[{'word':w,'start':a+.4*j,'end':a+.4*j+.35,'confidence':.9} for j,w in enumerate(spoken.split())];words=[{'text':v[0],'start':w['start'],'end':w['end']} for v,w in zip(mapping,vw)];segments.append({'start':a,'end':b,'voice_words':vw,'words':words});asr.append({'segment':i,'expected':spoken,'recognized':spoken,'mean_logprob':[-.1]})
        write(p/'narration.json',{'segments':parts});write(p/'timings.json',{'method':'MMS_FA_CTC','segments':segments});write(p/'alignment-diagnostics.json',{'failed_segments':[],'segments':[{'passed':True}]*3});write(p/'independent-asr.json',{'segments':asr});(p/'sources.txt').write_text(src);a=[{'story':1,'type':'motion','reason':'No reusable editorial photograph'}];write(m/'verified.json',{'edition':edition,'assets':a});write(m/'manifest.json',{'edition':edition,'assets':a})
        with wave.open(str(p/'audio.wav'),'wb') as f:f.setparams((1,2,24000,0,'NONE','not compressed'));f.writeframes(b'\0\0'*216000)
        def seal():write(p/'render-handoff.json',{'edition':edition,'status':'ready','audio_sha256':sha(p/'audio.wav'),'script_sha256':sha(p/'narration.json'),'timings_sha256':sha(p/'timings.json')})
        seal();return edition,p,m,seal
    def test_timeline_and_caption_round_trip(self):
        with tempfile.TemporaryDirectory() as td:
            edition,p,m,_=self.fixture(Path(td));plan=build(edition,p,m);self.assertEqual(plan['frames'],270);self.assertEqual(len(plan['scenes']),3);self.assertFalse(plan['review_required']);self.assertEqual([x['first_frame'] for x in plan['scenes']],[0,90,180]);self.assertEqual([w for g in plan['scenes'][1]['captions'] for w in g],plan['scenes'][1]['words'])
    def test_reject_mutated_pcm(self):
        with tempfile.TemporaryDirectory() as td:
            edition,p,m,_=self.fixture(Path(td));(p/'audio.wav').write_bytes(b'wrong');self.assertRaises(ValueError,build,edition,p,m)
    def test_reject_unapproved_asset_metadata(self):
        with tempfile.TemporaryDirectory() as td:
            edition,p,m,_=self.fixture(Path(td));write(m/'verified.json',{'edition':edition,'assets':[{'story':1,'type':'motion','reason':'changed'}]});self.assertRaises(ValueError,build,edition,p,m)
    def test_reject_caption_timing_mutation_even_if_resealed(self):
        with tempfile.TemporaryDirectory() as td:
            edition,p,m,seal=self.fixture(Path(td));t=json.loads((p/'timings.json').read_text());t['segments'][1]['words'][0]['end']+=.2;write(p/'timings.json',t);seal();self.assertRaises(ValueError,build,edition,p,m)
    def test_native_categories_and_no_invented_data(self):
        self.assertEqual(category({'title':'Gemini','text':'AI Encryption guardrails'}),'ai_security');self.assertEqual(category({'title':'Product','text':'Smartphone launch'}),'phone');self.assertEqual(category({'title':'News','text':'Other topic','visual_plan':{'category':'space'}}),'space');self.assertRaises(ValueError,category,{'title':'News','text':'Other','visual_plan':{'category':'fake'}})
if __name__=='__main__':unittest.main()
