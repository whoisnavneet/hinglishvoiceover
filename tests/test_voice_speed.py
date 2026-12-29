"""CPU-only regression checks, without Modal credentials or a GPU."""
import contextlib
import importlib.util
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import MagicMock, patch

from voice_engine import reel


def engine_module():
    modal = MagicMock()
    app = modal.App.return_value
    app.function.side_effect = lambda **kwargs: lambda f: f
    app.local_entrypoint.side_effect = lambda: lambda f: f
    path = Path(reel.__file__).with_name('indicf5_benchmark.py')
    spec = importlib.util.spec_from_file_location('indicf5_benchmark', path)
    engine = importlib.util.module_from_spec(spec)
    with patch.dict(sys.modules, modal=modal):
        spec.loader.exec_module(engine)
    return engine


class VoiceSpeedTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = Path(self.tmp.name)
        self.engine = engine_module()
        self.engine.CACHE = self.tmp.name

    def test_weights(self):
        hub = MagicMock()
        def snapshot(repo, **kwargs):
            dest = self.path / repo
            for name in kwargs['allow_patterns']:
                path = dest / name
                path.parent.mkdir(parents=True, exist_ok=True)
                if not path.exists():
                    path.write_bytes(b'weights')
            return str(dest)
        hub.snapshot_download.side_effect = snapshot
        e = self.engine
        with patch.dict(sys.modules, huggingface_hub=hub), patch.object(e,'load_components') as load:
            model, _ = e.prepare_models(e.MODEL_REVISION, '')
            e.prepare_models(e.MODEL_REVISION, '')
            self.assertEqual(load.call_count, 1)
            (Path(model)/'model.safetensors').write_bytes(b'changed weights')
            e.prepare_models(e.MODEL_REVISION, '')
            self.assertEqual(load.call_count, 2)
            with self.assertRaises(RuntimeError):
                e.prepare_models('unknown', '')

    def test_batch_and_transcript_scope(self):
        e = self.engine
        utils, torch = MagicMock(), MagicMock()
        def prep(path, text, **kwargs):
            return path, text or 'hello'
        utils.preprocess_ref_audio_text.side_effect = prep
        utils.infer_process.side_effect = lambda p,t,s,*args,**kw:(s.encode(),24000,None)
        dependencies = {'torch':torch,'f5_tts':MagicMock(),'f5_tts.infer':MagicMock(),
                        'f5_tts.infer.utils_infer':utils}
        e._encode = lambda a,r: (a,24000)
        e.load_components = MagicMock(return_value=('model','vocoder'))
        def call(text, ref, cache):
            return e.synthesize(text, ref, '', e.MODEL_REVISION,'model','vocoder',1.08,cache)
        with patch.dict(sys.modules, dependencies):
            parts = [str(i) for i in range(7)]
            clips, stats, _ = call(parts,b'personal',True)
            self.assertEqual(clips, [s.encode() for s in parts])
            self.assertEqual(stats['segments'],7)
            self.assertFalse(stats['reference_reused'])
            e.load_components.assert_called_once()
            utils.preprocess_ref_audio_text.assert_called_once()
            self.assertEqual(utils.infer_process.call_count,7)
            audio, stats, _ = call('simple',b'personal',True)
            self.assertEqual(audio,b'simple')
            self.assertTrue(stats['reference_reused'])
            self.assertFalse(call('next',b'new voice',True)[1]['reference_reused'])
            self.assertFalse(call('new',b'personal',False)[1]['reference_reused'])
            self.assertFalse(call('new',b'custom',False)[1]['reference_reused'])
            self.assertEqual(len(list(self.path.glob('personal-*.txt'))),2)
            with self.assertRaises(ValueError):
                call([],b'personal',True)

    def test_reel_single_remote_call_and_order(self):
        engine = MagicMock()
        engine.app.run.return_value = contextlib.nullcontext()
        engine.MODEL_REVISION = 'xyz'
        parts = [{'spoken':str(i)} for i in range(7)]
        engine.synthesize.remote.return_value = ([bytes([i]) for i in range(7)], {}, 'ref')
        def finish(src,dst,*,energetic=False):
            self.assertTrue(energetic)
            with src.open('rb') as f:
                dst.write_bytes(f.read())
        creds = dict(MODAL_TOKEN_ID='x',MODAL_TOKEN_SECRET='x',HF_TOKEN='x')
        with (patch.dict(sys.modules, indicf5_benchmark=engine),
              patch.dict('os.environ',creds),
              patch('voice_engine.presenter_post.finish',finish),
              patch.object(Path,'read_bytes',return_value=b'ref')):
            reel.generate(parts, self.path)
        engine.synthesize.remote.assert_called_once()
        self.assertEqual(engine.synthesize.remote.call_args.args[-1], 1.15)
        self.assertEqual(engine.synthesize.remote.call_args.args[0],[str(i) for i in range(7)])
        self.assertEqual([(self.path/f'{i}-final.wav').read_bytes() for i in range(7)],[bytes([i]) for i in range(7)])

    def test_presenter_loudness_gate_legacy_and_future(self):
        from voice_engine.presenter_profile import loudness_ok, TARGET_LUFS
        self.assertEqual(TARGET_LUFS, -12.5)
        self.assertTrue(loudness_ok(-12.8,-1.4))
        self.assertTrue(loudness_ok(-14.0,-1.5,-14.0))
        self.assertFalse(loudness_ok(-14.0,-1.5))
        self.assertFalse(loudness_ok(-12.5,-0.3))
        self.assertFalse(loudness_ok(float('nan'),-1.5))


if __name__=='__main__':
    unittest.main()
