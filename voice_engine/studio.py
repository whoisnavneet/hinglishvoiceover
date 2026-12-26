"""Private Studio runner. Only the opaque job ID reaches GitHub Actions."""
import hashlib
import hmac
import json
import os
from pathlib import Path
import re
import tempfile
import sys
import traceback
import time
import wave

import requests

JOB = os.environ['JOB_ID']
RUN = os.environ['GITHUB_RUN_ID']
HTTP = requests.Session()
BASE = 'https://voice.webline.cloud/internal/'
if not re.fullmatch('[a-f0-9]{32}', JOB):
    raise ValueError('Invalid job')


def callback(action, payload=None):
    data = payload if isinstance(payload, bytes) else json.dumps(payload or {}).encode()
    timestamp = str(int(time.time()))
    digest = hashlib.sha256(data).hexdigest()
    message = f'{action}:{JOB}:{RUN}:{timestamp}:{digest}'.encode()
    sig = hmac.new(os.environ['TELEGRAM_BOT_TOKEN'].strip().encode(), message, 'sha256').hexdigest()
    r = HTTP.post(BASE + action, data=data, timeout=50, allow_redirects=False,
                      headers={'X-Job': JOB, 'X-Run': RUN, 'X-Time': timestamp, 'X-Signature': sig})
    if r.status_code != 200:
        raise RuntimeError(f'{action} HTTP {r.status_code}')
    return r.json()


def execute():
    for name in ('MODAL_TOKEN_ID', 'MODAL_TOKEN_SECRET', 'HF_TOKEN'):
        os.environ[name] = os.environ[name].strip().strip(chr(34)+chr(39)).strip()
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import indicf5_benchmark as engine
    from voice_engine.presenter_post import finish
    job = callback('claim')
    gpu = 0
    stage = 'validating reference and models'
    try:
        transcript = ''
        if job.get('voice') == 'demo':
            engine.prepare_demo_reference()
            ref = engine.validate_reference(engine.DEMO_PATH.read_bytes())
            transcript = engine.DEMO_TRANSCRIPT
        elif job.get('voice') == 'custom':
            import base64
            for attempt in range(7):
                try:
                    raw = callback('reference')['wav']
                    break
                except RuntimeError as exc:
                    if 'HTTP 404' not in str(exc) or attempt == 6:
                        raise
                    time.sleep(10)
            ref = engine.validate_reference(base64.b64decode(raw, validate=True))
        else:
            ref = engine.validate_reference(Path('voice_engine/voice_samples/indicf5_voice_reference.wav').read_bytes())
        rev = engine.MODEL_REVISION
        stage = 'starting Modal'
        with engine.app.run():
            stage = 'preparing cached models'
            before = time.monotonic()
            models = engine.prepare_models.remote(rev, os.environ['HF_TOKEN'].strip())
            print(f'Model preflight: {time.monotonic()-before:.2f}s')
            stage = 'generating speech'
            callback('generating')
            started = time.monotonic()
            try:
                audio, metrics, _ = engine.synthesize.remote(
                    job['text'], ref, transcript, rev, *models, job['speed'],
                    cache_personal=job.get('voice') == 'personal',
                    mixed_precision=bool(job.get('test_id')))
                print('Voice timing:', json.dumps(metrics))
            finally:
                gpu = round(time.monotonic() - started, 2)
        stage = 'finishing audio'
        callback('finishing', {'gpu': gpu})
        with tempfile.TemporaryDirectory() as tmp:
            raw, final = Path(tmp)/'raw.wav', Path(tmp)/'speech.wav'
            raw.write_bytes(audio)
            finish(raw, final)
            with wave.open(str(final)) as w:
                if job.get('test_id'):
                    import audioop
                    if w.getparams()[:3] != (1, 2, 24000):
                        raise ValueError('Expected mono PCM16 at 24 kHz')
                    samples = w.readframes(w.getnframes())
                    if audioop.rms(samples, 2) < 25 or audioop.max(samples, 2) >= 32767:
                        raise ValueError('Silent or clipped output')
                    print('Voice regression passed: PCM format, level and clipping')
                if w.getnframes() < 2400:
                    raise ValueError('Too short')
            stage = 'saving audio'
            callback('upload', final.read_bytes())
    except Exception as exc:
        print(type(exc).__name__, [(Path(f.filename).name, f.name, f.lineno) for f in traceback.extract_tb(exc.__traceback__)[-8:]])
        callback('failed', {'error': stage, 'gpu': gpu})
        raise RuntimeError('Studio failed while ' + stage) from None


if __name__ == '__main__':
    execute()
