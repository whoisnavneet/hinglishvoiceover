"""Manual IndicF5 inference benchmark; no persistent GPU service."""
import base64
import hashlib
import io
import json
import os
from pathlib import Path
import tempfile
import time
import urllib.request
import wave

import modal

MODEL = "ai4bharat/IndicF5"
SOURCE_COMMIT = "13f7c4d627cc10111aea8fe9c0039462cacacdc7"
DEMO_URL = (
    "https://raw.githubusercontent.com/ai4bharat/IndicF5/"
    + SOURCE_COMMIT + "/prompts/PAN_F_HAPPY_00001.wav"
)
DEMO_TRANSCRIPT = "ਭਹੰਪੀ ਵਿੱਚ ਸਮਾਰਕਾਂ ਦੇ ਭਵਨ ਨਿਰਮਾਣ ਕਲਾ ਦੇ ਵੇਰਵੇ ਗੁੰਝਲਦਾਰ ਅਤੇ ਹੈਰਾਨ ਕਰਨ ਵਾਲੇ ਹਨ, ਜੋ ਮੈਨੂੰ ਖੁਸ਼ ਕਰਦੇ  ਹਨ।"
TEST_TEXT = "नमस्ते! आज हम बात करेंगे Artificial Intelligence, Cybersecurity और Cloud Computing की। क्या AI Agents हमारे काम करने का तरीका बदल सकते हैं?"
CACHE = "/model-cache"

DEMO_PATH = Path("voice_engine/.demo_reference.wav")
DEMO_API_URL = (
    "https://api.github.com/repos/ai4bharat/IndicF5/contents/"
    "prompts/PAN_F_HAPPY_00001.wav?ref=" + SOURCE_COMMIT
)

def validate_reference(data: bytes) -> bytes:
    if not data or len(data) > 5_000_000:
        raise ValueError("Invalid example reference size")
    with wave.open(io.BytesIO(data), "rb") as wav:
        if wav.getnframes() <= 0 or wav.getframerate() <= 0:
            raise ValueError("Empty reference WAV")
    return data

def prepare_demo_reference():
    """Download and validate on the GitHub CPU runner, before starting Modal."""
    if DEMO_PATH.exists():
        try:
            validate_reference(DEMO_PATH.read_bytes())
            return
        except (ValueError, EOFError, wave.Error):
            DEMO_PATH.unlink()
    for attempt in range(4):
        for url in (DEMO_URL, DEMO_API_URL):
            try:
                request = urllib.request.Request(url, headers={"User-Agent": "WeblineVoiceEngine/0.1"})
                with urllib.request.urlopen(request, timeout=30) as response:
                    if url == DEMO_API_URL:
                        payload = json.loads(response.read(8_000_001))
                        if payload.get("encoding") != "base64":
                            raise ValueError("Unexpected GitHub API encoding")
                        data = base64.b64decode(payload["content"])
                    else:
                        data = response.read(5_000_001)
                validate_reference(data)
                DEMO_PATH.write_bytes(data)
                print("Demo reference WAV verified on GitHub CPU runner.", flush=True)
                return
            except (OSError, ValueError, EOFError, wave.Error, KeyError) as exc:
                print(f"Demo download attempt {attempt + 1} ({url.split('/')[2]}): {type(exc).__name__}", flush=True)
        if attempt < 3:
            time.sleep(2 ** (attempt + 1))
    raise RuntimeError("Unable to obtain official demo WAV; no GPU inference started.")

app = modal.App("webline-indicf5-benchmark")
volume = modal.Volume.from_name("webline-indicf5-cache", create_if_missing=True)
image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("git", "ffmpeg", "libsndfile1")
    .pip_install(
        "torch==2.5.1", "torchaudio==2.5.1",
        "transformers==4.49.0", "numpy==1.26.4",
        "pyarrow==19.0.1", "datasets==3.3.2", "pandas==2.2.3",
        "git+https://github.com/ai4bharat/IndicF5.git@" + SOURCE_COMMIT,
    )
    .run_commands("python -c \"import numpy, pyarrow, pandas, datasets; from f5_tts.infer.utils_infer import load_model, load_vocoder; print('IndicF5 dependency import check passed')\"")
    .env({"HF_HOME": CACHE, "HF_HUB_DISABLE_TELEMETRY": "1"})
)

MODEL_REVISION = "fb652a96e508091045890dae5bb99fe511facbcf"
VOCODER = "charactr/vocos-mel-24khz"
ARCHITECTURE = dict(dim=1024, depth=22, heads=16, ff_mult=2, text_dim=512, conv_layers=4)

def load_components(model_dir, vocoder_dir, device):
    """Load the pinned IndicF5 architecture and actual checkpoint without AutoModel or torch.compile."""
    from f5_tts.model import DiT
    from f5_tts.infer.utils_infer import load_model, load_vocoder
    from safetensors import safe_open

    model = load_model(
        DiT, ARCHITECTURE, mel_spec_type="vocos",
        vocab_file=str(Path(model_dir) / "checkpoints/vocab.txt"), device=device,
    )
    vocoder = load_vocoder(vocoder_name="vocos", is_local=True, local_path=str(vocoder_dir), device=device)
    with safe_open(str(Path(model_dir) / "model.safetensors"), framework="pt", device="cpu") as checkpoint:
        keys = list(checkpoint.keys())
        for module, prefix, required in ((model, "ema_model.", True), (vocoder, "vocoder.", False)):
            expected = module.state_dict()
            mapped = {}
            for key in keys:
                if key.startswith(prefix):
                    name = key[len(prefix):]
                    if name.startswith("_orig_mod."):
                        name = name[len("_orig_mod."):]
                    if name in mapped:
                        raise RuntimeError(f"Duplicate checkpoint key: {prefix}{name}")
                    mapped[name] = key
            if not mapped and not required:
                print("Using verified upstream Vocos weights.", flush=True)
                continue
            # Historical mel buffers are recreated by torchaudio rather than learned.
            for name in ("mel_spec.mel_stft.mel_scale.fb", "mel_spec.mel_stft.spectrogram.window"):
                if name not in expected:
                    mapped.pop(name, None)
            missing = set(expected) - set(mapped)
            unexpected = set(mapped) - set(expected)
            if missing or unexpected:
                raise RuntimeError(f"{prefix} checkpoint mismatch: missing={sorted(missing)[:12]}, unexpected={sorted(unexpected)[:12]}")
            for name, tensor in expected.items():
                shape = tuple(checkpoint.get_slice(mapped[name]).get_shape())
                if shape != tuple(tensor.shape):
                    raise RuntimeError(f"{prefix}{name} shape mismatch: {shape} != {tuple(tensor.shape)}")
            module.load_state_dict({name: checkpoint.get_tensor(key) for name, key in mapped.items()}, strict=True)
            print(f"{prefix} verified and loaded: {len(mapped)} tensors", flush=True)
    return model.eval(), vocoder.eval()

def _snapshot(download, repo, paths, token=False, revision=None):
    """Prefer the existing volume, but repair incomplete snapshots from upstream."""
    for local in (True, False):
        try:
            directory = download(
                repo, revision=revision, token=token, cache_dir=CACHE + "/hub",
                allow_patterns=paths, local_files_only=local,
            )
            files = [Path(directory) / name for name in paths]
            if all(f.is_file() and f.stat().st_size > 0 for f in files):
                return directory, files
        except (OSError, ValueError):
            if not local:
                raise
    raise RuntimeError(f"Incomplete model cache: {repo}")


def _marker(files):
    # A change to the code revision, resolved snapshot, size or mtime requires
    # another full CPU preflight. GPU loading always validates every tensor.
    entries = []
    for f in files:
        stat = f.stat()
        entries.append((str(f.resolve()), stat.st_size, stat.st_mtime_ns))
    tag = json.dumps([SOURCE_COMMIT, MODEL_REVISION, ARCHITECTURE, entries])
    return Path(CACHE) / ("checked-v1-" + hashlib.sha256(tag.encode()).hexdigest())


@app.function(
    image=image, cpu=2, memory=8192,
    min_containers=0, max_containers=1, scaledown_window=5,
    timeout=600, startup_timeout=900, retries=0, volumes={CACHE: volume},
)
def prepare_models(revision: str, hf_token: str):
    """Check cached weights before GPU allocation, once per distinct snapshot."""
    from huggingface_hub import snapshot_download
    if revision != MODEL_REVISION:
        raise RuntimeError("Unreviewed model revision")
    model_dir, model_files = _snapshot(snapshot_download, MODEL,
        ["model.safetensors", "checkpoints/vocab.txt"], hf_token or False, revision)
    vocoder_dir, vocoder_files = _snapshot(snapshot_download, VOCODER,
        ["config.yaml", "pytorch_model.bin"])
    marker = _marker(model_files + vocoder_files)
    if not marker.is_file():
        load_components(model_dir, vocoder_dir, "cpu")
        marker.touch()
        volume.commit()
    return model_dir, vocoder_dir


def _save_transcript(path, text):
    """Only the built-in personal reference is eligible. Never cache a script."""
    try:
        with tempfile.NamedTemporaryFile(mode="w", dir=CACHE, encoding="utf-8", delete=False) as f:
            f.write(text)
        os.replace(f.name, path)
        volume.commit()
    except Exception as exc:
        # Failure to save this optional hint must not lose a completed generation.
        print("Reference cache write skipped:", type(exc).__name__)


def _read_transcript(path):
    try:
        value = path.read_text(encoding="utf-8").strip()
    except (OSError, UnicodeError):
        return ""
    return value if len(value) <= 2000 and any(c.isalnum() for c in value) else ""


def _encode(audio, sample_rate):
    import numpy as np
    import soundfile as sf
    import torch
    if sample_rate != 24000:
        raise RuntimeError(f"Unexpected sample rate: {sample_rate}")
    if isinstance(audio, torch.Tensor):
        audio = audio.detach().cpu().numpy()
    audio = np.asarray(audio)
    if audio.dtype == np.int16:
        audio = audio.astype(np.float32) / 32768.0
    audio = np.asarray(audio, dtype=np.float32).squeeze()
    if audio.ndim != 1 or not audio.size or not np.isfinite(audio).all():
        raise RuntimeError("Invalid audio output")
    if float(np.max(np.abs(audio))) < 1e-4:
        raise RuntimeError("Model returned silence")
    buffer = io.BytesIO()
    sf.write(buffer, audio, 24000, format="WAV", subtype="PCM_16")
    return buffer.getvalue(), audio.size


class _MixedSampler:
    """Allow T4 tensor cores in the sampler while leaving Vocos in FP32."""
    def __init__(self, model):
        self.model = model

    def sample(self, *args, **kwargs):
        import torch
        with torch.autocast(device_type="cuda", dtype=torch.float16):
            return self.model.sample(*args, **kwargs)


def _render_part(infer, path, transcript, part, model, vocoder, speed):
    audio, rate, _ = infer(path, transcript, part, model, vocoder,
                           mel_spec_type="vocos", device="cuda", speed=speed)
    return _encode(audio, rate)


@app.function(
    image=image, gpu="T4", cpu=2, memory=8192,
    min_containers=0, max_containers=1, scaledown_window=5,
    timeout=600, startup_timeout=900, retries=0,
    volumes={CACHE: volume},
)
def synthesize(text: str | list[str], reference: bytes, transcript: str, revision: str,
               model_dir: str, vocoder_dir: str, speed: float = 1.0,
               cache_personal: bool = False, mixed_precision: bool = False):
    """One GPU allocation, one model load and one reference pass per request."""
    import torch
    from f5_tts.infer.utils_infer import infer_process, preprocess_ref_audio_text

    single = isinstance(text, str)
    parts = [text] if single else text
    if not 1 <= len(parts) <= 7 or any(not t.strip() or len(t) > 500 for t in parts):
        raise ValueError("Invalid narration segments")
    if revision != MODEL_REVISION or not torch.cuda.is_available():
        raise RuntimeError("Expected pinned revision and CUDA")
    volume.reload()
    cache_file = None
    if cache_personal and not transcript:
        ref_id = hashlib.sha256(reference).hexdigest()
        cache_file = Path(CACHE) / f"personal-v1-{revision}-{ref_id}.txt"
        transcript = _read_transcript(cache_file)
    torch.manual_seed(42)
    started = time.monotonic()
    model, vocoder = load_components(model_dir, vocoder_dir, "cuda")
    torch.cuda.synchronize()
    loaded = time.monotonic()
    clips, frames = [], 0
    with tempfile.TemporaryDirectory() as tmp:
        reference_path = Path(tmp) / "reference.wav"
        reference_path.write_bytes(reference)
        prepared_path, prepared_text = preprocess_ref_audio_text(str(reference_path), transcript, device="cuda")
        try:
            if not any(ch.isalnum() for ch in prepared_text):
                raise RuntimeError("Empty reference transcription")
            prepared = time.monotonic()
            sampler = _MixedSampler(model) if mixed_precision else model
            with torch.inference_mode():
                for part in parts:
                    if sampler is not model:
                        rng = torch.cuda.get_rng_state()
                    try:
                        wav, count = _render_part(infer_process, prepared_path, prepared_text,
                                                  part, sampler, vocoder, speed)
                    except (RuntimeError, FloatingPointError) as exc:
                        if sampler is model or isinstance(exc, torch.cuda.OutOfMemoryError):
                            raise
                        # A dtype incompatibility, silence or nonfinite output must
                        # not silently corrupt an episode. Retry the part in FP32.
                        torch.cuda.set_rng_state(rng)
                        sampler = model
                        print("Retrying in FP32:", type(exc).__name__)
                        wav, count = _render_part(infer_process, prepared_path, prepared_text,
                                                  part, sampler, vocoder, speed)
                    clips.append(wav)
                    frames += count
        finally:
            if prepared_path != str(reference_path):
                Path(prepared_path).unlink(missing_ok=True)
    torch.cuda.synchronize()
    finished = time.monotonic()
    used = torch.cuda.max_memory_allocated()
    if used == 0:
        raise RuntimeError("No PyTorch GPU allocation recorded; refusing CPU-only result")
    if cache_file and not transcript:
        _save_transcript(cache_file, prepared_text)
    metrics = {
        "gpu": torch.cuda.get_device_name(0), "model_revision": revision,
        "speed": speed, "sample_rate": 24000, "audio_seconds": round(frames / 24000, 3),
        "load_seconds": round(loaded - started, 3),
        "inference_seconds": round(finished - loaded, 3),
        "reference_seconds": round(prepared - loaded, 3),
        "synthesis_seconds": round(finished - prepared, 3),
        "reference_reused": bool(transcript), "segments": len(parts),
        "mixed_precision": sampler is not model,
        "peak_allocated_vram_mib": round(used / 1048576, 1),
    }
    return (clips[0] if single else clips), metrics, prepared_text


@app.local_entrypoint()
def main(reference_path: str = "", reference_text: str = "", text: str = "", output_dir: str = "", speed: float = 1.0):
    """Run public demo by default, or a private voice test from a local WAV."""
    token = os.environ.get("HF_TOKEN", "").strip()
    revision = os.environ.get("INDICF5_REVISION", MODEL_REVISION)
    personal = bool(reference_path)
    if personal:
        source = Path(reference_path).expanduser().resolve()
        reference = validate_reference(source.read_bytes())
        with wave.open(io.BytesIO(reference), "rb") as wav:
            duration = wav.getnframes() / wav.getframerate()
        if not 3 <= duration <= 15:
            raise ValueError("Personal reference must be 3–15 seconds long")
        transcript = reference_text.strip()
        narration = text.strip() or "नमस्कार! आप देख रहे हैं TechWestNews। आज हम जानेंगे कि Artificial Intelligence किस तरह हमारे काम करने के तरीके को बदल रही है।"
        output = Path(output_dir).expanduser().resolve() if output_dir else source.parent / "voice_clone_output"
        filename = "myvoice_cloned.wav"
        print("Private reference selected. " + ("Using supplied transcript." if transcript else "Using IndicF5 automatic Whisper transcription."), flush=True)
    else:
        if not token:
            raise RuntimeError("HF_TOKEN required for public demo")
        reference = validate_reference(DEMO_PATH.read_bytes())
        transcript, narration = DEMO_TRANSCRIPT, TEST_TEXT
        output = Path("voice_engine/test_output")
        filename = "hinglish.wav"
    if not 0.85 <= speed <= 1.20:
        raise ValueError("Speed must be between 0.85 and 1.20")
    if len(narration) > 500:
        raise ValueError("Benchmark text is limited to 500 characters")
    model_dir, vocoder_dir = prepare_models.remote(revision, token)
    audio, metrics, prepared_text = synthesize.remote(narration, reference, transcript, revision, model_dir, vocoder_dir, speed)
    output.mkdir(parents=True, exist_ok=True)
    (output / filename).write_bytes(audio)
    metrics["reference"] = "Personal reference (private local output)" if personal else "Official IndicF5 example (not Navneet's voice)"
    (output / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    (output / "script.txt").write_text(narration, encoding="utf-8")
    if personal:
        (output / "reference_transcript.txt").write_text(prepared_text, encoding="utf-8")
        print(f"Private audio saved to {output / filename}", flush=True)
    print(json.dumps(metrics, indent=2))
