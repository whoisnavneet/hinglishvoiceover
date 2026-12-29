# Voice model lab — isolated research branch

Created 2026-12-29. Main production retains the existing IndicF5 model and twn-presenter-v2 mastering profile. This branch is for evaluation only. No scheduled jobs, deployment, production workflow changes, or public audio generation are part of this initial setup.

## Candidate order

| Order | Model | Why | License / caveat |
|---|---|---|---|
| 1 | [OpenBMB VoxCPM2](https://github.com/OpenBMB/VoxCPM) / openbmb/VoxCPM2 | 2B, Hindi and English, reference-audio plus transcript clone, controllable pacing and expression, native 48 kHz | Apache-2.0; evaluate actual Hinglish, speaker likeness and inference cost |
| 2 | [VaaniTTS / VoxCPM2-Indic](https://github.com/tieincred/VoxCPM2-Indic) / TieIncred/VoxCPM2-Indic | Indic-specific fine-tune, Hindi and English, transcript-conditioned voice cloning | Maintainer states Apache-2.0; review provenance and model revision before running |
| 3 | [Chatterbox Multilingual V3](https://github.com/resemble-ai/chatterbox) + [Hindi language pack](https://huggingface.co/ResembleAI/Chatterbox-Multilingual-hi) | 500M, compact comparison; Hindi-specific assets; expressive zero-shot voice modeling | MIT; repository retired August 2026, no maintenance. Pin known-good source/weights and preserve built-in watermark |
| 4 | [MOSS-TTS Local Transformer v1.5](https://huggingface.co/OpenMOSS-Team/MOSS-TTS-Local-Transformer-v1.5) | 4B, Hindi and English, code-switching, explicit pause control, 48 kHz | Apache-2.0; higher GPU/memory budget; only after smaller tests |

## Controlled benchmark

Use only the owner's authorized existing private voice reference, accessed through the same approved private mechanism, with an exact reference transcript where supported. Never upload private reference samples, credentials or generated private WAVs to a public repository or hosted third-party demo. Record exact model and code revision, runtime and GPU type; inspect remote model code/dependencies before pinning. Separate GPU image and model-cache volume per experimental engine; reuse downloaded model weights rather than adding huge files to Git. Use the existing authorized Modal voice-only infrastructure only when a benchmark is explicitly requested; no automatic GPU run from this README or a branch push.

Compare baseline IndicF5 and each candidate on the same short, neutral original sample phrases:
1. "विंडोज़ इलेवन में स्टोरेज सेंस ऑन करने से टेम्परेरी फ़ाइल्स साफ़ हो सकती हैं।"
2. "आज की टेक न्यूज़ में Microsoft Intune, AI और cybersecurity के तीन नए अपडेट हैं।"
3. "पच्चीस हज़ार रुपये, तीन दशमलव पाँच प्रतिशत और सत्ताईस दिसंबर।"

Use a language-appropriate text variant for each model, with the same intended words and numbers. Evaluate before and after common mastering, not model-specific volume boosts. Measure speaker likeness (objective embedding signal plus owner A/B listening), accurate names/numbers/code-switching, clear confident delivery, natural pause length, no repeated/omitted text, runtime, GPU peak memory and cost. Keep final audio target -12.5 LUFS, -1.5 dBTP target, -1.0 dBTP maximum; preserve intelligibility and exact timing. Use one short candidate batch first, stop on failure and inspect instead of repeated paid retries. A better model must clearly beat the baseline based on the owner's listening and technical results before any separate production-change decision.

No benchmark results yet. Main is intentionally unchanged.

## Resource optimization (isolated branch only)

The existing workflow `Voice Studio development tests` is still the production
entry point on main. On this branch, dispatch it manually with `job_id` set to:

- `lab-cpu`: dependency-free cache/quality unit tests, no Modal call.
- `lab-vox-oct10-plan`: cheap private reference/cache preflight, no T4 or model downloads.
- `lab-vox-oct10`: one VoxCPM2 segment, one model load and one reference encoding.
- `lab-vox-oct10-full`: three segments; reuses the first completed segment.
- `lab-indic-oct10`: three baseline segments, only after exact transcript is verified.

### Design and safeguards

- GitHub checkout is shallow; CPU tests use Python stdlib. Only actual lab
  inference/plan modes set up Python 3.11 and restore the exact installed Modal
  SDK environment, keyed by runner OS, arch, Python patch version and the client
  dependencies file. Report exact hits; install only on a miss. No private
  references, model weights or output audio in GitHub caches or artifacts.
- Modal preflight uses a tiny CPU-only app. Each segment is keyed by engine
  revision, output-affecting config, reference bytes, transcript (when applicable),
  exact text and seed. A completion manifest plus validated WAV hash is required.
  Complete segments survive an interrupted run. A full cache hit instantiates
  no GPU app and performs no model preparation. Only missing segments are
  synthesized; failed/corrupt segments remain eligible for a later manual retry.
- The production IndicF5 model volume and exact existing image are reused;
  its pinned dependency versions and inference parameters are preserved.
  VoxCPM2 uses its own public model volume. The pinned upstream source
  `300e4260b509066151d623dc9c0aa922cf82232b` and model
  `7936080b41163874f38610f46f438e2c0757f9fd` are loaded from a checked CPU
  snapshot. Model assets are never downloaded on a GPU container. Torch
  compilation, denoiser, training and retries are disabled for the first
  short reference-only comparison; reference conditioning is built once and reused.
  T4 uses a local FP16 config overlay without mutating cached model weights.
  FP16 is experimental; compare pronunciation and quality before standardizing.
- One T4, no warm container, minimum scale-down 2s, one invocation per batch,
  finite timeouts, zero retries. GPU only handles inference/encoding and
  committing completed WAVs. No background GPU service. Do not lower quality
  steps or memory automatically; actual measurements should inform tuning.
- Raw audio quality checks validate decoded PCM, sample rate, duration, peak,
  active speech fraction, corruption and silence. The Vox raw output stays
  native 48 kHz; the baseline stays 24 kHz. For a listening comparison,
  resample to common 24 kHz/PCM16 and pass both through the existing
  `presenter_post.finish(..., energetic=True)` on CPU. Raw clips are preserved
  so processing cannot conceal synthesis defects. Review exact terms, numbers,
  pauses and voice likeness separately.
- Use the private Modal volume `webline-voice-lab-private-v1`;
  put an authorized mono PCM16 WAV (3–15 s) at `references/oct10.wav`.
  Supply `references/oct10.txt` only after exact transcription is established;
  VoxCPM2 reference-only mode does not require a transcript. Never put a personal
  reference or its results in a public GitHub branch, public Actions artifact,
  public demo or public logs. Private output manifests stay under `batches/`;
  use their keys to locate each corresponding `results/<key>/audio.wav`.
  An absent private reference fails before model preparation or GPU allocation.

### Measurement

GitHub summary and 7-day metrics-only artifact contain measured runner process
wall/CPU/RSS, dependency cache status, Modal plan and preparation duration, generated
and reused segments, GPU body versus remote wall time, peak Torch allocated and
reserved memory, sampled nvidia-smi utilization/VRAM, host RSS, synthesis RTF,
and estimated body-only cost using [Modal public pricing](https://modal.com/pricing)
as of 2026-12-29. Actual billed amounts must come from Modal usage and GitHub
job receipts; estimates exclude cold starts, idle, storage, resource burst,
and credits (never claim an estimate is invoice data).

The current production baseline from the previous Windows test was 68.851 s
raw audio, 213.57 s inference, 3.579 s model load, 1485.2 MiB peak allocated
on T4 at speed 1.08. It is not an identical script comparison; the upcoming
controlled sample uses the speed 1.15 profile. No actual VoxCPM2 GPU
performance or voice-likeness result has been established yet.

Local CPU verification: 5 cache tests passed, including exact repeat,
partial miss, content change, corrupted/truncated output, and missing
manifest. No GPU required. Live Modal measurements are pending the private
reference being staged and a successful manual run.


### Private transfer and retrieval using GitHub runner only

Run `lab-key` to generate a one-time RSA public key on a CPU Modal function using the existing GitHub credentials. Encrypt the authorized, normalized reference locally with AES-256-GCM and wrap its symmetric key with RSA-OAEP. Upload only the sealed ciphertext as an unreferenced Git blob (never a commit or branch file). Dispatch `lab-vox-stage-KEYID-BLOB` to decrypt and validate in the private Modal volume, consume the one-time private key, and run the first segment. Subsequent requests use `lab-vox-oct10` and do not retransfer the source.

After a successful one-segment benchmark, a locally generated RSA public key can be submitted as an unreferenced blob with `lab-export-BLOB`; the CPU-only Modal export verifies the output checkpoint and returns only encrypted bytes to a short-lived Actions artifact. Decrypt on the private computer, never in a runner log. No raw audio, private keys, tokens or private transcript are published by the workflow. Retain the existing model cache and private output checkpoint. The artifact is ciphertext only, expires after one day.
