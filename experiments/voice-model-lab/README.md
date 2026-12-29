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
