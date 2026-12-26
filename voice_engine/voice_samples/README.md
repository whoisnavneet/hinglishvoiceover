# Voice reference test folder

For a temporary, explicitly public test only, the optional file `indicf5_voice_reference.wav` can be placed here. This repository is public; a committed WAV and public Actions artifacts may be copied by anyone and remain in Git history even if later removed. Prefer a private repository for personal or production voice recordings.

The separate manual Personal Voice Test workflow reads this file, uses the existing Modal T4 model cache, and generates a short new narration. If no exact reference transcript is supplied, the engine uses its Whisper transcription fallback. Do not place credentials in this folder.
