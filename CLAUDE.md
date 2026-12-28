# TechWestNews Reel Guide

## Inputs (`news/<YYYY-MM-DD>/` or `news/<YYYY-MM-DD>-<topic>/`)
- `script.txt` — Hinglish script + `AUDIO_URL`
- `audio.wav` — 24 kHz male voiceover
- `captions.srt` — 3–5 word caption chunks
- `sources.txt` — RSS headlines, URLs, summaries (for fact-checking)

## Assets
- **Logos (`assets/logo/`):** `twn-transparent-logo.png` (white text + blue "West", transparent bg) is **required** on dark headers & follow end-screen. Never use plain "TechWestNews" text. (`twn-horizontal-logo.png` for light cards; `favicon-twn.png` icon; `twn-yt-banner.png` banner.)
- **Fonts:** runner-installed `Noto Sans Devanagari Bold` (Hindi) and `Noto Sans Bold` (English), from `fonts-noto-core`; no font binaries tracked.

## Video Spec (`1080x1920`, 30fps MP4)
- Reuse our established Reel template (blue theme `#060D1F`–`#0B1836` bg, `#0066FF`–`#00A8FF` accents, captions, India map, follow screen).
- Clean `audio.wav` (trim long pauses / `"aa"` glitches), sync `captions.srt`, add subtle tech background music (~10–15% under voice).
- Generate fresh visuals for that day's stories and output **YouTube Shorts Title, Description, Hashtags & Tags**.

## Fact-Check Option
If asked to `fact-check` (or verify), cross-check `script.txt` claims/numbers against `sources.txt` and flag any mismatch before rendering.
