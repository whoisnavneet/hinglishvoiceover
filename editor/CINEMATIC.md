# TechWestNews cinematic renderer v3.0 — release candidate

The existing `.github/workflows/techwestnews.yml` remains the voice generation, audio alignment, research/media validation and export pipeline. **Do not encode video inside GitHub Actions.** This renderer runs on an external workstation or authorized execution environment. Modal is an opt-in GPU worker for genuine Blender scenes only. No audio is submitted to the Blender worker. No credentials, font binaries, generated news footage or AI video are checked in.

## Install the external renderer

Use Python 3.11, FFmpeg/ffprobe, Chromium (or Playwright Chromium), Node/npm, and OS-installed Noto Sans Bold / Noto Sans Devanagari Bold. Ubuntu: `sudo apt install ffmpeg chromium-browser fontconfig fonts-noto-core` (use the distro's appropriate Chromium package). Install from the checkout or exported handoff:

```sh
python -m pip install -r editor/render-requirements.txt
npm install --ignore-scripts
python -m playwright install chromium
```

For local Blender CPU, additionally install `bpy==4.5.15` in Python 3.11. For Modal, authenticate the existing Modal account on the external host and set `TWN_ALLOW_MODAL_GPU=1` only when authorized to incur GPU charges. The GPU function uses L4, at most two workers, zero automatic Modal retries and a persistent content-addressed scene cache; local compositor retries failed encodes once. If GPU devices are unavailable the worker fails, never silently switches to CPU. Blender/GSAP integration is implemented but has **not yet been exercised end-to-end** in the offline test environment.

## Render from a verified handoff

Unzip `external-render-inputs-YYYY-MM-DD` into an isolated directory. Use its `production/`, `media/`, renderer source and package manifest (or use the same files from the checked-out dated news folder). For a repo checkout:

```sh
DAY=YYYY-MM-DD
python editor/broadcast.py "$DAY" "news/$DAY/production" "news/$DAY" --backend local --preview
# Inspect the resulting scene previews (or have the authorized editorial agent inspect them).
TWN_ALLOW_MODAL_GPU=1 python editor/broadcast.py "$DAY" "news/$DAY/production" "news/$DAY" --backend modal
```

For an extracted handoff use `production` and `--media media` instead of dated input paths. `--backend local` needs bpy on the external host; `--backend modal` needs Modal authentication. `--preview` renders/caches the required Blender shots and creates all text states and representative previews but does not create a master. Rendering is resumable from content-hashed scene MP4/JSON pairs in `render-cache/`. Re-running reuses successful clips whose inputs and encoded hashes match. Do not commit cache files. Strict mode rejects absent GSAP, missing/invalid sources, unapproved assets, low alignment confidence, missing Blender footage and unresolved storyboard categories. `--backend review --review-art DIRECTORY` is a deliberately non-publication diagnostic mode; it accepts explicitly labelled still illustrations named by category. It always exports `TechWestNews-review-...mp4`, never a final master.

## Editorial contract

The approved narration, voice script, ASR, word-level timestamps and `render-handoff.json` are immutable inputs. Planning uses display/spoken mapping and actual word starts, not guessed timings. The original audio is never regenerated. Future editorial research can optionally add `visual_plan` to each narration segment **before audio is generated**, e.g. `{"category":"ai_security","beats":[{"word_index":0,"composition":0,"transition":"match","intent":"Establish the verified technology"},{"word_index":6,"composition":1,"transition":"light","intent":"Focus on the next spoken phrase"}]}`. Word indices reference the existing display mapping. The planner validates these indices and derives the timings from alignment; intents cannot insert new caption words or numeric values. Supported categories: phone, space, security, ai_security, telecom, ai, chip, cloud, data, studio. Without explicit plans the current category/word-boundary planner is deterministic and heuristic, not a general semantic model. It flags unsupported contextual scenes. Editorial research is responsible for actual source verification, licensing, and shot choice. Approved media manifest entries are checked against verified hashes. Wikimedia static media remains supported; reviewed official hosts can be specified in `approved_asset_hosts` with per-asset `license_reviewed:true` and `permission_basis`. Footage must be genuine, explicitly reviewed and long enough for the approved clip; it is never invented, looped or sped up to fill time. Screenshots and brand logos are editorial assets, not evidence of an event. All concept renders are labelled as reconstructions.

## Quality and export

Chromium measures every distinct caption/highlight and heading state; captions retain approved mixed-script spelling and fit within two lines and social safe margins. GSAP uses deterministic paused timelines. FFmpeg exports scene segments at 1080x1920, 30 CFR, H.264 High, CRF16/slow, then concatenates and encodes the voice-preserving original electronic score (ducked) with AAC 320k/48k. Master metadata is explicitly limited-range Rec.709 and fast-start. The exact original narration duration is retained to the nearest video frame. No arbitrary size cap on master quality. `quality-validation.json` records stream/frame counts, timestamp cadence, full black/freeze/decode scan, source hashes and three decoded-audio correlation/offset checks. Layout and mechanical checks do not prove factual truth, rights, pronunciation accuracy beyond source alignment, or visual taste. The engine cannot publish an offline review file. Keep the exact original voice PCM alongside the mixed master.

Outputs in the dated folder: `TechWestNews-final-YYYY-MM-DD.mp4` (strict mode only), storyboard.json, asset-attribution.json, layout-qc.json, render-log.json, quality-validation.json and scene previews. A master larger than Telegram's current upload allowance needs a separate approved delivery derivative, not degrading or overwriting the master. Delivery and Dot approval are separate operations; no silent upload, no publication without authenticated approval. Dec 28 local validation is recorded as review-only (Blender and GSAP unavailable), not as an approved production run.
