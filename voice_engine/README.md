# Webline Voice Engine (planned)

Shared voice cloning and text-to-speech infrastructure for TechWestNews, Uncoded, and other authorized applications. This folder is an initial design scaffold, not a deployed service.

## Architecture
- GitHub Actions standard CPU runners: script preparation, mixed-script Hindi/English normalization, chunking, job orchestration, audio merging, FFmpeg normalization, subtitle alignment, and delivery.
- External on-demand GPU: only model inference and unavoidable local host CPU/RAM, model loading and necessary preprocessing. Remote GPU is accessed via API; it is not attached to the GitHub runner.
- Start with IndicF5 (reference audio and matching transcript) and benchmark Chatterbox Multilingual for code-switching and voice similarity. Do not silently fall back to a different voice.
- Keep model weights in provider cache or an immutable container; use private object storage for authorized voice references and generated audio.
- Future authenticated Cloudflare REST API/MCP gateway and web dashboard; asynchronous job IDs, status and downloads. Multiple clients share the same service.
- GPU workers should scale to zero or be explicitly terminated after each job, including failure paths. Limit concurrency and runtime, retry safely, record costs, and preserve output before releasing compute.
- Existing daily news workflow remains unchanged until a voice quality and cost benchmark is approved.

## Security and operations
This repository is public. Never commit reference recordings, private transcripts, provider credentials, storage keys, or other personal material. Use GitHub Actions Secrets and private object storage with short-lived access. Prefer trusted GPU hosts for voice references. Verify hosted-runner acceptable-use rules and usage limits before expanding to general-purpose workloads. No paid resources are authorized by this design.

## Initial provider shortlist (2026-12-26)
- Vast.ai marketplace: https://vast.ai/ (variable offers; explicitly destroy/stop instances and account for retained storage).
- SaladCloud: https://salad.com/pricing/ (low-cost community compute; preemption, startup and privacy tradeoffs).
- Modal: https://modal.com/pricing (serverless scale-to-zero; CPU/RAM and storage charged separately).
- RunPod Serverless: https://www.runpod.io/pricing (flex workers, zero minimum workers).
Provider pricing changes; verify at deployment. No provider selected.

## Next steps
1. Select a provider and configure credentials securely.
2. Record a consented clean reference voice and exact transcript.
3. Implement a provider adapter and separate manually triggered benchmark workflow.
4. Benchmark pronunciation, speaker similarity, real-time factor, cold start and total billed cost.
5. Implement authenticated job API and integrate TechWestNews after validation.
