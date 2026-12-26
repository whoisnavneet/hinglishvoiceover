"""One-shot GPU smoke test; no model or personal voice data is used."""
import subprocess
import modal

app = modal.App("webline-voice-gpu-check")
image = modal.Image.debian_slim(python_version="3.11")


@app.function(
    image=image,
    gpu="T4",
    cpu=0.5,
    memory=512,
    min_containers=0,
    max_containers=1,
    scaledown_window=5,
    timeout=60,
    startup_timeout=180,
    retries=0,
)
def inspect_gpu() -> str:
    result = subprocess.run(
        [
            "nvidia-smi",
            "--query-gpu=name,memory.total,driver_version",
            "--format=csv,noheader",
        ],
        check=True,
        capture_output=True,
        text=True,
        timeout=15,
    )
    if not result.stdout.strip():
        raise RuntimeError("No NVIDIA GPU detected")
    return result.stdout.strip()


@app.local_entrypoint()
def main():
    print("GPU smoke test:", inspect_gpu.remote())
    print("GPU connectivity verified; ephemeral app will now exit.")
