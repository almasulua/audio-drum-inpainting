import subprocess
from pathlib import Path

def run_demucs(input_audio: Path, out_dir: Path, device="cuda"):
    """
    Run Demucs stem separation.
    Produces: drums, bass, vocals, other
    """
    cmd = [
        "demucs",
        "-n", "htdemucs",
        "-d", device,
        "-o", str(out_dir),
        str(input_audio)
    ]
    subprocess.run(cmd, check=True)
