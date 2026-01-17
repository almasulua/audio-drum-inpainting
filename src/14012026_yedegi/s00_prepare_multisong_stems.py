from pathlib import Path
import shutil
from src.demucs_utils import run_demucs


def main():
    RAW_DIR = Path("data/musdb18/train_audio")
    OUT_DIR = Path("data/musdb18/train")

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    for audio in RAW_DIR.glob("*.wav"):
        name = audio.stem
        out = OUT_DIR / name
        if out.exists():
            continue

        tmp = OUT_DIR / "_tmp_demucs"
        tmp.mkdir(exist_ok=True)

        run_demucs(audio, tmp)

        src = tmp / "htdemucs" / name
        out.mkdir()

        shutil.copy(audio, out / "mixture.wav")
        for s in ["drums", "bass", "vocals", "other"]:
            shutil.copy(src / f"{s}.wav", out / f"{s}.wav")

        shutil.rmtree(src)
        print(f"[DONE] {name}")

    shutil.rmtree(OUT_DIR / "_tmp_demucs", ignore_errors=True)


if __name__ == "__main__":
    main()
