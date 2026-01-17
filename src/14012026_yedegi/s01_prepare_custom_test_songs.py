import re
import shutil
import unicodedata
from pathlib import Path

from src.demucs_utils import run_demucs


def safe_name(name: str) -> str:
    name = unicodedata.normalize("NFKD", name)
    name = name.encode("ascii", "ignore").decode("ascii")
    name = name.replace(" ", "_")
    name = re.sub(r"[^a-zA-Z0-9_\-]", "", name)
    return name.strip("_")


def prepare_custom_song(song_path: Path, out_root: Path):
    song_name = safe_name(song_path.stem)
    final_dir = out_root / song_name

    if final_dir.exists():
        print(f"[SKIP] {song_name}")
        return

    print(f"[PROCESS] {song_name}")

    tmp = out_root / "_tmp_demucs"
    tmp.mkdir(parents=True, exist_ok=True)

    run_demucs(song_path, tmp)

    demucs_dir = tmp / "htdemucs" / song_path.stem
    if not demucs_dir.exists():
        raise RuntimeError("Demucs failed")

    final_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy(song_path, final_dir / "mixture.wav")

    for stem in ["drums", "bass", "vocals", "other"]:
        shutil.copy(demucs_dir / f"{stem}.wav", final_dir / f"{stem}.wav")

    shutil.rmtree(demucs_dir)
    print(f"[DONE] {song_name}")


def main():
    SONGS_DIR = Path("data/songs")
    OUT_DIR = Path("data/custom/test")

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    audio_files = list(SONGS_DIR.glob("*.mp3")) + list(SONGS_DIR.glob("*.wav"))
    print(f"Found {len(audio_files)} custom test songs")

    for song in audio_files:
        prepare_custom_song(song, OUT_DIR)

    shutil.rmtree(OUT_DIR / "_tmp_demucs", ignore_errors=True)
    print("\nCUSTOM TEST SONGS READY")


if __name__ == "__main__":
    main()
