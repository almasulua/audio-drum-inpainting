import random
import re
import shutil
import unicodedata
from pathlib import Path

from src.demucs_utils import run_demucs


# -------------------------------
# Yardımcı
# -------------------------------
def safe_name(name: str) -> str:
    name = unicodedata.normalize("NFKD", name)
    name = name.encode("ascii", "ignore").decode("ascii")
    name = name.replace(" ", "_")
    name = re.sub(r"[^a-zA-Z0-9_\-]", "", name)
    return name.strip("_")


# -------------------------------
# Tek şarkıyı hazırla
# -------------------------------
def prepare_song(song_path: Path, out_root: Path):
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


# -------------------------------
# Ana
# -------------------------------
def main():
    SONGS_DIR = Path("data/songs")
    CUSTOM_DIR = Path("data/custom")

    TRAIN_DIR = CUSTOM_DIR / "train"
    TEST_DIR = CUSTOM_DIR / "test"

    TRAIN_DIR.mkdir(parents=True, exist_ok=True)
    TEST_DIR.mkdir(parents=True, exist_ok=True)

    songs = list(SONGS_DIR.glob("*.mp3")) + list(SONGS_DIR.glob("*.wav"))
    if len(songs) == 0:
        print("No songs found in data/songs")
        return

    random.seed(42)
    random.shuffle(songs)

    split_idx = int(0.8 * len(songs))
    train_songs = songs[:split_idx]
    test_songs = songs[split_idx:]

    print(f"Total songs : {len(songs)}")
    print(f"Train songs : {len(train_songs)}")
    print(f"Test songs  : {len(test_songs)}")

    print("\n--- Preparing TRAIN songs ---")
    for s in train_songs:
        prepare_song(s, TRAIN_DIR)

    print("\n--- Preparing TEST songs ---")
    for s in test_songs:
        prepare_song(s, TEST_DIR)

    shutil.rmtree(TRAIN_DIR / "_tmp_demucs", ignore_errors=True)
    shutil.rmtree(TEST_DIR / "_tmp_demucs", ignore_errors=True)

    print("\nCUSTOM TRAIN / TEST DATA READY")


if __name__ == "__main__":
    main()
