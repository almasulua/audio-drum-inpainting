import os
import numpy as np
import soundfile as sf
import librosa

STEM_NAMES = ["vocals", "drums", "bass", "piano", "other"]

def load_wav_mono(path, target_sr=44100):
    """
    Load wav file, convert to mono, resample if needed
    """
    x, sr = sf.read(path, dtype="float32")
    if x.ndim == 2:
        x = np.mean(x, axis=1)

    if sr != target_sr:
        x = librosa.resample(y=x, orig_sr=sr, target_sr=target_sr)
        sr = target_sr

    return np.clip(x, -1.0, 1.0), sr

def load_stems(stems_dir):
    """
    Load all 5 stems and trim to shortest length
    """
    stems = {}
    lengths = []

    for name in STEM_NAMES:
        path = os.path.join(stems_dir, f"{name}.wav")
        if not os.path.exists(path):
            raise FileNotFoundError(f"Missing stem: {path}")

        x, sr = load_wav_mono(path)
        stems[name] = x
        lengths.append(len(x))

    n = min(lengths)
    for k in stems:
        stems[k] = stems[k][:n]

    return stems, sr
