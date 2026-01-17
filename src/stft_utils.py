import numpy as np
import librosa

def stft_complex(x, n_fft=2048, hop_length=512):
    """
    Compute complex STFT
    """
    return librosa.stft(
        x,
        n_fft=n_fft,
        hop_length=hop_length,
        window="hann",
        center=True
    )

def mag_phase(X):
    """
    Split complex STFT into magnitude and phase
    """
    mag = np.abs(X).astype(np.float32)
    phase = np.angle(X).astype(np.float32)
    return mag, phase


def stft_mag(x, n_fft=2048, hop_length=512):
    """
    Convenience wrapper:
    Returns magnitude spectrogram only.

    This keeps backward compatibility with
    dataset builders that expect stft_mag().
    """
    X = stft_complex(x, n_fft=n_fft, hop_length=hop_length)
    mag = np.abs(X).astype(np.float32)
    return mag
