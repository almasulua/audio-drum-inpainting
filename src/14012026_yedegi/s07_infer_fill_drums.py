import numpy as np
import torch
import librosa
import soundfile as sf
from pathlib import Path

from src.model_unet import UNet
from src.stft_utils import stft_complex
from src.audio_io import load_wav_mono


# ============================
# CONFIG
# ============================
MODEL_PATH = "data/checkpoints/unet_drums_best.pt"
TEST_SONG_DIR = "data/custom/test/Duman_-_Her_Seyi_Yak"  # örnek
OUT_DIR = "data/demo_outputs"

SR = 44100
N_FFT = 2048
HOP = 512

MASK_START_SEC = 60.0    # davulu sileceğimiz başlangıç
MASK_DURATION_SEC = 8.0 # silinecek süre (saniye)


# ============================
def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("Using device:", device)

    Path(OUT_DIR).mkdir(parents=True, exist_ok=True)

    # ------------------------
    # Load trained model
    # ------------------------
    ckpt = torch.load(MODEL_PATH, map_location=device)
    max_val = ckpt["max_val"]

    model = UNet(in_ch=5, out_ch=1)
    model.load_state_dict(ckpt["model_state"])
    model.to(device)
    model.eval()

    print("Model loaded.")

    # ------------------------
    # Load stems
    # ------------------------
    drums, _ = load_wav_mono(Path(TEST_SONG_DIR) / "drums.wav", SR)
    bass, _ = load_wav_mono(Path(TEST_SONG_DIR) / "bass.wav", SR)
    vocals, _ = load_wav_mono(Path(TEST_SONG_DIR) / "vocals.wav", SR)
    other, _ = load_wav_mono(Path(TEST_SONG_DIR) / "other.wav", SR)

    # ------------------------
    # STFT (complex)
    # ------------------------
    D_drum = stft_complex(drums, N_FFT, HOP)
    D_bass = stft_complex(bass, N_FFT, HOP)
    D_voc = stft_complex(vocals, N_FFT, HOP)
    D_oth = stft_complex(other, N_FFT, HOP)

    mag_d = np.abs(D_drum)
    mag_b = np.abs(D_bass)
    mag_v = np.abs(D_voc)
    mag_o = np.abs(D_oth)

    phase_d = np.angle(D_drum)

    # ------------------------
    # Create mask
    # ------------------------
    start_frame = int(MASK_START_SEC * SR / HOP)
    mask_len = int(MASK_DURATION_SEC * SR / HOP)

    mask = np.zeros(mag_d.shape[1], dtype=np.float32)
    mask[start_frame:start_frame + mask_len] = 1.0

    mag_d_masked = mag_d.copy()
    mag_d_masked[:, mask > 0.5] = 0.0

    # ------------------------
    # Prepare model input
    # ------------------------
    X = np.stack([
        mag_b,
        mag_v,
        mag_o,
        mag_d_masked,
        np.tile(mask[None, :], (mag_d.shape[0], 1))
    ], axis=0)

    # log + scale (same as training!)
    X = np.log1p(X)
    X /= max_val

    X_t = torch.from_numpy(X[None]).float().to(device)

    # ------------------------
    # Inference
    # ------------------------
    with torch.no_grad():
        pred = model(X_t)[0, 0].cpu().numpy()

    # inverse scaling
    pred = np.expm1(pred * max_val)

    # ------------------------
    # Merge prediction into masked region
    # ------------------------
    mag_filled = mag_d.copy()
    mag_filled[:, mask > 0.5] = pred[:, mask > 0.5]

    # ------------------------
    # Reconstruct waveform (use original phase)
    # ------------------------
    D_filled = mag_filled * np.exp(1j * phase_d)
    drums_filled = librosa.istft(D_filled, hop_length=HOP)

    # ------------------------
    # Save outputs
    # ------------------------
    sf.write(Path(OUT_DIR) / "drums_original.wav", drums, SR)
    sf.write(Path(OUT_DIR) / "drums_masked.wav",
             librosa.istft(mag_d_masked * np.exp(1j * phase_d), hop_length=HOP), SR)
    sf.write(Path(OUT_DIR) / "drums_filled.wav", drums_filled, SR)

    print("Inference complete. Files saved to:", OUT_DIR)


if __name__ == "__main__":
    main()
