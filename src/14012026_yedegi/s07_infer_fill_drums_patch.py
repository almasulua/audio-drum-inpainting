import os
from pathlib import Path

import numpy as np
import torch
import librosa
import soundfile as sf
import matplotlib.pyplot as plt

from src.model_unet import UNet, UNetWithAttention
from src.stft_utils import stft_complex
from src.audio_io import load_wav_mono


# ============================
# CONFIG (edit these)
# ============================
MODEL_PATH = "data/checkpoints/unet_drums_best.pt"

# Demucs 4-stem folder: should contain drums.wav, bass.wav, vocals.wav, other.wav
TEST_SONG_DIR = "C:\\Users\\User\\Desktop\\audio_drum_inpainting\\data\\custom\\test\\Raspiska_-_Yapma_Nolursun"

OUT_DIR = "data/demo_outputs"

SR = 44100
N_FFT = 2048
HOP = 512

PATCH_FRAMES = 172   # MUST match training (PATCH_SEC -> frames)
STRIDE_FRAMES = 43   # 75% overlap usually improves quality

MASK_START_SEC = 60.0
MASK_DURATION_SEC = 2.0

# Output extras
SAVE_DEBUG_PLOTS = True
SAVE_CLIPS = True
CLIP_PAD_SEC = 4.0  # save clip [mask_start-pad, mask_end+pad]

# Phase strategy:
# - Using ORIGINAL drum phase is fast and often sounds cleaner than Griffin-Lim.
# - Griffin-Lim can reduce phase mismatch but may add "phasiness" if mag is blurry.
USE_GRIFFINLIM = True
GRIFFIN_ITERS = 64


# ============================
# Helpers
# ============================
def make_time_mask(T: int, start_frame: int, length: int) -> np.ndarray:
    """Return 1D mask over time frames (T,), 1=masked."""
    m = np.zeros(T, dtype=np.float32)
    s = max(0, int(start_frame))
    e = min(int(T), int(start_frame + length))
    if e > s:
        m[s:e] = 1.0
    return m


def slice_patch(A: np.ndarray, t0: int, L: int) -> np.ndarray:
    """
    Slice time patch from spectrogram-like array A with shape (F, T) or (T,).
    If patch exceeds bounds, right-pad with zeros.
    """
    if A.ndim == 1:
        T = A.shape[0]
        out = np.zeros((L,), dtype=A.dtype)
        t1 = min(T, t0 + L)
        out[: (t1 - t0)] = A[t0:t1]
        return out

    F, T = A.shape
    out = np.zeros((F, L), dtype=A.dtype)
    t1 = min(T, t0 + L)
    out[:, : (t1 - t0)] = A[:, t0:t1]
    return out


def merge_patch_ola(acc: np.ndarray, wsum: np.ndarray, patch: np.ndarray, t0: int):
    """
    Proper overlap-add with Hann window.

    acc, wsum: (F, T)
    patch:     (F, L)
    """
    F, L = patch.shape
    T = acc.shape[1]
    t1 = min(T, t0 + L)
    L_eff = t1 - t0
    if L_eff <= 0:
        return

    win = np.hanning(L).astype(np.float32)[None, :]  # (1, L)
    patch_w = patch[:, :L_eff] * win[:, :L_eff]
    acc[:, t0:t1] += patch_w
    wsum[:, t0:t1] += win[:, :L_eff]


def save_demo_clip(wav, sr, center_start, center_end, pad=4.0, out_path="demo.wav"):
    s = int(max(0, (center_start - pad) * sr))
    e = int(min(len(wav), (center_end + pad) * sr))
    clip = wav[s:e]
    sf.write(out_path, clip, sr)


def plot_spectrograms(orig, masked, filled, out_dir, tag, vmin_db=-80.0, vmax_db=0.0):
    os.makedirs(out_dir, exist_ok=True)

    def to_db(x):
        return 20 * np.log10(np.maximum(x, 1e-8))

    plt.figure(figsize=(15, 10))

    plt.subplot(4, 1, 1)
    plt.title("Original Drums (dB)")
    plt.imshow(to_db(orig), aspect="auto", origin="lower", vmin=vmin_db, vmax=vmax_db)

    plt.subplot(4, 1, 2)
    plt.title("Masked Drums (dB)")
    plt.imshow(to_db(masked), aspect="auto", origin="lower", vmin=vmin_db, vmax=vmax_db)

    plt.subplot(4, 1, 3)
    plt.title("Filled Drums (dB)")
    plt.imshow(to_db(filled), aspect="auto", origin="lower", vmin=vmin_db, vmax=vmax_db)

    plt.subplot(4, 1, 4)
    plt.title("Difference (Filled - Original)")
    plt.imshow(filled - orig, aspect="auto", origin="lower")

    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, f"spectrogram_{tag}.png"), dpi=140)
    plt.close()


def match_amplitude(pred_mag, ref_mag, mask_bool):
    """
    Modelin ürettiği (maskeli) bölgenin enerjisini, 
    orijinal (maskesiz) bölgenin enerjisiyle dengeler.
    """
    # 1. Referans Enerji (Maskelenmemiş, yaşayan kısımlar)
    # Eğer maske çok büyükse ve referans azsa, tüm şarkıya bakabiliriz.
    # Şimdilik maskelenmemiş alandaki ortalama enerjiyi alalım.
    ref_energy = np.mean(ref_mag[:, ~mask_bool]**2) + 1e-8
    
    # 2. Tahmin Edilen Enerji (Maskelenmiş kısımlar)
    pred_energy = np.mean(pred_mag[:, mask_bool]**2) + 1e-8
    
    # 3. Ölçekleme Katsayısı (RMS oranları)
    scale_factor = np.sqrt(ref_energy / pred_energy)
    
    # Güvenlik: Katsayıyı çılgın seviyelere çıkarmayalım (max 3 kat boost)
    scale_factor = np.clip(scale_factor, 0.5, 3.0)
    
    print(f"Applying Gain Boost: {scale_factor:.2f}x")
    
    # Sadece maskeli alana uygula
    pred_mag_adjusted = pred_mag.copy()
    pred_mag_adjusted[:, mask_bool] *= scale_factor
    
    return pred_mag_adjusted


# ============================
def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("Using device:", device)

    out_dir = Path(OUT_DIR)
    out_dir.mkdir(parents=True, exist_ok=True)

    # ------------------------
    # Load model checkpoint
    # ------------------------
    ckpt = torch.load(MODEL_PATH, map_location=device)

    # New normalization (log10 + standardize)
    mu = float(ckpt.get("mu", 0.0))
    sigma = float(ckpt.get("sigma", 1.0))
    eps = float(ckpt.get("eps", 1e-4))

    # Check channel order
    channel_order = ckpt.get("channel_order", ["drums_masked", "bass", "vocals", "other", "mask"])
    print(f"Model channel order: {channel_order}")


    # model = UNet(in_ch=5, out_ch=1)
    model = UNetWithAttention(in_ch=5, out_ch=1)

    model.load_state_dict(ckpt["model_state"])
    model.to(device)
    model.eval()

    print("Model loaded:", MODEL_PATH)
    print(f"Normalization in ckpt: mu={mu:.6f}, sigma={sigma:.6f}, eps={eps:g}")

    # ------------------------
    # Load stems (mono)
    # ------------------------
    song_dir = Path(TEST_SONG_DIR)
    drums, _ = load_wav_mono(song_dir / "drums.wav", SR)
    bass, _ = load_wav_mono(song_dir / "bass.wav", SR)
    vocals, _ = load_wav_mono(song_dir / "vocals.wav", SR)
    other, _ = load_wav_mono(song_dir / "other.wav", SR)

    # ------------------------
    # STFT complex for phase, magnitude for features
    # ------------------------
    D_d = stft_complex(drums, N_FFT, HOP)
    D_b = stft_complex(bass, N_FFT, HOP)
    D_v = stft_complex(vocals, N_FFT, HOP)
    D_o = stft_complex(other, N_FFT, HOP)

    mag_d = np.abs(D_d).astype(np.float32)
    mag_b = np.abs(D_b).astype(np.float32)
    mag_v = np.abs(D_v).astype(np.float32)
    mag_o = np.abs(D_o).astype(np.float32)
    phase_d = np.angle(D_d).astype(np.float32)

    F, T = mag_d.shape
    print(f"STFT shape: F={F}, T={T}")

    # ------------------------
    # Create time mask (frames)
    # ------------------------
    start_frame = int(MASK_START_SEC * SR / HOP)
    mask_len = int(MASK_DURATION_SEC * SR / HOP)
    mask_t = make_time_mask(T, start_frame, mask_len)  # (T,)

    masked_indices = np.where(mask_t > 0.5)[0]
    if len(masked_indices) == 0:
        print("Mask is empty. Nothing to fill.")
        return

    m_start = int(masked_indices[0])
    m_end = int(masked_indices[-1] + 1)
    print(f"Masked frames: [{m_start}, {m_end})")

    # Create masked drums magnitude for input feature
    mag_d_masked = mag_d.copy()
    mag_d_masked[:, mask_t > 0.5] = 0.0

    # ------------------------
    # Patch inference over a local region around the mask
    # ------------------------
    region_start = max(0, m_start - PATCH_FRAMES)
    region_end = min(T, m_end + PATCH_FRAMES)

    patch_starts = list(range(region_start, region_end - 1, STRIDE_FRAMES))
    print(f"Processing region: [{region_start}, {region_end}) with {len(patch_starts)} patches")

    acc = np.zeros_like(mag_d, dtype=np.float32)
    wsum = np.zeros_like(mag_d, dtype=np.float32)

    for t0 in patch_starts:
        # Slice magnitude patches (F, L)
        pdm = slice_patch(mag_d_masked, t0, PATCH_FRAMES)
        pb = slice_patch(mag_b, t0, PATCH_FRAMES)
        pv = slice_patch(mag_v, t0, PATCH_FRAMES)
        po = slice_patch(mag_o, t0, PATCH_FRAMES)

        pm = slice_patch(mask_t, t0, PATCH_FRAMES)  # (L,)
        pmF = np.tile(pm[None, :], (F, 1)).astype(np.float32)  # (F,L)

        # Build 4 mag channels in the SAME ORDER as training:
        # [drums_masked, bass, vocals, other] + mask
        X_mag = np.stack([pdm, pb, pv, po], axis=0).astype(np.float32)  # (4,F,L)
        X_mask = pmF[None, :, :]  # (1,F,L)

        # Normalize ONLY magnitude channels (mask must stay 0/1)
        X_mag_n = np.log10(eps + X_mag)
        X_mag_n = (X_mag_n - mu) / (sigma + 1e-8)

        X = np.concatenate([X_mag_n, X_mask], axis=0)  # (5,F,L)

        X_t = torch.from_numpy(X[None]).float().to(device)  # (1,5,F,L)

        with torch.no_grad():
            pred_n = model(X_t)[0, 0].cpu().numpy().astype(np.float32)  # (F,L) in normalized(log) domain

        # Invert normalization back to linear magnitude
        pred_mag = (10.0 ** (pred_n * sigma + mu)) - eps
        pred_mag = np.maximum(pred_mag, 0.0).astype(np.float32)

        # Compose output patch: keep original outside mask, use pred inside mask
        orig_patch = slice_patch(mag_d, t0, PATCH_FRAMES).astype(np.float32)
        mask_bool = (pmF > 0.5)
        out_patch = orig_patch.copy()
        out_patch[mask_bool] = pred_mag[mask_bool]

        merge_patch_ola(acc, wsum, out_patch, t0)

    # Normalize overlap-add result
    mag_filled = mag_d.copy()
    covered = (wsum > 0.0)
    mag_filled[covered] = acc[covered] / np.maximum(wsum[covered], 1e-8)

    # Safety: enforce outside mask identical
    mag_filled[:, mask_t <= 0.5] = mag_d[:, mask_t <= 0.5]

    # DÜZELTME : Genlik Dengeleme (Gain Matching)
    # Maskenin olduğu yerleri bul
    mask_boolean = (mask_t > 0.5)
    
    # Eğer maske tüm şarkıyı kapsamıyorsa dengeleme yap
    if np.any(~mask_boolean):
        print("Matching amplitude levels...")
        mag_filled = match_amplitude(mag_filled, mag_d, mask_boolean)
    
    # Güvenlik: Maske dışındaki her yeri kesinlikle orijinal ile değiştir (Tekrar)
    mag_filled[:, ~mask_boolean] = mag_d[:, ~mask_boolean]



    # ------------------------
    # Reconstruct audio
    # ------------------------
    D_masked = mag_d_masked * np.exp(1j * phase_d)
    drums_masked_wav = librosa.istft(D_masked, hop_length=HOP, win_length=N_FFT, window="hann")

    if USE_GRIFFINLIM:
        print(f"Reconstructing filled audio with Griffin-Lim (n_iter={GRIFFIN_ITERS})...")
        drums_filled_wav = librosa.griffinlim(
            mag_filled,
            n_iter=GRIFFIN_ITERS,
            hop_length=HOP,
            win_length=N_FFT,
            window="hann",
        )
    else:
        D_filled = mag_filled * np.exp(1j * phase_d)
        drums_filled_wav = librosa.istft(D_filled, hop_length=HOP, win_length=N_FFT, window="hann")


    # ------------------------
    # Save outputs (full)
    # ------------------------
    sf.write(out_dir / "drums_original.wav", drums, SR)
    sf.write(out_dir / "drums_masked.wav", drums_masked_wav, SR)
    sf.write(out_dir / "drums_filled.wav", drums_filled_wav, SR)

    print("Done. Outputs saved to:", str(out_dir))

    # ------------------------
    # Save clips around the filled region
    # ------------------------
    if SAVE_CLIPS:
        clips_dir = out_dir / "clips"
        clips_dir.mkdir(parents=True, exist_ok=True)

        mask_start_sec = MASK_START_SEC
        mask_end_sec = MASK_START_SEC + MASK_DURATION_SEC

        save_demo_clip(drums, SR, mask_start_sec, mask_end_sec, pad=CLIP_PAD_SEC,
                       out_path=str(clips_dir / "clip_original.wav"))
        save_demo_clip(drums_masked_wav, SR, mask_start_sec, mask_end_sec, pad=CLIP_PAD_SEC,
                       out_path=str(clips_dir / "clip_masked.wav"))
        save_demo_clip(drums_filled_wav, SR, mask_start_sec, mask_end_sec, pad=CLIP_PAD_SEC,
                       out_path=str(clips_dir / "clip_filled.wav"))

        print("Clip outputs saved to:", str(clips_dir))

    # ------------------------
    # Debug plots (full + region)
    # ------------------------
    if SAVE_DEBUG_PLOTS:
        plots_dir = out_dir / "plots"
        plots_dir.mkdir(parents=True, exist_ok=True)

        plot_spectrograms(mag_d, mag_d_masked, mag_filled, str(plots_dir), tag="full")

        # region plot
        rs = max(0, region_start - PATCH_FRAMES)
        re = min(T, region_end + PATCH_FRAMES)
        plot_spectrograms(
            mag_d[:, rs:re],
            mag_d_masked[:, rs:re],
            mag_filled[:, rs:re],
            str(plots_dir),
            tag=f"region_{rs}_{re}",
        )

        print("Spectrogram plots saved to:", str(plots_dir))


if __name__ == "__main__":
    main()
