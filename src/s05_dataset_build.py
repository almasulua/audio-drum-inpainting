import os
import json
import numpy as np

from src.audio_io import load_stems
from src.stft_utils import stft_complex, mag_phase
from src.masking import make_time_mask

# ================================
# PARAMETRELER
# ================================
SR = 44100
N_FFT = 2048
HOP = 512

PATCH_SEC = 2.0
MASK_MIN_SEC = 0.5
MASK_MAX_SEC = 1.0

MAX_PATCHES = 3000


def sec_to_frames(sec):
    return int(round(sec * SR / HOP))


def main():
    stems, sr = load_stems("data/stems")

    # -----------------------------
    # 1) COMPLEX STFT
    # -----------------------------
    stfts = {}
    mags = {}
    phases = {}

    for k in stems:
        X = stft_complex(stems[k], N_FFT, HOP)
        mag, phase = mag_phase(X)
        stfts[k] = X
        mags[k] = mag
        phases[k] = phase

    n_frames = mags["drums"].shape[1]
    patch_frames = sec_to_frames(PATCH_SEC)

    X_inputs = []
    Y_targets = []
    drums_phase = []

    starts = np.arange(0, n_frames - patch_frames)
    np.random.shuffle(starts)

    # -----------------------------
    # 2) PATCH TOPLAMA
    # -----------------------------
    meta_debug = []

    for start in starts:
        if len(X_inputs) >= MAX_PATCHES:
            break

        end = start + patch_frames
        drum_mag = mags["drums"][:, start:end]
        drum_patch = drum_mag

        # Enerji kontrolleri
        rms = np.sqrt(np.mean(drum_patch ** 2))
        hf_band = drum_patch[int(0.7 * drum_patch.shape[0]):, :]
        hf_energy = np.mean(hf_band)

        if rms < 1e-3 or hf_energy < 1e-4:
            continue

        # Frame bazında enerji
        frame_energy = np.mean(drum_patch ** 2, axis=0)
        valid_frames = np.where(frame_energy > np.percentile(frame_energy, 60))[0]

        if len(valid_frames) < 10:
            continue

        N_MASKS_PER_PATCH = 2

        for _ in range(N_MASKS_PER_PATCH):
            mask_len = sec_to_frames(
                np.random.uniform(MASK_MIN_SEC, MASK_MAX_SEC)
            )

            candidates = valid_frames[valid_frames < patch_frames - mask_len]
            if len(candidates) == 0:
                continue

            mask_start = np.random.choice(candidates)
            mask = make_time_mask(patch_frames, mask_start, mask_len)

            drum_mag_masked = drum_mag.copy()
            drum_mag_masked[:, mask > 0.5] = 0.0

            inp = np.stack([
                drum_mag_masked,
                mags["bass"][:, start:end],
                mags["other"][:, start:end],
                mags["vocals"][:, start:end],
                np.tile(mask, (drum_mag.shape[0], 1))
            ])

            X_inputs.append(inp.astype(np.float32))
            Y_targets.append(drum_mag[None, :, :].astype(np.float32))
            drums_phase.append(phases["drums"][:, start:end].astype(np.float32))

            meta_debug.append({
                "start_frame": int(start),
                "mask_start": int(mask_start),
                "mask_len": int(mask_len)
            })


    # -----------------------------
    # 3) KAYDET
    # -----------------------------
    os.makedirs("data/dataset", exist_ok=True)

    np.save("data/dataset/X_inputs.npy", np.array(X_inputs))
    np.save("data/dataset/Y_targets.npy", np.array(Y_targets))
    np.save("data/dataset/drums_phase.npy", np.array(drums_phase))

    with open("data/dataset/meta.json", "w") as f:
        json.dump({
            "sr": SR,
            "n_fft": N_FFT,
            "hop": HOP,
            "patch_sec": PATCH_SEC,
            "mask_min_sec": MASK_MIN_SEC,
            "mask_max_sec": MASK_MAX_SEC,
            "note": "Masks are applied only on drum-active regions"
        }, f, indent=2)

    with open("data/dataset/debug_meta.json", "w") as f:
        json.dump(meta_debug, f, indent=2)

    print("DATASET READY (phase-aware)")
    print("X:", np.array(X_inputs).shape)
    print("Y:", np.array(Y_targets).shape)
    print("Phase:", np.array(drums_phase).shape)


if __name__ == "__main__":
    main()
