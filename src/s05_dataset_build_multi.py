import os
import json
import random
import shutil
from pathlib import Path

import numpy as np

from src.audio_io import load_wav_mono
from src.stft_utils import mag_phase, stft_complex
from src.masking import make_time_mask


# =========================================================
# CONFIG
# =========================================================
SR = 44100
N_FFT = 2048
HOP = 512

# Patch ~4.0s -> frames = round(sec*SR/HOP) ≈ 344
# PATCH_SEC = 4.0
PATCH_SEC = 4.0
PATCH_FRAMES = int(round(PATCH_SEC * SR / HOP))  # ~344 frames
F_TARGET = 1024  # Model compatibility


# !!! KRİTİK: mask süresi patch'ten kısa olmalı !!!
# Davul transientleri için ideal: 0.15–0.60s
MASK_MIN_SEC = 0.2
MASK_MAX_SEC = 2.00

# Veri miktarı
PATCHES_PER_SONG = 20          # her şarkıdan kaç farklı patch
MASKS_PER_PATCH = 2            # her patch için kaç farklı maske varyasyonu
MAX_TOTAL_PATCHES = 50000      # güvenlik limiti (RAM için)

# Drum-aktif patch filtresi
RMS_THR = 5e-04                # patch RMS çok küçükse at - 1e-03 ten düşürdüm
HF_THR = 5e-06                 # yüksek frekans bandı enerjisi çok küçükse at - 1e-05 ten düşürdüm
HF_BAND_START = 0.60           # üst %30 bandı "HF" - 0.7 den düşürdüm

# Mask start seçimi: enerji ağırlıklı
ENERGY_PERCENTILE = 65         # frame_energy > percentile ise aday - 70ten düşürdüm

# ==============================
# HF transient odaklı mask_start
# ==============================
MASK_PICK_MODE = "mix"   # "full_energy" | "hf_energy" | "hf_flux" | "mix"
HF_PICK_PERCENTILE = 80      # adayları üst yüzde kaçtan seçelim (HF için daha agresif)
HF_FLUX_GAMMA = 1.0          # flux'u güçlendirme (1.0 normal, 1.5 daha agresif)
MASK_PICK_MIX_P = 0.8        # mode="mix" ise mask'lerin %80'i HF, %20'si full_energy
WEIGHTED_PICK = True         # adaylar içinden skor ağırlıklı seçim
WEIGHT_EPS = 1e-8

# Mask smoothing (mask kanalını yumuşat)
MASK_SMOOTH = True
SMOOTH_KERNEL = 7              # tek sayı önerilir (5,7,9)

# Dataset output
OUT_DIR = Path("data/dataset")
OUT_DIR.mkdir(parents=True, exist_ok=True)

# MEMORY FIX: Veriyi kaç patch'te bir diske yazalım?
CHUNK_SIZE = 500  


# =========================================================
# HF mask selection statistics (GLOBAL)
# =========================================================
STATS = {
    "total_masks": 0,
    "hf_flux_masks": 0,
    "full_energy_masks": 0,
    "hf_flux_values": []   # histogram için
}


# =========================================================
# Helpers
# =========================================================
def sec_to_frames(sec: float) -> int:
    return int(round(sec * SR / HOP))


def smooth_1d_mask(mask_1d: np.ndarray, k: int = 7) -> np.ndarray:
    """
    Basit smoothing: moving average (scipy yok).
    mask_1d: (T,)
    """
    if k <= 1:
        return mask_1d.astype(np.float32)
    k = int(k)
    if k % 2 == 0:
        k += 1
    ker = np.ones(k, dtype=np.float32) / float(k)
    # "same" convolution
    m = np.convolve(mask_1d.astype(np.float32), ker, mode="same")
    return np.clip(m, 0.0, 1.0).astype(np.float32)

def compute_mask_pick_score(d_patch: np.ndarray, F: int) -> dict:
    """
    d_patch: (F, Tpatch) drums magnitude
    Returns scores over time frames (Tpatch,)
    """
    # --- Full-band energy (mevcut yaklaşımın aynısı ama skor olarak döndürüyoruz)
    full_energy = np.mean(d_patch**2, axis=0)  # (T,)

    # --- HF band tanımı (mevcut HF_BAND_START mantığıyla uyumlu)
    hf_start_bin = int(HF_BAND_START * F)
    hf_patch = d_patch[hf_start_bin:, :]  # (Fhf, T)

    # HF energy per frame
    hf_energy = np.mean(hf_patch**2, axis=0)  # (T,)

    # HF spectral flux: frame-to-frame HF artışlarını yakalar (cymbal/hat transient)
    # flux[t] = sum(max(0, hf[t] - hf[t-1]))
    dhf = np.diff(hf_patch, axis=1)  # (Fhf, T-1)
    hf_flux = np.sum(np.maximum(dhf, 0.0), axis=0)  # (T-1,)
    hf_flux = np.concatenate([[0.0], hf_flux], axis=0).astype(np.float32)  # (T,)

    # optional gamma
    if HF_FLUX_GAMMA != 1.0:
        hf_flux = (hf_flux + 1e-12) ** HF_FLUX_GAMMA

    return {
        "full_energy": full_energy.astype(np.float32),
        "hf_energy": hf_energy.astype(np.float32),
        "hf_flux": hf_flux.astype(np.float32),
    }


def pick_mask_start_from_candidates(candidates: np.ndarray, score: np.ndarray, max_start: int) -> int:
    """
    candidates: candidate frame indices (subset of [0..patch_frames-1])
    score: (patch_frames,) score array
    max_start: patch_frames - mask_len_frames
    """
    valid = candidates[candidates <= max_start]
    if len(valid) == 0:
        return -1

    if not WEIGHTED_PICK:
        return int(np.random.choice(valid))

    w = score[valid].astype(np.float64)
    w = np.maximum(w, 0.0)
    s = w.sum()
    if s <= WEIGHT_EPS:
        return int(np.random.choice(valid))
    p = w / s
    return int(np.random.choice(valid, p=p))




def list_train_songs():
    """
    MUSDB18 + custom train birleşimi.
    Beklenen yapı:
      data/musdb18/train/<song_name>/{mixture.wav, drums.wav, bass.wav, other.wav, vocals.wav}
      data/custom/train/<song_name>/{... aynı ...}
    """
    roots = []
    musdb_train = Path("data/musdb18/train")
    custom_train = Path("data/custom/train")

    if musdb_train.exists():
        roots.append(musdb_train)
    if custom_train.exists():
        roots.append(custom_train)

    songs = []
    for r in roots:
        for d in sorted(r.iterdir()):
            if d.is_dir():
                # drums.wav şartı - yoksa skip
                if (d / "drums.wav").exists():
                    songs.append(d)
    return songs


def load_song_stems(song_dir: Path):
    """
    Demucs 4-stem bekliyoruz: drums, bass, other, vocals
    """
    drums, _ = load_wav_mono(song_dir / "drums.wav", SR)
    bass, _ = load_wav_mono(song_dir / "bass.wav", SR)
    other, _ = load_wav_mono(song_dir / "other.wav", SR)
    vocals, _ = load_wav_mono(song_dir / "vocals.wav", SR)
    return drums, bass, other, vocals


def stft_mag(x: np.ndarray) -> np.ndarray:
    """
    Magnitude spectrogram: (F, T)
    """
    X = stft_complex(x, N_FFT, HOP)   # complex (F,T)
    return np.abs(X).astype(np.float32)


# =========================================================
# Core: Process one song into patches
# =========================================================
def process_song(song_dir: Path, patch_frames: int):
    """
    Returns lists of X patches and Y patches
    X: (C=5, F, patch_frames)
       channels: [drums_masked, bass, vocals, other, mask]
    Y: (2, F, patch_frames)  -> [drums_magnitude, drums_phase]  # ← DEĞİŞTİ!
    """
    drums, bass, other, vocals = load_song_stems(song_dir)
        # ← DEĞİŞİKLİK: Complex STFT kullan
    D_d = stft_complex(drums, N_FFT, HOP)
    D_b = stft_complex(bass, N_FFT, HOP)
    D_o = stft_complex(other, N_FFT, HOP)
    D_v = stft_complex(vocals, N_FFT, HOP)

    # ← Magnitude ve Phase ayır
    mag_d, phase_d = mag_phase(D_d)
    mag_b, _ = mag_phase(D_b)
    mag_o, _ = mag_phase(D_o)
    mag_v, _ = mag_phase(D_v)

    F, T = mag_d.shape
    if T < patch_frames + 2:
        return [], []

    X_list = []
    Y_list = []

    # Patch start adayları
    max_start = T - patch_frames
    if max_start <= 1:
        return [], []

    # Şarkı içinden PATCHES_PER_SONG adet farklı patch seç
    # Çok uzun şarkıda daha geniş kapsama için random start
    for _ in range(PATCHES_PER_SONG):
        start = random.randint(0, max_start - 1)
        end = start + patch_frames

        d_patch = mag_d[:, start:end]
        phase_patch = phase_d[:, start:end]

        # ----------------------------------------
        # HF / Energy tabanlı frame skorları
        # ----------------------------------------
        scores = compute_mask_pick_score(d_patch, F=F)

        full_energy = scores["full_energy"]
        hf_energy_f = scores["hf_energy"]
        hf_flux = scores["hf_flux"]

        # Hangi skorla mask_start seçeceğiz?
        if MASK_PICK_MODE == "full_energy":
            base_score = full_energy
            thr = np.percentile(base_score, ENERGY_PERCENTILE)

        elif MASK_PICK_MODE == "hf_energy":
            base_score = hf_energy_f
            thr = np.percentile(base_score, HF_PICK_PERCENTILE)

        elif MASK_PICK_MODE == "hf_flux":
            base_score = hf_flux
            thr = np.percentile(base_score, HF_PICK_PERCENTILE)

        elif MASK_PICK_MODE == "mix":
            base_score = None  # mask loop içinde karar vereceğiz
            thr = None

        else:
            raise ValueError(f"Unknown MASK_PICK_MODE={MASK_PICK_MODE}")


        # ---- Drum aktif patch filtresi ----
        rms = float(np.sqrt(np.mean(d_patch**2)))
        hf_band = d_patch[int(HF_BAND_START * F):, :]
        hf_energy = float(np.sqrt(np.mean(hf_band**2)))

        if rms < RMS_THR or hf_energy < HF_THR:
            continue

        # # Frame bazlı enerji (Tpatch,)
        # frame_energy = np.mean(d_patch**2, axis=0)

        # # Enerjisi yüksek frame'ler aday
        # thr = np.percentile(frame_energy, ENERGY_PERCENTILE)
        # candidates = np.where(frame_energy > thr)[0]

        # mask_len patch'i aşmasın diye burada sınırla
        mask_len_frames = sec_to_frames(random.uniform(MASK_MIN_SEC, MASK_MAX_SEC))
        mask_len_frames = int(np.clip(mask_len_frames, 1, patch_frames - 1))

        # # Eğer aday sayısı yetersizse patch'i atla
        # if len(candidates) < mask_len_frames:
        #     continue

        # Bir patch'ten MASKS_PER_PATCH farklı örnek üret
        for _m in range(MASKS_PER_PATCH):
            # # mask_start: enerjisi yüksek frame'lerden seç, ama sonda taşmayacak
            # valid_candidates = candidates[candidates <= (patch_frames - mask_len_frames)]
            # if len(valid_candidates) == 0:
            #     continue
            is_hf_mask = False

            # mask_start = int(np.random.choice(valid_candidates))
            # mode="mix": her maske için HF mi full mu karar ver
            if MASK_PICK_MODE == "mix":
                if np.random.rand() < MASK_PICK_MIX_P:
                    base_score = hf_flux
                    thr = np.percentile(base_score, HF_PICK_PERCENTILE)
                    is_hf_mask = True  

                else:
                    base_score = full_energy
                    thr = np.percentile(base_score, ENERGY_PERCENTILE)
                    is_hf_mask = False 

            # Aday frame'ler
            candidates = np.where(base_score > thr)[0]
            if len(candidates) == 0:
                continue

            # mask_start taşmasın
            max_valid_start = patch_frames - mask_len_frames

            mask_start = pick_mask_start_from_candidates(
                candidates=candidates,
                score=base_score,
                max_start=max_valid_start
            )

            if mask_start < 0:
                continue

            # ----------------------------------------
            # HF mask selection statistics
            # ----------------------------------------
            STATS["total_masks"] += 1

            if MASK_PICK_MODE == "hf_flux":
                STATS["hf_flux_masks"] += 1
                STATS["hf_flux_values"].append(float(hf_flux[mask_start]))

            elif MASK_PICK_MODE == "mix":
                if is_hf_mask:
                    STATS["hf_flux_masks"] += 1
                    STATS["hf_flux_values"].append(float(hf_flux[mask_start]))
                else:
                    STATS["full_energy_masks"] += 1

            # 1D time mask (patch_frames,)
            mask_1d = make_time_mask(
                patch_frames,
                mask_start,
                mask_len_frames
            ).astype(np.float32)

            # Mask smoothing (opsiyonel)
            if MASK_SMOOTH:
                mask_1d = smooth_1d_mask(mask_1d, k=SMOOTH_KERNEL)

            # drums masked
            d_masked = d_patch.copy()
            d_masked[:, mask_1d > 0.5] = 0.0

            # Input stack
            b_patch = mag_b[:, start:end]
            v_patch = mag_v[:, start:end]
            o_patch = mag_o[:, start:end]
            mask_2d = np.tile(mask_1d[None, :], (F, 1)).astype(np.float32)

            X = np.stack([d_masked, b_patch, v_patch, o_patch, mask_2d], axis=0).astype(np.float32)
            Y = np.stack([d_patch, phase_patch], axis=0).astype(np.float32)  # (2, F, T)

            X = X[:, :F_TARGET, :PATCH_FRAMES]  # ✓ Crop   
            Y = Y[:, :F_TARGET, :PATCH_FRAMES]  # ✓ Crop

            X_list.append(X)
            Y_list.append(Y)

    return X_list, Y_list

def process_song_complex(song_dir: Path, patch_frames: int):
    """
    Returns lists of X patches and Y patches
    X: (C=5, F, patch_frames)
       channels: [drums_masked, bass, vocals, other, mask]
    Y: (1, F, patch_frames)  -> original drums magnitude
    """
    drums, bass, other, vocals = load_song_stems(song_dir)

    # Complex STFT
    D_d = stft_complex(drums, N_FFT, HOP)
    D_b = stft_complex(bass, N_FFT, HOP)
    D_o = stft_complex(other, N_FFT, HOP)
    D_v = stft_complex(vocals, N_FFT, HOP)
    
    # Magnitude ve Phase ayır
    mag_d, phase_d = mag_phase(D_d)
    mag_b, _ = mag_phase(D_b)
    mag_o, _ = mag_phase(D_o)
    mag_v, _ = mag_phase(D_v)

    F, T = mag_d.shape
    if T < patch_frames + 2:
        return [], []

    X_list = []
    Y_list = []

    # Patch start adayları
    max_start = T - patch_frames
    if max_start <= 1:
        return [], []

    # Şarkı içinden PATCHES_PER_SONG adet farklı patch seç
    # Çok uzun şarkıda daha geniş kapsama için random start
    for _ in range(PATCHES_PER_SONG):
        start = random.randint(0, max_start - 1)
        end = start + patch_frames

        d_patch = mag_d[:, start:end]
        phase_patch = phase_d[:, start:end]  # (F, T)     

        # ----------------------------------------
        # HF / Energy tabanlı frame skorları
        # ----------------------------------------
        scores = compute_mask_pick_score(d_patch, F=F)

        full_energy = scores["full_energy"]
        hf_energy_f = scores["hf_energy"]
        hf_flux = scores["hf_flux"]

        # Hangi skorla mask_start seçeceğiz?
        if MASK_PICK_MODE == "full_energy":
            base_score = full_energy
            thr = np.percentile(base_score, ENERGY_PERCENTILE)

        elif MASK_PICK_MODE == "hf_energy":
            base_score = hf_energy_f
            thr = np.percentile(base_score, HF_PICK_PERCENTILE)

        elif MASK_PICK_MODE == "hf_flux":
            base_score = hf_flux
            thr = np.percentile(base_score, HF_PICK_PERCENTILE)

        elif MASK_PICK_MODE == "mix":
            base_score = hf_flux  # mask loop içinde karar vereceğiz
            thr = None
            is_hf_mask = True

        else:
            raise ValueError(f"Unknown MASK_PICK_MODE={MASK_PICK_MODE}")


        # ---- Drum aktif patch filtresi ----
        rms = float(np.sqrt(np.mean(d_patch**2)))
        hf_band = d_patch[int(HF_BAND_START * F):, :]
        hf_energy = float(np.sqrt(np.mean(hf_band**2)))

        if rms < RMS_THR or hf_energy < HF_THR:
            continue

        # # Frame bazlı enerji (Tpatch,)
        # frame_energy = np.mean(d_patch**2, axis=0)

        # # Enerjisi yüksek frame'ler aday
        # thr = np.percentile(frame_energy, ENERGY_PERCENTILE)
        # candidates = np.where(frame_energy > thr)[0]

        # mask_len patch'i aşmasın diye burada sınırla
        mask_len_frames = sec_to_frames(random.uniform(MASK_MIN_SEC, MASK_MAX_SEC))
        mask_len_frames = int(np.clip(mask_len_frames, 1, patch_frames - 1))

        # # Eğer aday sayısı yetersizse patch'i atla
        # if len(candidates) < mask_len_frames:
        #     continue

        # Bir patch'ten MASKS_PER_PATCH farklı örnek üret
        for _m in range(MASKS_PER_PATCH):
            # # mask_start: enerjisi yüksek frame'lerden seç, ama sonda taşmayacak
            # valid_candidates = candidates[candidates <= (patch_frames - mask_len_frames)]
            # if len(valid_candidates) == 0:
            #     continue

            # mask_start = int(np.random.choice(valid_candidates))
            # mode="mix": her maske için HF mi full mu karar ver
            if MASK_PICK_MODE == "mix":
                if np.random.rand() < MASK_PICK_MIX_P:
                    base_score = hf_flux
                    thr = np.percentile(base_score, HF_PICK_PERCENTILE)
                else:
                    base_score = full_energy
                    thr = np.percentile(base_score, ENERGY_PERCENTILE)

            # Aday frame'ler
            candidates = np.where(base_score > thr)[0]
            if len(candidates) == 0:
                continue

            # mask_start taşmasın
            max_valid_start = patch_frames - mask_len_frames

            mask_start = pick_mask_start_from_candidates(
                candidates=candidates,
                score=base_score,
                max_start=max_valid_start
            )

            if mask_start < 0:
                continue

            # ----------------------------------------
            # HF mask selection statistics
            # ----------------------------------------
            STATS["total_masks"] += 1

            if MASK_PICK_MODE == "hf_flux":
                STATS["hf_flux_masks"] += 1
                STATS["hf_flux_values"].append(float(hf_flux[mask_start]))

            elif MASK_PICK_MODE == "mix":
                if base_score is hf_flux:
                    STATS["hf_flux_masks"] += 1
                    STATS["hf_flux_values"].append(float(hf_flux[mask_start]))
                else:
                    STATS["full_energy_masks"] += 1

            # 1D time mask (patch_frames,)
            mask_1d = make_time_mask(
                patch_frames,
                mask_start,
                mask_len_frames
            ).astype(np.float32)

            # Mask smoothing (opsiyonel)
            if MASK_SMOOTH:
                mask_1d = smooth_1d_mask(mask_1d, k=SMOOTH_KERNEL)

            # drums masked
            d_masked = d_patch.copy()
            d_masked[:, mask_1d > 0.5] = 0.0

            # Input stack
            b_patch = mag_b[:, start:end]
            v_patch = mag_v[:, start:end]
            o_patch = mag_o[:, start:end]
            mask_2d = np.tile(mask_1d[None, :], (F, 1)).astype(np.float32)

            X = np.stack([d_masked, b_patch, v_patch, o_patch, mask_2d], axis=0).astype(np.float32)
            # EKLEME: Y artık 2 kanallı (magnitude + phase)
            Y = np.stack([mag_d, phase_d], axis=0).astype(np.float32)  # (2, F, T)

            X_list.append(X)
            Y_list.append(Y)

    return X_list, Y_list


# =========================================================
# Main (with Memory Fix)
# =========================================================
def main():
    patch_frames = sec_to_frames(PATCH_SEC)

    # Güvenlik: mask_max frame patch'i geçmesin
    if sec_to_frames(MASK_MAX_SEC) >= patch_frames:
        raise ValueError(
            f"MASK_MAX_SEC too large. mask_max_frames={sec_to_frames(MASK_MAX_SEC)} >= patch_frames={patch_frames}. "
            f"Set MASK_MAX_SEC < PATCH_SEC."
        )

    songs = list_train_songs()
    print(f"Found {len(songs)} training songs")

    # Geçici klasör oluştur
    temp_dir = OUT_DIR / "temp_chunks"
    if temp_dir.exists():
        shutil.rmtree(temp_dir)
    temp_dir.mkdir(parents=True, exist_ok=True)

    X_buffer = []
    Y_buffer = []
    chunk_idx = 0
    total_samples = 0
    
    # ----------------------------------------------------
    # 1) Loop over songs and save chunks
    # ----------------------------------------------------
    for i, song in enumerate(songs, 1):
        print(f"[{i}/{len(songs)}] {song.name}")
        Xs, Ys = process_song(song, patch_frames)

        if len(Xs) > 0:
            X_buffer.extend(Xs)
            Y_buffer.extend(Ys)

        # Buffer dolduysa diske yaz ve RAM'i boşalt
        if len(X_buffer) >= CHUNK_SIZE:
            x_chunk = np.array(X_buffer, dtype=np.float32)
            y_chunk = np.array(Y_buffer, dtype=np.float32)
            
            np.save(temp_dir / f"X_{chunk_idx}.npy", x_chunk)
            np.save(temp_dir / f"Y_{chunk_idx}.npy", y_chunk)
            
            print(f"  -> Saved chunk {chunk_idx} ({len(X_buffer)} items)")
            total_samples += len(X_buffer)
            chunk_idx += 1
            
            # RAM temizle
            X_buffer = []
            Y_buffer = []

        if total_samples >= MAX_TOTAL_PATCHES:
            print(f"Reached MAX_TOTAL_PATCHES={MAX_TOTAL_PATCHES}. Stop collecting.")
            break

    # Kalan son buffer'ı kaydet
    if len(X_buffer) > 0:
        x_chunk = np.array(X_buffer, dtype=np.float32)
        y_chunk = np.array(Y_buffer, dtype=np.float32)
        np.save(temp_dir / f"X_{chunk_idx}.npy", x_chunk)
        np.save(temp_dir / f"Y_{chunk_idx}.npy", y_chunk)
        total_samples += len(X_buffer)
        chunk_idx += 1

    if total_samples == 0:
        raise RuntimeError("No patches collected. Try lowering RMS_THR/HF_THR or ENERGY_PERCENTILE.")

    print(f"\nMerging {chunk_idx} chunks into final dataset (Total: {total_samples})...")

    # ----------------------------------------------------
    # 2) Allocate final huge files on disk (Memory Mapped)
    # ----------------------------------------------------
    # İlk chunk'ı yükleyip shape'i öğrenelim
    dummy_x = np.load(temp_dir / "X_0.npy")
    dummy_y = np.load(temp_dir / "Y_0.npy")
    
    # Shape: (N, C, F, T)
    x_shape = (total_samples,) + dummy_x.shape[1:]
    y_shape = (total_samples,) + dummy_y.shape[1:]
    
    print(f"Final X Shape: {x_shape}")
    print(f"Final Y Shape: {y_shape}")

    # np.lib.format.open_memmap: Diskte boş dosya oluşturur, RAM harcamaz.
    fp_X = np.lib.format.open_memmap(OUT_DIR / "X_inputs.npy", mode='w+', dtype='float32', shape=x_shape)
    fp_Y = np.lib.format.open_memmap(OUT_DIR / "Y_targets.npy", mode='w+', dtype='float32', shape=y_shape)

    # ----------------------------------------------------
    # 3) Copy chunks into final arrays
    # ----------------------------------------------------
    current_idx = 0
    for i in range(chunk_idx):
        print(f"  Merging chunk {i}...")
        x_chunk = np.load(temp_dir / f"X_{i}.npy")
        y_chunk = np.load(temp_dir / f"Y_{i}.npy")
        
        n = len(x_chunk)
        fp_X[current_idx : current_idx + n] = x_chunk
        fp_Y[current_idx : current_idx + n] = y_chunk
        
        current_idx += n

    # Değişiklikleri diske yaz (flush)
    fp_X.flush()
    fp_Y.flush()
    
    # Geçici dosyaları sil
    shutil.rmtree(temp_dir)


    # =========================================================
    # HF statistics summary
    # =========================================================
    total_masks = STATS["total_masks"]
    hf_masks = STATS["hf_flux_masks"]
    full_masks = STATS["full_energy_masks"]

    hf_ratio = hf_masks / max(total_masks, 1)

    if len(STATS["hf_flux_values"]) > 0:
        hf_flux_arr = np.array(STATS["hf_flux_values"], dtype=np.float32)
        hf_flux_stats = {
            "min": float(np.min(hf_flux_arr)),
            "max": float(np.max(hf_flux_arr)),
            "mean": float(np.mean(hf_flux_arr)),
            "median": float(np.median(hf_flux_arr)),
            "p75": float(np.percentile(hf_flux_arr, 75)),
            "p90": float(np.percentile(hf_flux_arr, 90)),
            "p95": float(np.percentile(hf_flux_arr, 95)),
        }
    else:
        hf_flux_stats = {}

    # Save HF flux histogram data
    np.save(
        OUT_DIR / "hf_flux_values.npy",
        np.array(STATS["hf_flux_values"], dtype=np.float32)
    )


    # Meta veriyi kaydet
    meta = {
        "sr": SR,
        "n_fft": N_FFT,
        "hop": HOP,
        "patch_sec": PATCH_SEC,
        "patch_frames": patch_frames,
        "mask_min_sec": MASK_MIN_SEC,
        "mask_max_sec": MASK_MAX_SEC,
        "masks_per_patch": MASKS_PER_PATCH,
        "patches_per_song": PATCHES_PER_SONG,
        "rms_thr": RMS_THR,
        "hf_thr": HF_THR,
        "hf_band_start": HF_BAND_START,
        "energy_percentile": ENERGY_PERCENTILE,
        "mask_smooth": MASK_SMOOTH,
        "smooth_kernel": SMOOTH_KERNEL if MASK_SMOOTH else 0,
        "channels": ["drums_masked", "bass", "vocals", "other", "mask"],
        "note": "Mask start is chosen from high-energy drum frames to emphasize transients. "
                "Mask length is constrained to be < patch length. "
                "FIXED: Channel order now matches inference. Relaxed HF thresholds for better high-freq capture.",
        "chunk_strategy": True,
        "total_samples": total_samples,

        "hf_mask_stats": {
            "total_masks": total_masks,
            "hf_flux_masks": hf_masks,
            "full_energy_masks": full_masks,
            "hf_flux_ratio": hf_ratio
        },
        "hf_flux_stats": hf_flux_stats,
        "hf_pick_config": {
            "mask_pick_mode": MASK_PICK_MODE,
            "hf_pick_percentile": HF_PICK_PERCENTILE,
            "mask_pick_mix_p": MASK_PICK_MIX_P,
            "hf_flux_gamma": HF_FLUX_GAMMA
        },

    }
    (OUT_DIR / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    print("\nHF MASK SELECTION SUMMARY")
    print("-------------------------")
    print(f"Total masks        : {total_masks}")
    print(f"HF-flux masks      : {hf_masks} ({hf_ratio*100:.1f}%)")
    print(f"Full-energy masks  : {full_masks}")

    if hf_flux_stats:
        print("HF Flux stats:")
        for k, v in hf_flux_stats.items():
            print(f"  {k:>8}: {v:.4e}")


    print("DATASET READY")
    print(f"Saved to: {OUT_DIR}")

    
    print("\n=== DATASET VALIDATION ===")
    X_check = np.load(OUT_DIR / "X_inputs.npy", mmap_mode='r')
    Y_check = np.load(OUT_DIR / "Y_targets.npy", mmap_mode='r')

    print(f"X shape: {X_check.shape}")  # (N, 5, 1024, 344)
    print(f"Y shape: {Y_check.shape}")  # (N, 2, 1024, 344)

    # Expected: (N, 5, 1024, 344) ve (N, 2, 1024, 344)
    expected_X = (X_check.shape[0], 5, F_TARGET, PATCH_FRAMES)
    expected_Y = (X_check.shape[0], 2, F_TARGET, PATCH_FRAMES)

    assert X_check.shape == expected_X, f"X shape mismatch: {X_check.shape} != {expected_X}"
    assert Y_check.shape == expected_Y, f"Y shape mismatch: {Y_check.shape} != {expected_Y}"

    print("✓ Dataset shapes validated!")


if __name__ == "__main__":
    main()