import os
from pathlib import Path

import numpy as np
import torch
import librosa
import soundfile as sf
import matplotlib.pyplot as plt

# UNetWithAttention kullanıyoruz
from src.model_unet import UNetWithAttention
from src.stft_utils import stft_complex
from src.audio_io import load_wav_mono


# ============================
# CONFIG
# ============================
MODEL_PATH = "data/checkpoints/unet_drums_best.pt"
TEST_SONG_DIR = "C:\\Users\\User\\Desktop\\audio_drum_inpainting\\data\\custom\\test\\Raspiska_-_Yapma_Nolursun"
OUT_DIR = "data/demo_outputs"

SR = 44100
N_FFT = 2048
HOP = 512

PATCH_FRAMES = 344 # yaklaşık 4 saniye
STRIDE_FRAMES = 86 # %75 overlap (344 / 4)

MASK_START_SEC = 60.0
MASK_DURATION_SEC = 8.0

SAVE_DEBUG_PLOTS = True
SAVE_CLIPS = True
CLIP_PAD_SEC = 4.0

# --- KRİTİK AYARLAR ---
# Griffin-Lim ile faz tahmini yapıyoruz (Robotik sesi azaltır)
USE_GRIFFINLIM = True  
GRIFFIN_ITERS = 128     # 64'ten 128'e çıkardık (Daha kaliteli faz)
GRIFFIN_MOMENTUM = 0.99 # Hızlı yakınsama için momentum


# ============================
# Helpers
# ============================
def make_time_mask(T: int, start_frame: int, length: int) -> np.ndarray:
    m = np.zeros(T, dtype=np.float32)
    s = max(0, int(start_frame))
    e = min(int(T), int(start_frame + length))
    if e > s:
        m[s:e] = 1.0
    return m

def slice_patch(A: np.ndarray, t0: int, L: int) -> np.ndarray:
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
    F, L = patch.shape
    T = acc.shape[1]
    t1 = min(T, t0 + L)
    L_eff = t1 - t0
    if L_eff <= 0: return
    win = np.hanning(L).astype(np.float32)[None, :]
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
    def to_db(x): return 20 * np.log10(np.maximum(x, 1e-8))
    plt.figure(figsize=(15, 10))
    plt.subplot(4, 1, 1); plt.title("Original"); plt.imshow(to_db(orig), aspect="auto", origin="lower", vmin=vmin_db, vmax=vmax_db)
    plt.subplot(4, 1, 2); plt.title("Masked"); plt.imshow(to_db(masked), aspect="auto", origin="lower", vmin=vmin_db, vmax=vmax_db)
    plt.subplot(4, 1, 3); plt.title("Filled (Prediction)"); plt.imshow(to_db(filled), aspect="auto", origin="lower", vmin=vmin_db, vmax=vmax_db)
    plt.subplot(4, 1, 4); plt.title("Diff"); plt.imshow(filled - orig, aspect="auto", origin="lower")
    plt.tight_layout(); plt.savefig(os.path.join(out_dir, f"spectrogram_{tag}.png"), dpi=140); plt.close()

# --- YENİ EKLENEN: SES SEVİYESİ DENGELEME ---
def match_amplitude(pred_mag, ref_mag, mask_bool):
    """
    Modelin ürettiği (maskeli) bölgenin enerjisini, 
    orijinal (maskesiz) bölgenin enerjisiyle dengeler.
    """
    # Referans: Maskelenmemiş alandaki enerji
    if np.sum(~mask_bool) == 0: return pred_mag # Güvenlik
    
    ref_energy = np.mean(ref_mag[:, ~mask_bool]**2) + 1e-8
    pred_energy = np.mean(pred_mag[:, mask_bool]**2) + 1e-8
    
    # Katsayı hesapla
    scale_factor = np.sqrt(ref_energy / pred_energy)
    
    # Çok aşırı patlamaları engelle (0.5x ile 3.0x arası sınırla)
    scale_factor = np.clip(scale_factor, 0.5, 3.0)
    
    print(f"Applying Amplitude Boost: {scale_factor:.2f}x")
    
    pred_mag_adjusted = pred_mag.copy()
    pred_mag_adjusted[:, mask_bool] *= scale_factor
    return pred_mag_adjusted


def reconstruct_with_phase_interpolation(pred_mag, orig_phase, mask_t, sr, hop):
    """
    Maskeli bölgelerde faz interpolasyonu yapar.
    
    Args:
        pred_mag: (F, T) predicted magnitude
        orig_phase: (F, T) original phase
        mask_t: (T,) time mask (1=masked)
        sr: sample rate
        hop: hop length
    
    Returns:
        reconstructed audio
    """
    F, T = pred_mag.shape
    final_phase = orig_phase.copy()
    
    # Her frekans bandı için ayrı ayrı işle
    for f in range(F):
        masked_frames = np.where(mask_t > 0.5)[0]
        
        if len(masked_frames) == 0:
            continue
        
        # Maskeli bölgenin başı ve sonu
        mask_start = masked_frames[0]
        mask_end = masked_frames[-1] + 1
        
        # Sınır fazları
        if mask_start > 0 and mask_end < T:
            phase_left = orig_phase[f, mask_start - 1]
            phase_right = orig_phase[f, mask_end]
            
            # Faz farkını hesapla (circular wrapping)
            phase_diff = np.angle(np.exp(1j * (phase_right - phase_left)))
            
            # Linear interpolasyon
            n_frames = len(masked_frames)
            interp_phases = phase_left + phase_diff * np.linspace(0, 1, n_frames)
            
            # Uygula
            final_phase[f, masked_frames] = interp_phases
        
        elif mask_start == 0 and mask_end < T:
            # Maske başta: sağ taraftan kopyala
            final_phase[f, masked_frames] = orig_phase[f, mask_end]
        
        elif mask_start > 0 and mask_end >= T:
            # Maske sonda: sol taraftan kopyala
            final_phase[f, masked_frames] = orig_phase[f, mask_start - 1]
    
    # Reconstruct
    D_filled = pred_mag * np.exp(1j * final_phase)
    return librosa.istft(D_filled, hop_length=hop, win_length=2*hop, window="hann")


# ============================
# MAIN
# ============================
def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("Using device:", device)

    out_dir = Path(OUT_DIR)
    out_dir.mkdir(parents=True, exist_ok=True)

    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(f"Model yok: {MODEL_PATH}")
        
    ckpt = torch.load(MODEL_PATH, map_location=device)

    mu = float(ckpt.get("mu", 0.0))
    sigma = float(ckpt.get("sigma", 1.0))

    print(f"DEBUG: Loaded mu={mu}, sigma={sigma}")

    # ------------------------------------------------------------------
    # AKILLI MODEL SEÇİMİ (Smart Model Selection)
    # ------------------------------------------------------------------
    
    # 1. Önce checkpoint içindeki metadata'ya bak (Yeni eğitimlerde bu var)
    output_type = ckpt.get("output_type", "magnitude")  # "complex" veya "magnitude"
    
    # 2. Eğer metadata yoksa (Eski checkpoint), ağırlıkların boyutundan anlamaya çalış
    if "output_type" not in ckpt:
        # Çıkış katmanının ağırlıklarına bak: [Out_Ch, In_Ch, 1, 1]
        out_w = ckpt["model_state"].get("out.weight")
        if out_w is not None and out_w.shape[0] == 2:
            output_type = "complex"
    
    # 3. Attention var mı kontrol et (Eski checkpointler için)
    has_att = any(k.startswith("att") for k in ckpt["model_state"].keys())

    # --- KARAR MEKANİZMASI ---
    if output_type == "complex":
        print("🟢 Detected ComplexUNet (Magnitude + Phase).")
        from src.model_unet import ComplexUNet
        # BURASI DÜZELTİLDİ: out_ch=2 yapıldı
        model = ComplexUNet(in_ch=5, out_ch=2) 
        
    elif has_att:
        print("🟡 Detected UNetWithAttention (Magnitude Only).")
        from src.model_unet import UNetWithAttention
        # Eski model 1 kanallıydı
        model = UNetWithAttention(in_ch=5, out_ch=1) 
        
    else:
        print("⚪ Detected Standard UNet (Magnitude Only).")
        from src.model_unet import UNet
        model = UNet(in_ch=5, out_ch=1)

    # Ağırlıkları yükle
    model.load_state_dict(ckpt["model_state"], strict=True)
    model.to(device)
    model.eval()
    
    # Kanal sırasını logla
    saved_order = ckpt.get("channel_order", "UNKNOWN")
    print(f"Model architecture loaded. Channel order: {saved_order}")


    mu = float(ckpt.get("mu", 0.0))
    sigma = float(ckpt.get("sigma", 1.0))
    eps = float(ckpt.get("eps", 1e-4))
    # Audio Load
    song_dir = Path(TEST_SONG_DIR)
    print("Loading audio stems...")
    drums, _ = load_wav_mono(song_dir / "drums.wav", SR)
    bass, _ = load_wav_mono(song_dir / "bass.wav", SR)
    vocals, _ = load_wav_mono(song_dir / "vocals.wav", SR)
    other, _ = load_wav_mono(song_dir / "other.wav", SR)

    # --- EKLE: GİRİŞ SESİNİ FORMALİZE ET ---
    def normalize_audio(y):
        max_val = np.max(np.abs(y))
        if max_val > 0:
            return y / max_val
        return y

    print("Normalizing input audio to 0dB...")
    drums = normalize_audio(drums)
    # Diğerlerini de normalize edelim ki orantı bozulmasın
    bass = normalize_audio(bass)
    vocals = normalize_audio(vocals)
    other = normalize_audio(other)



    # STFT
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
    print(f"Spectrogram shape: F={F}, T={T}")

    # --- EKLE: DİNAMİK İSTATİSTİK ---
    # Şarkının kendi istatistiklerini kullanırsak model daha iyi ölçeklenir.
    valid_bins = mag_d > 1e-5
    current_mu = np.mean(np.log10(mag_d[valid_bins]))
    current_sigma = np.std(np.log10(mag_d[valid_bins]))
    
    print(f"Checkpoint stats: mu={ckpt.get('mu')}, sigma={ckpt.get('sigma')}")
    print(f"Current Song stats: mu={current_mu:.2f}, sigma={current_sigma:.2f}")
    
    # Şarkının kendi değerlerini kullanmaya zorla!
    mu = current_mu
    sigma = current_sigma
    eps = 1e-5 # Epsilon'u biraz büyütelim
    # -------------------------------




    # Mask Generation
    start_frame = int(MASK_START_SEC * SR / HOP)
    mask_len = int(MASK_DURATION_SEC * SR / HOP)
    mask_t = make_time_mask(T, start_frame, mask_len)
    
    masked_indices = np.where(mask_t > 0.5)[0]
    if len(masked_indices) == 0: return
    m_start = int(masked_indices[0])
    m_end = int(masked_indices[-1] + 1)
    
    mag_d_masked = mag_d.copy()
    mag_d_masked[:, mask_t > 0.5] = 0.0

    # Patch Inference
    region_start = max(0, m_start - PATCH_FRAMES)
    region_end = min(T, m_end + PATCH_FRAMES)
    patch_starts = list(range(region_start, region_end - 1, STRIDE_FRAMES))
    
    acc = np.zeros_like(mag_d, dtype=np.float32)
    wsum = np.zeros_like(mag_d, dtype=np.float32)

    # --- DÜZELTME BAŞLANGICI: Faz için Buffer Oluştur ---
    # Tüm şarkı boyutunda boş bir faz matrisi oluştur
    full_pred_phase = np.zeros_like(phase_d, dtype=np.float32)
    # ---------------------------------------------------
    
    print(f"Inference on {len(patch_starts)} patches...")

    for t0 in patch_starts:
        pdm = slice_patch(mag_d_masked, t0, PATCH_FRAMES)
        pb = slice_patch(mag_b, t0, PATCH_FRAMES)
        pv = slice_patch(mag_v, t0, PATCH_FRAMES)
        po = slice_patch(mag_o, t0, PATCH_FRAMES)
        pm = slice_patch(mask_t, t0, PATCH_FRAMES)
        pmF = np.tile(pm[None, :], (F, 1)).astype(np.float32)

        X_mag = np.stack([pdm, pb, pv, po], axis=0).astype(np.float32)
        X_mask = pmF[None, :, :]

        X_mag_n = np.log10(eps + X_mag)
        X_mag_n = (X_mag_n - mu) / (sigma + 1e-8)

        X = np.concatenate([X_mag_n, X_mask], axis=0)
        X_t = torch.from_numpy(X[None]).float().to(device)

        with torch.no_grad():
            if output_type == "complex":
                # ← Model 2 çıktı döndürüyor
                pred_mag_n, pred_phase = model(X_t)
                pred_mag_n = pred_mag_n[0, 0].cpu().numpy()
                pred_phase_out = pred_phase[0, 0].cpu().numpy()  # Radians [-pi, pi]
                phase_was_predicted = True
            else:
                pred_mag_n = model(X_t)[0, 0].cpu().numpy()
                pred_phase_out = None  # Faz yok, orijinal kullanılacak

        # Magnitude Denormalization
        # pred_mag = (10.0 ** (pred_mag_n * sigma + mu)) - eps
        # Epsilon çıkarmak düşük genlikleri öldürebilir, bu yüzden kaldırdık.
        pred_mag = (10.0 ** (pred_mag_n * sigma + mu))

        # --- TEST İÇİN BUNU AÇ: EĞER BU SES ÇIKARIRSA, MODELİN ÜRETTİĞİ SAYILAR HATALI ---
        # print("DEBUG: FILLING WITH WHITE NOISE FOR TESTING")
        # pred_mag = np.random.rand(*pred_mag.shape).astype(np.float32) * 0.1 
        # ----------------------------------------------------------------------------
        # Sadece güvenlik için çok küçük negatifleri (float hatası olursa) engelle
        pred_mag = np.maximum(pred_mag, 1e-9).astype(np.float32)
        pred_mag = np.maximum(pred_mag, 0.0).astype(np.float32)
        # Phase zaten [-π, π] aralığında, denormalization gereksiz
        
        # --- DEBUG BASKISI EKLE ---
        if t0 == patch_starts[0]: # Sadece ilk patch için bas
            print(f"DEBUG Patch 0 Stats -> Min: {pred_mag.min():.6f}, Max: {pred_mag.max():.6f}, Mean: {pred_mag.mean():.6f}")

        # Döngü içinde, merge_patch_ola çağırmadan hemen önce:
        debug_max = np.max(pred_mag)
        debug_mean = np.mean(pred_mag)
        if debug_max < 1e-4:
            print(f"UYARI: Model bu patch için SESSİZLİK üretti! Max: {debug_max:.6f}")
        
        # Magnitude OLA
        orig_patch = slice_patch(mag_d, t0, PATCH_FRAMES).astype(np.float32)
        mask_bool = (pmF > 0.5)
        out_patch = orig_patch.copy()
        out_patch[mask_bool] = pred_mag[mask_bool]

        merge_patch_ola(acc, wsum, out_patch, t0)




        # --- DÜZELTME: Fazı Buffer'a Kaydet ---
        if output_type == "complex" and pred_phase_out is not None:
            # Bu patch'in şarkıdaki bitiş noktası
            t_end = min(T, t0 + PATCH_FRAMES)
            len_eff = t_end - t0
            
            # Sadece bu patch'in geçerli kısmını al
            phase_slice = pred_phase_out[:, :len_eff]
            
            # Bu bölgedeki maskeyi al
            mask_slice = (pmF > 0.5)[:, :len_eff]
            
            # # Ana buffer'daki ilgili yere yaz (Sadece maskeli piksellere!)
            # # Not: Örtüşen (overlap) kısımlarda son gelen patch yazar. Faz için bu kabul edilebilir.
            # full_pred_phase_slice = full_pred_phase[:, t0:t_end]
            # full_pred_phase_slice[mask_slice] = phase_slice[mask_slice]

            # # full_pred_phase[:, t0:t_end][mask_slice] = phase_slice[mask_slice]

            # # --- DÜZELTME: Doğrudan indeksleme kullan ---
            # # Önce o aralıktaki mevcut fazı al
            # current_segment = full_pred_phase[:, t0:t_end]

            # # Maskeli yerleri güncelle (np.where kullanarak)
            # # Eğer mask_slice True ise phase_slice kullan, değilse eski değeri koru
            # updated_segment = np.where(mask_slice, phase_slice, current_segment)

            # # Ana matrise geri yaz
            # full_pred_phase[:, t0:t_end] = updated_segment


            # Orijinal buffer'dan ilgili kısmı çek
            current_phase_segment = full_pred_phase[:, t0:t_end]
            
            # Sadece maskeli alanları güncelle (np.where ile)
            # Mantık: Maske varsa yeni fazı yaz, yoksa eskisi kalsın
            updated_segment = np.where(mask_slice, phase_slice, current_phase_segment)
            
            # Ana buffer'a geri yaz
            full_pred_phase[:, t0:t_end] = updated_segment
        # --------------------------------------

    # Normalize OLA
    mag_filled = mag_d.copy()
    covered = (wsum > 0.0)
    mag_filled[covered] = acc[covered] / np.maximum(wsum[covered], 1e-8)
    
    # # --- İYİLEŞTİRME: SES SEVİYESİ EŞİTLEME ---
    mask_boolean = (mask_t > 0.5)
    # if np.any(~mask_boolean):
    #     print("Matching amplitude levels...")
    #     mag_filled = match_amplitude(mag_filled, mag_d, mask_boolean)

    # -------------------------------------------------------------
    # KESİN ÇÖZÜM: AGRESIF ENERJİ EŞİTLEME (FORCE ENERGY MATCH)
    # -------------------------------------------------------------
    
    # 1. Maskelenmemiş (Orijinal) alandaki ortalama genliği bul
    # (Sessiz kısımları ortalamaya katmamak için > 1e-4 filtresi uyguluyoruz)
    valid_orig_bins = (mag_d[:, ~mask_boolean] > 1e-4)
    if np.sum(valid_orig_bins) > 0:
        ref_mean = np.mean(mag_d[:, ~mask_boolean][valid_orig_bins])
    else:
        ref_mean = 1.0 # Güvenlik
    
    print(f"DEBUG: Orijinal Ses Ortalaması (Target Level): {ref_mean:.4f}")

    # 2. Modelin ürettiği (Maskeli) alandaki ortalama genliği bul
    valid_pred_bins = (mag_filled[:, mask_boolean] > 1e-9)
    if np.sum(valid_pred_bins) > 0:
        pred_mean = np.mean(mag_filled[:, mask_boolean][valid_pred_bins])
    else:
        pred_mean = 1e-9 # Sıfıra bölünmeyi önle
        
    print(f"DEBUG: Model Çıktı Ortalaması (Current Level): {pred_mean:.4f}")

    # 3. KAZANÇ (GAIN) HESAPLA VE UYGULA
    # Eğer model 0.001 üretmiş, ama olması gereken 10.0 ise; 10000 kat sesi açar.
    gain = ref_mean / (pred_mean + 1e-8)
    
    # Güvenlik: Gain çok patlarsa (örn: sonsuz) sınırlama koyma, bırak patlasın (duymak istiyoruz)
    print(f"Applying AGGRESSIVE GAIN: {gain:.2f}x")
    
    # Sadece maskeli alana uygula
    mag_filled_adjusted = mag_filled.copy()
    mag_filled_adjusted[:, mask_boolean] *= gain
    mag_filled = mag_filled_adjusted

    # -------------------------------------------------------------



    # Güvenlik: Maske dışını orijinal yap
    mag_filled[:, ~mask_boolean] = mag_d[:, ~mask_boolean]

    # Reconstruction
    print("Reconstructing audio...")

    # -------------------------------------------------------------
    # AYAR: MODELİN FAZINI YOKSAYIP GRIFFIN-LIM KULLANMAK İÇİN 'True' YAP
    FORCE_GRIFFIN_LIM = True 
    # -------------------------------------------------------------
    D_masked = mag_d_masked * np.exp(1j * phase_d)
    drums_masked_wav = librosa.istft(D_masked, hop_length=HOP, win_length=N_FFT, window="hann")

    # ← Reconstruct with predicted phase
    if output_type == "complex" and pred_phase is not None and not FORCE_GRIFFIN_LIM:
        print("Using predicted phase from ComplexUNet...")
        
        final_phase = phase_d.copy()
        # Faz buffer'ını kullan
        final_phase[:, mask_boolean] = full_pred_phase[:, mask_boolean]
        
        # Complex Reconstruction
        D_filled = mag_filled * np.exp(1j * final_phase)
        drums_filled_wav = librosa.istft(D_filled, hop_length=HOP, win_length=N_FFT, window="hann")
    else:
        # Eski mantık (Griffin-Lim veya orijinal phase)
        if USE_GRIFFINLIM:
            print(f"Using Griffin-Lim (iter={GRIFFIN_ITERS}, momentum={GRIFFIN_MOMENTUM})...")
            # Griffin-Lim ile sıfırdan faz tahmini
            drums_filled_wav = librosa.griffinlim(
                mag_filled,
                n_iter=GRIFFIN_ITERS,
                hop_length=HOP,
                win_length=N_FFT,
                window="hann",
                momentum=GRIFFIN_MOMENTUM,
                init="random",
                random_state=42
            )
        else:
            # ← YENİ: Phase interpolation kullan
            print("Reconstructing with phase interpolation...")
            drums_filled_wav = reconstruct_with_phase_interpolation(
                mag_filled, 
                phase_d, 
                mask_t, 
                SR, 
                HOP
            )




    

    # Save
    sf.write(out_dir / "drums_original.wav", drums, SR)
    sf.write(out_dir / "drums_masked.wav", drums_masked_wav, SR)
    sf.write(out_dir / "drums_filled.wav", drums_filled_wav, SR)

    # Clips
    if SAVE_CLIPS:
        clips_dir = out_dir / "clips"
        clips_dir.mkdir(parents=True, exist_ok=True)
        ms, me = MASK_START_SEC, MASK_START_SEC + MASK_DURATION_SEC
        save_demo_clip(drums, SR, ms, me, pad=CLIP_PAD_SEC, out_path=str(clips_dir / "clip_original.wav"))
        save_demo_clip(drums_masked_wav, SR, ms, me, pad=CLIP_PAD_SEC, out_path=str(clips_dir / "clip_masked.wav"))
        save_demo_clip(drums_filled_wav, SR, ms, me, pad=CLIP_PAD_SEC, out_path=str(clips_dir / "clip_filled.wav"))

    # Plots
    if SAVE_DEBUG_PLOTS:
        plots_dir = out_dir / "plots"
        plots_dir.mkdir(parents=True, exist_ok=True)
        rs = max(0, region_start - PATCH_FRAMES)
        re = min(T, region_end + PATCH_FRAMES)
        plot_spectrograms(mag_d[:, rs:re], mag_d_masked[:, rs:re], mag_filled[:, rs:re], str(plots_dir), tag=f"region_{rs}_{re}")

    print("Done.")

if __name__ == "__main__":
    main()