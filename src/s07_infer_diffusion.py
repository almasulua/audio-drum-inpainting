import os
from pathlib import Path
import numpy as np
import torch
import soundfile as sf
import librosa
from diffusers import UNet2DModel, DDIMScheduler
from src.audio_io import load_wav_mono
from src.stft_utils import stft_complex

# ===============================
# CONFIG
# ===============================
MODEL_PATH = "data/checkpoints_diff/diffusion_best.pt"
TEST_SONG_DIR = r"C:\Users\User\Desktop\audio_drum_inpainting\data\custom\test\Raspiska_-_Yapma_Nolursun"
OUT_DIR = "data/demo_diffusion"

SR = 44100
N_FFT = 2048
HOP = 512

# Orijinal vs Model Frekans Boyutu
F_BINS_ORIG = N_FFT // 2 + 1  # 1025
F_BINS_MODEL = 1024           # 1024

PATCH_FRAMES = 344 # s05 ve s06 ile uyumlu olmalı
STRIDE = PATCH_FRAMES // 2 

MASK_START_SEC = 60.0
MASK_DURATION_SEC = 8.0
INFER_STEPS = 50 

PHASE_SCALE = 0.7

def make_time_mask(T, start, length):
    m = np.zeros(T, dtype=np.float32)
    e = min(T, start+length)
    m[start:e] = 1.0
    return m

def norm_logmag(x, mu, sigma, eps):
    return (np.log10(eps + x) - mu) / sigma

def denorm_logmag(x, mu, sigma, eps):
    return np.maximum((10.0 ** (x * sigma + mu)) - eps, 0.0)

# ===============================
# Core: Inpainting Function
# ===============================
@torch.no_grad()
def inpaint_patch_ddim_safe(model, scheduler, cond_5ch, clean_known_3ch, mask_1ch, device):
    """
    DÜZELTİLMİŞ INPAINTING MANTIĞI:
    - Phase kanallarına (cos, sin) forward process sırasında gürültü eklemiyoruz!
    - Sadece Magnitude gürültüleniyor.
    """
    # Random noise başlangıcı
    x = torch.randn((1, 3, F_BINS_MODEL, PATCH_FRAMES), device=device)
    
    scheduler.set_timesteps(INFER_STEPS, device=device)
    
    # Bilinen bölge için gürültü (sadece mag için lazım olacak)
    known_noise_base = torch.randn_like(clean_known_3ch)

    for t in scheduler.timesteps:
        # 1. Bilinen Bölgeyi Hazırla (Known Region Injection)
        # Mag kanalına gürültü ekle, Phase kanalları (1 ve 2) temiz kalsın!
        known_noisy = clean_known_3ch.clone()
        
        # Sadece Mag (kanal 0) gürültülenir
        noisy_mag = scheduler.add_noise(clean_known_3ch[:, 0:1], known_noise_base[:, 0:1], t)
        known_noisy[:, 0:1] = noisy_mag 
        
        # Cos/Sin (kanal 1,2) olduğu gibi kalır (Clean Phase Injection)
        
        # 2. Maskeleme (Unmasked bölgeleri known_noisy ile değiştir)
        # mask=1 (bilinmeyen), mask=0 (bilinen)
        unmasked = 1.0 - mask_1ch
        x = x * mask_1ch + known_noisy * unmasked
        
        # 3. Model Tahmini
        model_in = torch.cat([x, cond_5ch], dim=1)
        noise_pred = model(model_in, t).sample
        
        # 4. Step
        x = scheduler.step(noise_pred, t, x).prev_sample

    return x

def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    Path(OUT_DIR).mkdir(parents=True, exist_ok=True)

    print("Loading Model...")
    ckpt = torch.load(MODEL_PATH, map_location=device)
    mu, sigma, eps = ckpt['mu'], ckpt['sigma'], ckpt['eps']
    
    model = UNet2DModel(
        sample_size=(F_BINS_MODEL, PATCH_FRAMES),
        in_channels=8, out_channels=3,
        layers_per_block=2,
        block_out_channels=(64, 128, 256, 512),
        down_block_types=("DownBlock2D", "DownBlock2D", "AttnDownBlock2D", "DownBlock2D"),
        up_block_types=("UpBlock2D", "AttnUpBlock2D", "UpBlock2D", "UpBlock2D"),
    ).to(device)
    model.load_state_dict(ckpt['model_state'])
    model.eval()
    
    scheduler = DDIMScheduler(num_train_timesteps=1000)

    print("Loading Audio...")
    song_dir = Path(TEST_SONG_DIR)
    drums, _ = load_wav_mono(song_dir / "drums.wav", SR)
    bass, _ = load_wav_mono(song_dir / "bass.wav", SR)
    vocals, _ = load_wav_mono(song_dir / "vocals.wav", SR)
    other, _ = load_wav_mono(song_dir / "other.wav", SR)

    # STFT & Crop 1025 -> 1024
    def to_spec(wav):
        c = stft_complex(wav, N_FFT, HOP)
        return np.abs(c)[:F_BINS_MODEL, :], np.angle(c)[:F_BINS_MODEL, :]

    mag_d, ph_d = to_spec(drums)
    mag_b, _ = to_spec(bass)
    mag_v, _ = to_spec(vocals)
    mag_o, _ = to_spec(other)
    
    F_dim, T_dim = mag_d.shape # 1024, T

    # Mask Generation
    start_frame = int(round(MASK_START_SEC * SR / HOP))
    mask_len = int(round(MASK_DURATION_SEC * SR / HOP))
    mask_t = make_time_mask(T_dim, start_frame, mask_len)
    
    mag_d_masked = mag_d.copy()
    mag_d_masked[:, mask_t > 0.5] = 0.0

    # Output Buffers
    final_mag = mag_d.copy() # Başlangıçta orijinali kopyala (unmasked korunur)
    final_phase = ph_d.copy()
    
    # Overlap-Add buffers (sadece masked bölge için)
    ola_mag = np.zeros_like(mag_d)
    ola_cos = np.zeros_like(mag_d)
    ola_sin = np.zeros_like(mag_d)
    ola_w = np.zeros((T_dim,), dtype=np.float32)
    
    win = np.hanning(PATCH_FRAMES).astype(np.float32)

    print("Inpainting Loop...")
    # Sliding Window
    starts = range(0, T_dim - PATCH_FRAMES, STRIDE)
    
    for w0 in starts:
        w1 = w0 + PATCH_FRAMES
        
        # Patch Maskesi
        local_mask = mask_t[w0:w1]
        if local_mask.sum() == 0: continue # Maskesiz bölgeyi atla, orijinal kalsın

        # Condition Hazırla
        c_d = norm_logmag(mag_d_masked[:, w0:w1], mu, sigma, eps)
        c_b = norm_logmag(mag_b[:, w0:w1], mu, sigma, eps)
        c_v = norm_logmag(mag_v[:, w0:w1], mu, sigma, eps)
        c_o = norm_logmag(mag_o[:, w0:w1], mu, sigma, eps)
        
        m_2d = np.tile(local_mask[None, :], (F_dim, 1))
        
        cond = np.stack([c_d, c_b, c_v, c_o, m_2d]) # (5, F, T)
        
        # Known Target (Clean) for Injection
        y_mag = norm_logmag(mag_d[:, w0:w1], mu, sigma, eps)
        y_ph = ph_d[:, w0:w1]
        y_cos = np.cos(y_ph)* PHASE_SCALE 
        y_sin = np.sin(y_ph)* PHASE_SCALE 
        clean = np.stack([y_mag, y_cos, y_sin]) # (3, F, T)

        # To Tensor
        cond_t = torch.from_numpy(cond).unsqueeze(0).float().to(device)
        clean_t = torch.from_numpy(clean).unsqueeze(0).float().to(device)
        mask_t_torch = torch.from_numpy(m_2d).unsqueeze(0).unsqueeze(0).float().to(device)

        # Inpaint
        pred = inpaint_patch_ddim_safe(model, scheduler, cond_t, clean_t, mask_t_torch, device)
        pred = pred.squeeze(0).cpu().numpy()

        # OLA Accumulation
        # DÜZELTME: Window sadece maskeli bölgeye etki etmeli, yoksa unmasked sınırları bozulur.
        # Ancak diffusion zaten unmasked'i koruduğu için, tüm patch'i toplamak da güvenlidir.
        # Pürüzsüzlük için tüm patch'i topluyoruz.
        # Mask-aware window: Sadece masked region'da attenuation
        mask_binary = (local_mask > 0.5).astype(np.float32)
        win_masked = win * mask_binary + (1.0 - mask_binary)  # Unmasked = 1.0

        ola_mag[:, w0:w1] += pred[0] * win_masked
        ola_cos[:, w0:w1] += pred[1] * win_masked
        ola_sin[:, w0:w1] += pred[2] * win_masked
        ola_w[w0:w1] += win_masked

    # Normalize OLA
    print("Reconstructing...")
    mask_indices = ola_w > 1e-5
    
    # Sadece işlem gören (maskeli) yerleri güncelle
    # Diğer yerler zaten final_mag içinde orijinal olarak duruyor.
    final_mag[:, mask_indices] = denorm_logmag(ola_mag[:, mask_indices] / ola_w[mask_indices], mu, sigma, eps)
    
    avg_cos = ola_cos[:, mask_indices] / (ola_w[mask_indices] * PHASE_SCALE)
    avg_sin = ola_sin[:, mask_indices] / (ola_w[mask_indices] * PHASE_SCALE)
    final_phase[:, mask_indices] = np.arctan2(avg_sin, avg_cos)

    # 1024 -> 1025 Padding (Sessiz bin ekle)
    final_mag_pad = np.pad(final_mag, ((0, 1), (0, 0)))
    final_phase_pad = np.pad(final_phase, ((0, 1), (0, 0)))

    # Wav
    D = final_mag_pad * np.exp(1j * final_phase_pad)
    wav = librosa.istft(D, hop_length=HOP, win_length=N_FFT)
    
    sf.write(Path(OUT_DIR) / "diffusion_final.wav", wav, SR)
    print("Done!")

if __name__ == "__main__":
    main()