# ============================================================
# s06_train_diffusion.py  (FINAL PROD VERSION)
# Conditional Diffusion for Drum Inpainting (Spec domain)
#
# Target:    [mag_norm, cos(phase)*0.7, sin(phase)*0.7] -> (3, F, T)
# Condition: [drums_masked_norm, bass, vocals, other, mask] -> (5, F, T)
# ============================================================

import os
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, random_split
from diffusers import UNet2DModel, DDPMScheduler
from diffusers.optimization import get_cosine_schedule_with_warmup
from tqdm import tqdm 
# ===============================
# GLOBAL CONFIG
# ===============================
SR = 44100
N_FFT = 2048
HOP = 512

F_TARGET = 1024         # Frequency Bin Count (Cropped from 1025)
PATCH_FRAMES = 344      # Time Frames (Fixed size for Attention stability)

# Training
EPOCHS = 10
BATCH_SIZE = 2       # <--- 2 yerine 1 yap (Bellek tasarrufu)
GRAD_ACCUM = 8       # <--- Batch küçüldüğü için bunu artır (Stabilite için)

LR = 1e-4
WEIGHT_DECAY = 1e-4
VAL_RATIO = 0.05

GRAD_CLIP = 1.0
USE_AMP = True

# Diffusion
NUM_TRAIN_TIMESTEPS = 400

# Loss Weights
MASK_ALPHA = 10.0  # Maskeli (bilinmeyen) bölgeye 10x odaklan

# DÜZELTME 1: Phase Scaling ile dengeli Loss Weight
W_MAG = 1.0      
W_PHASE_MAX = 0.8   # Efektif ağırlık: 0.7(Scale) * 0.7(Weight) ≈ 0.49 (İdeal denge)

# Phase Scaling
PHASE_SCALE = 0.7   # Cos/Sin değerlerini sıkıştırır, stabilite sağlar

# Norm
EPS = 1e-4
STATS_SAMPLES = 1500

# Paths
OUT_DIR = Path("data/checkpoints_diff")
LOG_DIR = Path("data/logs_diffusion")
OUT_DIR.mkdir(parents=True, exist_ok=True)
LOG_DIR.mkdir(parents=True, exist_ok=True)


# ===============================
# HELPERS
# ===============================
def compute_stats_from_Xonly(X_path: Path, eps=1e-4, sample_size=1000):
    print("[Stats] Computing mu/sigma...")
    X = np.load(X_path, mmap_mode="r")
    n = len(X)
    k = min(n, sample_size)
    idxs = np.random.choice(n, k, replace=False)
    vals = []
    for i in idxs:
        # X: (5, F, T) -> Magnitude channels are first 4
        x_mag = np.array(X[i, :4, :F_TARGET, :], dtype=np.float32)
        vals.append(np.log10(eps + x_mag).reshape(-1))
    vals = np.concatenate(vals, axis=0)
    mu = float(vals.mean())
    sigma = float(vals.std() + 1e-6)
    print(f"[Stats] mu={mu:.6f}, sigma={sigma:.6f}")
    return mu, sigma

def get_phase_weight(epoch):
    """Phase Loss Warm-Up Schedule"""
    if epoch < 10:
        return 0.0  # İlk 10 epoch sadece Magnitude öğren (Structure)
    elif epoch < 25:
        # 10-25 arası yavaşça Phase'i devreye sok (Texture)
        return W_PHASE_MAX * (epoch - 10) / 15
    else:
        return W_PHASE_MAX

def channel_weighted_masked_mse(pred_noise, target_noise, mask, alpha=10.0, w_mag=1.0, w_phase=0.5):
    """
    pred_noise: (B, 3, F, T) -> [Mag, Cos, Sin]
    mask: (B, 1, F, T) -> 1=Hole(Unknown), 0=Known
    """
    diff_sq = (pred_noise - target_noise) ** 2
    
    # Kanal Ağırlıkları
    weights = torch.tensor([w_mag, w_phase, w_phase], device=pred_noise.device).view(1, 3, 1, 1)
    weighted_diff = diff_sq * weights
    
    # Maske Ağırlığı
    # Mask=1 (Silinmiş alan) -> Weight = 1 + alpha
    # Mask=0 (Bilinen alan)  -> Weight = 1
    mask_weight = 1.0 + alpha * mask
    
    return torch.mean(weighted_diff * mask_weight)


# ===============================
# DATASET
# ===============================
class DiffusionSpecDataset(Dataset):
    def __init__(self, X_path, Y_path, mu, sigma, eps=1e-4):
        self.X = np.load(X_path, mmap_mode="r")
        self.Y = np.load(Y_path, mmap_mode="r")
        self.n = len(self.X)
        self.mu = mu
        self.sigma = sigma
        self.eps = eps
        print(f"[Dataset] Loaded {self.n} samples")

    def __len__(self):
        return self.n

    def __getitem__(self, idx):
        x = np.array(self.X[idx], dtype=np.float32)
        y = np.array(self.Y[idx], dtype=np.float32)

        # 1. Frekans Kırpma (1025 -> 1024)
        # 2. Zaman Kırpma (344 -> 336)
        x = x[:, :F_TARGET, :PATCH_FRAMES] 
        y = y[:, :F_TARGET, :PATCH_FRAMES]


        assert x.shape == (5, F_TARGET, PATCH_FRAMES), f"X shape mismatch: {x.shape}"
        assert y.shape == (2, F_TARGET, PATCH_FRAMES), f"Y shape mismatch: {y.shape}"

        # Normalize Condition
        x_mag = (np.log10(self.eps + x[:4]) - self.mu) / self.sigma
        
        # MASK CHECK: Dataset builder'da mask 1=Hole olarak üretilmeli.
        # Eğer s05 dosyanızda make_time_mask(..., invert=False) ise 1=Hole'dur.
        x_mask = x[4:5] 
        
        # Normalize Target
        y_mag = (np.log10(self.eps + y[0:1]) - self.mu) / self.sigma
        y_phase = y[1:2]

        # Phase -> Scaled Cos/Sin
        y_cos = np.cos(y_phase) * PHASE_SCALE
        y_sin = np.sin(y_phase) * PHASE_SCALE

        assert -PHASE_SCALE <= y_cos.min() and y_cos.max() <= PHASE_SCALE, \
            f"Cos out of range! [{y_cos.min():.3f}, {y_cos.max():.3f}]"
        assert -PHASE_SCALE <= y_sin.min() and y_sin.max() <= PHASE_SCALE, \
            f"Sin out of range! [{y_sin.min():.3f}, {y_sin.max():.3f}]"

        # Stack
        cond = np.concatenate([x_mag, x_mask], axis=0)          # (5, F, T)
        clean = np.concatenate([y_mag, y_cos, y_sin], axis=0)   # (3, F, T)

        return torch.from_numpy(cond), torch.from_numpy(clean)


# ===============================
# TRAIN MAIN
# ===============================
def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[Init] Device: {device} | Patch: {PATCH_FRAMES}")

    X_path = Path("data/dataset/X_inputs.npy")
    Y_path = Path("data/dataset/Y_targets.npy")
    if not X_path.exists(): raise FileNotFoundError("Dataset missing!")

    mu, sigma = compute_stats_from_Xonly(X_path, eps=EPS, sample_size=STATS_SAMPLES)

    ds = DiffusionSpecDataset(X_path, Y_path, mu, sigma, eps=EPS)
    # YENİ EKLE - QUICK TEST:
    if len(ds) > 2000:
        ds = torch.utils.data.Subset(ds, list(range(2000)))
        print(f"[QUICK TEST] Dataset: 2000 samples")

    n_val = max(1, int(VAL_RATIO * len(ds)))
    train_ds, val_ds = random_split(ds, [len(ds)-n_val, n_val], generator=torch.Generator().manual_seed(42))

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, drop_last=True, num_workers=0, pin_memory=(device=="cuda"))
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=0, pin_memory=(device=="cuda"))

    # Model
    model = UNet2DModel(
        sample_size=(F_TARGET, PATCH_FRAMES), 
        in_channels=8,
        out_channels=3,
        layers_per_block=1,
        block_out_channels=(32, 64, 128, 256),
        #block_out_channels=(64, 128, 256, 512),
        norm_num_groups=4,
        down_block_types=("DownBlock2D", "DownBlock2D", "AttnDownBlock2D", "DownBlock2D"),
        up_block_types=("UpBlock2D", "AttnUpBlock2D", "UpBlock2D", "UpBlock2D"),
    ).to(device)
    
    # --- EKLE ---
    model.enable_gradient_checkpointing() 
    # ------------

    noise_scheduler = DDPMScheduler(num_train_timesteps=NUM_TRAIN_TIMESTEPS, beta_schedule="linear")
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    
    total_steps = len(train_loader) * EPOCHS
    lr_sched = get_cosine_schedule_with_warmup(opt, num_warmup_steps=len(train_loader)*3 , num_training_steps=total_steps)
    scaler = torch.amp.GradScaler("cuda", enabled=USE_AMP and (device=="cuda"))

    with open(LOG_DIR / "training_log_diffusion.csv", "w") as f:
        f.write("epoch,train_loss,val_loss,lr,phase_weight,phase_mae\n")

    best_val = float("inf")
    print(f"[Train] Starting... Scaling: {PHASE_SCALE}, Max Phase W: {W_PHASE_MAX}")

    for ep in range(EPOCHS):
        model.train()
        tr_loss_sum = 0.0
        
        # Train Loop için değişken ağırlık
        current_w_phase = get_phase_weight(ep)
        # --- DEĞİŞİKLİK BURADA: TQDM Progress Bar Eklendi ---
        pbar = tqdm(train_loader, desc=f"Ep {ep+1}/{EPOCHS}")
        
        for step, (cond, clean) in enumerate(pbar):
            cond, clean = cond.to(device), clean.to(device)
            # mask = cond[:, 4:5]
            mask = cond[:, 4:5].float()
            noise = torch.randn_like(clean)
            bs = clean.shape[0]
            # t_min = NUM_TRAIN_TIMESTEPS // 4   # %25 sonrası
            timesteps = torch.randint(0, NUM_TRAIN_TIMESTEPS, (bs,), device=device).long()
            noisy_clean = noise_scheduler.add_noise(clean, noise, timesteps)

            model_in = torch.cat([noisy_clean, cond], dim=1)

            with torch.amp.autocast(device_type="cuda", enabled=scaler.is_enabled()):
                noise_pred = model(model_in, timesteps).sample
                
                loss = channel_weighted_masked_mse(
                    noise_pred, noise, mask, 
                    alpha=MASK_ALPHA, 
                    w_mag=W_MAG, 
                    w_phase=current_w_phase
                )
                loss = loss / GRAD_ACCUM

            scaler.scale(loss).backward()
            
            # Loss'u loglamak için geri büyüt
            current_loss = loss.item() * GRAD_ACCUM
            tr_loss_sum += current_loss
            
            # Gradient accumulation check
            is_accum_step = (step + 1) % GRAD_ACCUM == 0
            is_last_step = (step + 1) == len(train_loader)

            if is_accum_step or is_last_step:
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
                scaler.step(opt)
                scaler.update()
                lr_sched.step()
                opt.zero_grad()
            
            # Progress Bar'ı güncelle (Her adımda loss yazar!)
            pbar.set_postfix({"loss": f"{current_loss:.4f}", "lr": f"{lr_sched.get_last_lr()[0]:.2e}"})

        # ... (Döngü bittikten sonraki validation ve save kısımları AYNI kalsın) ...
        tr_loss = tr_loss_sum / len(train_loader)
        
        # Validation
        model.eval()
        va_loss_sum = 0.0
        phase_mae_sum = 0.0

        with torch.no_grad():
            with torch.amp.autocast(device_type="cuda", enabled=scaler.is_enabled()):
                for cond, clean in val_loader:
                    # cond, clean = cond.to(device)
                    cond = cond.to(device)
                    clean = clean.to(device)
                    # mask = cond[:, 4:5]
                    mask = cond[:, 4:5].float()
                    noise = torch.randn_like(clean)
                    bs = clean.shape[0]
                    # t_min = NUM_TRAIN_TIMESTEPS // 4   # %25 sonrası
                    timesteps = torch.randint(0, NUM_TRAIN_TIMESTEPS, (bs,), device=device).long()                    
                    noisy_clean = noise_scheduler.add_noise(clean, noise, timesteps)
                    model_in = torch.cat([noisy_clean, cond], dim=1)
                    noise_pred = model(model_in, timesteps).sample
                    
                    # DÜZELTME 2: Validation loss sabit ağırlıkla hesaplanır
                    loss = channel_weighted_masked_mse(
                        noise_pred, noise, mask, 
                        alpha=MASK_ALPHA, 
                        w_mag=W_MAG, 
                        w_phase=W_PHASE_MAX # Sabit!
                    )
                    va_loss_sum += loss.item()

                    # Phase-specific error (Son 2 kanal)
                    phase_pred = noise_pred[:, 1:3]  # Cos, Sin
                    phase_target = noise[:, 1:3]
                    phase_mae = torch.mean(torch.abs(phase_pred - phase_target) * mask)
                    phase_mae_sum += phase_mae.item()

        va_loss = va_loss_sum / len(val_loader)
        lr_now = opt.param_groups[0]["lr"]
        avg_phase_mae = phase_mae_sum / len(val_loader)
        print(f"Ep {ep+1:02d} | Tr: {tr_loss:.5f} | Va: {va_loss:.5f} | PhaseW: {current_w_phase:.2f} | Phase-Mae: {avg_phase_mae:.5f}")

        with open(LOG_DIR / "training_log_diffusion.csv", "a") as f:
            f.write(f"{ep+1},{tr_loss:.6e},{va_loss:.6e},{lr_now:.3e},{current_w_phase:.3f},{avg_phase_mae:.5f}\n")

        # Save Best
        if va_loss < best_val:
            best_val = va_loss
            torch.save({
                "model_state": model.state_dict(),
                "mu": mu, "sigma": sigma, "eps": EPS,
                "config": {"F_TARGET": F_TARGET, "PATCH_FRAMES": PATCH_FRAMES, "PHASE_SCALE": PHASE_SCALE}
            }, OUT_DIR / "diffusion_drums_best.pt")
            print("  -> Saved BEST")
        
        # Save Last
        torch.save({
            "model_state": model.state_dict(),
            "mu": mu, "sigma": sigma, "eps": EPS,
            "config": {"F_TARGET": F_TARGET, "PATCH_FRAMES": PATCH_FRAMES, "PHASE_SCALE": PHASE_SCALE}
        }, OUT_DIR / "diffusion_drums_last.pt")

if __name__ == "__main__":
    main()