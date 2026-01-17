import matplotlib.pyplot as plt 
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset, random_split

from src.model_unet import UNet, UNetWithAttention
import torch.nn.functional as F

# ===============================
# Global audio parameters
# ===============================
SR = 44100
N_FFT = 2048
HOP = 512

# ===============================
# HF validation band definition
# ===============================
HF_MIN_HZ = 6000
HF_MAX_HZ = 12000

# ==========================================
# LAZY LOADING DATASET (BELLEK TASARRUFU)
# ==========================================
class LazyAugmentedDataset(Dataset):
    """
    Dataset'i tamamını belleğe yüklemek yerine,
    her __getitem__ çağrısında disk'ten okuyor.
    """
    def __init__(self, X_path, Y_path, mu, sigma, eps, augment_prob=0.5):
        """
        X_path, Y_path: .npy dosya yolları
        mu, sigma, eps: normalizasyon parametreleri
        """
        self.X_path = X_path
        self.Y_path = Y_path
        self.mu = mu
        self.sigma = sigma
        self.eps = eps
        self.augment_prob = augment_prob
        
        # Sadece dataset boyutunu öğren (belleğe yükleme)
        self.X_mmap = np.load(X_path, mmap_mode='r')  # Memory-mapped
        self.Y_mmap = np.load(Y_path, mmap_mode='r')
        self.length = len(self.X_mmap)
        
        print(f"LazyDataset initialized with {self.length} samples")
        print(f"  X shape: {self.X_mmap.shape}, Y shape: {self.Y_mmap.shape}")
    
    def __len__(self):
        return self.length
    
    def __getitem__(self, idx):
        # Disk'ten sadece bu index'i oku
        x = np.array(self.X_mmap[idx], dtype=np.float32)
        y = np.array(self.Y_mmap[idx], dtype=np.float32)
        
        # Mask channel'ı ayır
        mask_ch = x[4:5]
        x_mag = x[:4]
        
        # Normalizasyon (eğitim sırasında yapılmış olanı kopyala)
        x_mag = np.log10(self.eps + x_mag)
        y = np.log10(self.eps + y)
        
        x_mag = (x_mag - self.mu) / self.sigma
        y = (y - self.mu) / self.sigma
        
        # Augmentation
        if np.random.rand() < self.augment_prob:
            # SpecAugment
            if np.random.rand() < 0.4:
                x_mag = spec_augment(x_mag, freq_mask_param=8, time_mask_param=15)
            
            # Gain
            if np.random.rand() < 0.3:
                gain = np.random.uniform(0.9, 1.1)
                x_mag = x_mag * gain
                y = y * gain
            
            # Noise
            if np.random.rand() < 0.2:
                x_mag = add_noise(x_mag, noise_level=0.003)
        
        # Mask ile birleştir
        x = np.concatenate([x_mag, mask_ch], axis=0)
        
        return torch.from_numpy(x), torch.from_numpy(y)


# ==========================================
# AUGMENTATION FONKSİYONLARI
# ==========================================
def spec_augment(mag, freq_mask_param=10, time_mask_param=20, n_freq_masks=1, n_time_masks=1):
    C, F, T = mag.shape
    mag_aug = mag.copy()
    
    for _ in range(n_freq_masks):
        f_width = np.random.randint(1, min(freq_mask_param, F//4))
        f_start = np.random.randint(0, max(1, F - f_width))
        mag_aug[:, f_start:f_start+f_width, :] *= 0.5
    
    for _ in range(n_time_masks):
        t_width = np.random.randint(1, min(time_mask_param, T//4))
        t_start = np.random.randint(0, max(1, T - t_width))
        mag_aug[:, :, t_start:t_start+t_width] *= 0.5
    
    return mag_aug


def add_noise(mag, noise_level=0.005):
    noise = np.random.randn(*mag.shape).astype(np.float32) * noise_level * np.std(mag)
    return mag + noise




def hf_bin_range(sr, n_fft):
    freqs = np.linspace(0, sr / 2, n_fft // 2 + 1)
    fmin = np.searchsorted(freqs, HF_MIN_HZ)
    fmax = np.searchsorted(freqs, HF_MAX_HZ)
    return fmin, fmax

def hf_mae_masked(pred, target, mask, sr=44100, n_fft=2048):
    """
    pred, target, mask: (B, 1, F, T)
    """
    fmin, fmax = hf_bin_range(sr, n_fft)

    # HF band slice
    pred_hf = pred[:, :, fmin:fmax, :]
    tgt_hf  = target[:, :, fmin:fmax, :]
    mask_hf = mask[:, :, fmin:fmax, :]

    diff = torch.abs(pred_hf - tgt_hf)

    # only masked region
    weighted = diff * mask_hf
    denom = torch.sum(mask_hf) + 1e-8

    return torch.sum(weighted) / denom

def hf_energy_recall(pred, target, mask, sr=44100, n_fft=2048):
    fmin, fmax = hf_bin_range(sr, n_fft)

    pred_hf = pred[:, :, fmin:fmax, :]
    tgt_hf  = target[:, :, fmin:fmax, :]
    mask_hf = mask[:, :, fmin:fmax, :]

    # energy = sum(|X|^2)
    pred_energy = torch.sum((pred_hf ** 2) * mask_hf) + 1e-8
    tgt_energy  = torch.sum((tgt_hf ** 2) * mask_hf) + 1e-8

    return pred_energy / tgt_energy


def lf_mae(pred, target, sr=SR, n_fft=N_FFT, hf_min_hz=HF_MIN_HZ):
    """
    Low-frequency MAE: HF band altındaki hata
    """
    freqs = np.linspace(0, sr / 2, n_fft // 2 + 1)
    hf_start = np.searchsorted(freqs, hf_min_hz)

    pred_lf = pred[:, :, :hf_start, :]
    tgt_lf  = target[:, :, :hf_start, :]

    return torch.mean(torch.abs(pred_lf - tgt_lf))

# ==========================================
# LOSS FONKSİYONLARI
# ==========================================
def masked_freq_weighted_loss(pred, target, mask, alpha=10.0):
    """
    IMPROVED : Extended high-frequency weighting to 20 kHz
    """
    B, C, F, T = pred.shape
    w_mask = 1.0 + alpha * mask
    
    # Frequency weighting: emphasize drum-relevant bands
    freq_hz = torch.linspace(0, 22050, steps=F, device=pred.device)
    freq_w = torch.ones(F, device=pred.device)


    # mask_freq = (freq_hz >= 100) & (freq_hz <= 5000)
    # freq_w[mask_freq] = 2.0

    # Low-freq punch: 60-200 Hz (kick)
    mask_low = (freq_hz >= 60) & (freq_hz <= 200)
    freq_w[mask_low] = 2.5

    # Mid-freq attack: 200-5000 Hz (snare, toms)
    mask_mid = (freq_hz > 200) & (freq_hz <= 5000)
    freq_w[mask_mid] = 2.0

    # UPDATED: High-freq emphasis for cymbals/hi-hats
    mask_high = (freq_hz > 5000) & (freq_hz <= 20000)
    freq_w[mask_high] = 3.0  # Stronger emphasis on high freqs

    freq_w = freq_w.view(1, 1, F, 1)
    
    w = w_mask * freq_w
    return torch.mean(torch.abs(pred - target) * w)


def transient_loss(pred, target):
    dp = torch.diff(pred, dim=-1)
    dt = torch.diff(target, dim=-1)
    return torch.mean(torch.abs(dp - dt))


def combined_loss(pred, target, mask):
    l_main = masked_freq_weighted_loss(pred, target, mask, alpha=10.0)
    l_trans = transient_loss(pred, target)
    l_hf = high_freq_loss(pred, target)
    return l_main + 0.5 * l_trans + 0.7 * l_hf

def high_freq_loss(pred, target, sr=SR,n_fft=N_FFT):
    """
    NEW: Explicit high-frequency reconstruction loss
    """
    fmin, fmax = hf_bin_range(sr, n_fft)
    pred_hf = pred[:, :, fmin:fmax, :]
    target_hf = target[:, :, fmin:fmax, :]
    return torch.mean(torch.abs(pred_hf - target_hf))


# ==========================================
# NORMALIZASYON PARAMETRELERİNİ HESAPLA
# ==========================================
def compute_normalization_params(X_path, Y_path, eps=1e-4, sample_size=1000):
    """
    Tüm dataset'i belleğe yüklemeden normalizasyon parametrelerini hesapla.
    sample_size kadar örnek üzerinden tahmin et.
    """
    print("Computing normalization parameters...")
    
    X_mmap = np.load(X_path, mmap_mode='r')
    Y_mmap = np.load(Y_path, mmap_mode='r')
    
    n_samples = min(sample_size, len(X_mmap))
    indices = np.random.choice(len(X_mmap), n_samples, replace=False)
    
    # Sample üzerinden hesapla
    X_samples = []
    Y_samples = []
    
    for idx in indices:
        x = np.array(X_mmap[idx], dtype=np.float32)
        y = np.array(Y_mmap[idx], dtype=np.float32)
        
        x_mag = x[:4]  # İlk 4 channel (stems)
        
        x_mag = np.log10(eps + x_mag)
        y = np.log10(eps + y)
        
        X_samples.append(x_mag)
        Y_samples.append(y)
    
    X_samples = np.array(X_samples)
    Y_samples = np.array(Y_samples)
    
    # Tüm data üzerinden mu ve sigma
    all_data = np.concatenate([X_samples.flatten(), Y_samples.flatten()])
    mu = float(all_data.mean())
    sigma = float(all_data.std() + 1e-6)
    
    print(f"  mu={mu:.6f}, sigma={sigma:.6f} (computed from {n_samples} samples)")
    
    return mu, sigma

# ==========================================
# RAPOR İÇİN GRAFİK ÇİZME FONKSİYONU
# ==========================================
def plot_training_history(csv_path, out_dir):
    """
    CSV log dosyasını okur ve rapor için 3 farklı grafik üretir.
    Pandas gerektirmez, numpy kullanır.
    """
    try:
        # CSV'yi numpy ile oku (başlığı atla)
        # Sütunlar: epoch, train_loss, val_loss, hf_mae, hf_recall, lr
        data = np.loadtxt(csv_path, delimiter=",", skiprows=1)
        

        # Veri boyutu kontrolü (tek epoch varsa shape (9,) olabilir)
        if data.ndim == 1:
            data = data.reshape(1, -1)


        epochs = data[:, 0]
        train_loss = data[:, 1]
        val_loss = data[:, 2]
        hf_mae = data[:, 3]
        hf_recall = data[:, 4]
        lf_mae_v = data[:, 5]
        hf_lf_ratio = data[:, 6]
        mask_sec = data[:, 7]
        masked_loss = data[:, 8]
        unmasked_loss = data[:, 9]
        masked_ratio = data[:, 10]
        lrs = data[:, 11]


        out_dir = Path(out_dir)

        # GRAFİK 1: Loss Curve (Eğitim vs Doğrulama)
        plt.figure(figsize=(10, 6))
        plt.plot(epochs, train_loss, label='Train Loss', linewidth=2)
        plt.plot(epochs, val_loss, label='Validation Loss', linewidth=2, linestyle='--')
        plt.title('Training and Validation Loss')
        plt.xlabel('Epochs')
        plt.ylabel('Loss')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.savefig(out_dir / "plot_loss.png", dpi=300)
        plt.close()

        # GRAFİK 2: High Frequency Metrics (En önemlisi bu!)
        fig, ax1 = plt.subplots(figsize=(10, 6))

        color = 'tab:red'
        ax1.set_xlabel('Epochs')
        ax1.set_ylabel('HF MAE (Lower is better)', color=color)
        ax1.plot(epochs, hf_mae, color=color, label='HF MAE', linewidth=2)
        ax1.tick_params(axis='y', labelcolor=color)

        ax2 = ax1.twinx()  # İkinci y ekseni
        color = 'tab:blue'
        ax2.set_ylabel('HF Energy Recall (Higher is better)', color=color)
        ax2.plot(epochs, hf_recall, color=color, label='HF Recall', linewidth=2, linestyle='--')
        ax2.tick_params(axis='y', labelcolor=color)

        plt.title('High Frequency Reconstruction Performance')
        fig.tight_layout()
        plt.savefig(out_dir / "plot_hf_metrics.png", dpi=300)
        plt.close()

        # GRAFİK 3: Learning Rate
        plt.figure(figsize=(10, 4))
        plt.plot(epochs, lrs, color='purple', linewidth=2)
        plt.title('Learning Rate Schedule')
        plt.xlabel('Epochs')
        plt.ylabel('Learning Rate')
        plt.grid(True, alpha=0.3)
        plt.savefig(out_dir / "plot_lr.png", dpi=300)
        plt.close()

        # GRAFİK 4: LR vs Validation Loss
        plt.figure(figsize=(8, 6))
        plt.plot(lrs, val_loss, marker='o', linewidth=2)
        plt.title('Learning Rate vs Validation Loss')
        plt.xlabel('Learning Rate')
        plt.ylabel('Validation Loss')
        plt.grid(True, alpha=0.3)
        plt.savefig(out_dir / "plot_lr_vs_valloss.png", dpi=300)
        plt.close()


        # GRAFİK 5: Mask Duration vs HF-MAE
        plt.figure(figsize=(8, 6))
        plt.scatter(mask_sec, hf_mae, s=30)
        plt.title('Mask Duration vs HF-MAE (masked region)')
        plt.xlabel('Average Mask Duration per Epoch (sec)')
        plt.ylabel('HF-MAE (lower is better)')
        plt.grid(True, alpha=0.3)
        plt.savefig(out_dir / "plot_masksec_vs_hfmae.png", dpi=300)
        plt.close()

        # GRAFİK 5: Val_Loss vs Mask Duration
        plt.figure(figsize=(8, 6))
        plt.scatter(mask_sec, val_loss, s=30)
        plt.title('Mask Duration vs Validation Loss')
        plt.xlabel('Average Mask Duration per Epoch (sec)')
        plt.ylabel('Validation Loss')
        plt.grid(True, alpha=0.3)
        plt.savefig(out_dir / "plot_masksec_vs_valloss.png", dpi=300)
        plt.close()

        print(f"\n[RAPOR] Grafikler şuraya kaydedildi: {out_dir}")
        print(" -> plot_loss.png")
        print(" -> plot_hf_metrics.png")
        print(" -> plot_lr.png")

    except Exception as e:
        print(f"Grafik çizilirken hata oluştu: {e}")



# ==========================================
# MAIN
# ==========================================
def main():
    # Config
    epochs = 40
    batch_size = 2  # Azaltabilirsiniz: 8 veya 4
    lr = 1e-3
    val_ratio = 0.05
    
    USE_AUGMENTATION = False
    augment_prob = 0.5

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("Using device:", device)

    # Speed hint (safe for fixed input sizes)
    if device == "cuda":
        torch.backends.cudnn.benchmark = True

    print(f"Augmentation: {'ENABLED' if USE_AUGMENTATION else 'DISABLED'}")

    # # Dataset paths
    # X_path = Path("data/dataset/train/X.npy")
    # Y_path = Path("data/dataset/train/Y.npy")

    X_path = Path("data/dataset/X_inputs.npy")
    Y_path = Path("data/dataset/Y_targets.npy")


    if not X_path.exists() or not Y_path.exists():
        raise FileNotFoundError("Dataset not found in data/dataset/train/")

    # ==========================================
    # ÖNEMLİ: Normalizasyon parametrelerini hesapla
    # (Tüm dataset'i yüklemeden)
    # ==========================================
    EPS = 1e-4
    mu, sigma = compute_normalization_params(X_path, Y_path, eps=EPS, sample_size=1000)

    # ==========================================
    # Lazy Loading Dataset
    # ==========================================
    dataset = LazyAugmentedDataset(
        X_path, 
        Y_path, 
        mu=mu, 
        sigma=sigma, 
        eps=EPS,
        augment_prob=augment_prob if USE_AUGMENTATION else 0.0
    )

    # Train/Val split
    n_total = len(dataset)
    n_val = max(1, int(val_ratio * n_total))
    n_train = n_total - n_val
    
    train_ds, val_ds = random_split(
        dataset, 
        [n_train, n_val], 
        generator=torch.Generator().manual_seed(42)
    )

    train_loader = DataLoader(
        train_ds, 
        batch_size=batch_size, 
        shuffle=True, 
        drop_last=True,
        num_workers=0,  # Windows'ta çok yüksek tutmayın
        pin_memory=True if device == "cuda" else False
    )
    val_loader = DataLoader(
        val_ds, 
        batch_size=batch_size, 
        shuffle=False,
        num_workers=0,
        pin_memory=True if device == "cuda" else False
    )

    # Model
    model = UNetWithAttention(in_ch=5, out_ch=1).to(device)
    print("Initializing UNetWithAttention...")

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=3
    )

    use_amp = (device == "cuda")
    scaler = torch.amp.GradScaler('cuda', enabled=use_amp)

    out_dir = Path("data/checkpoints")
    out_dir.mkdir(parents=True, exist_ok=True)
    best_val = float("inf")


    # ===============================
    # CSV LOGGING (FOR REPORTING)
    # ===============================
    log_path = Path("data/logs")
    log_path.mkdir(parents=True, exist_ok=True)

    csv_file = log_path / "training_log.csv"
    with open(csv_file, "w") as f:
        f.write(
            "epoch,train_loss,val_loss,"
            "hf_mae,hf_recall,lf_mae,hf_lf_ratio,"
            "mask_sec,"
            "masked_loss,unmasked_loss,masked_ratio,"
            "lr\n"
        )

    # Training loop
    print(f"\nStarting training: {n_train} train, {n_val} val samples")
    
    for ep in range(epochs):
        # ===============================
        # HF / LF loss trackers
        # ===============================
        lf_loss_sum = 0.0


        model.train()
        tr_loss = 0.0

        # ===============================
        # Masked / Unmasked loss trackers
        # ===============================
        masked_loss_sum = 0.0
        unmasked_loss_sum = 0.0
        masked_ratio_sum = 0.0


        for batch_idx, (xb, yb) in enumerate(train_loader):
            xb = xb.to(device, non_blocking=True)
            yb = yb.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)

            with torch.amp.autocast(device_type='cuda', enabled=use_amp):
                pred = model(xb)
                mask = xb[:, 4:5, :, :]
                loss = combined_loss(pred, yb, mask)

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()

            tr_loss += loss.item()
            
            # Progress
            if (batch_idx + 1) % 50 == 0:
                print(f"  Batch {batch_idx+1}/{len(train_loader)}, Loss: {loss.item():.6f}")

        tr_loss /= len(train_loader)

        # Validation
        model.eval()
        va_loss = 0.0

        # ===============================
        # HF validation metrics (INIT)
        # ===============================
        hf_mae_sum = 0.0
        hf_recall_sum = 0.0
        hf_count = 0
        
        mask_sec_sum = 0.0

        with torch.no_grad():
            # FIXED: Add autocast to validation for numeric stability consistency
            with torch.amp.autocast(device_type='cuda', enabled=use_amp):
                for xb, yb in val_loader:
                    xb = xb.to(device, non_blocking=True)
                    yb = yb.to(device, non_blocking=True)
                    pred = model(xb)
                    mask = xb[:, 4:5, :, :]
                    loss = combined_loss(pred, yb, mask)
                    va_loss += loss.item()

                    # --- mask duration (seconds) estimate ---
                    # mask: (B,1,F,T)
                    mask_bin = (mask > 0.5).float()          # threshold (because smoothing)
                    mask_t = mask_bin.mean(dim=2)            # (B,1,T)  average over frequency
                    mask_frames = mask_t.sum(dim=-1)         # (B,1)    number of masked frames (approx)
                    mask_sec = mask_frames.mean() * (HOP / SR)  # scalar: average seconds in batch
                    mask_sec_sum += mask_sec.item()

                    # -------------------------------
                    # HF validation metrics
                    # -------------------------------
                    hf_mae = hf_mae_masked(pred, yb, mask, SR, N_FFT)
                    hf_recall = hf_energy_recall(pred, yb, mask, SR, N_FFT)

                    lf_l = lf_mae(pred, yb)
                    lf_loss_sum += lf_l.item()

                    hf_mae_sum += hf_mae.item()
                    hf_recall_sum += hf_recall.item()
                    hf_count += 1

                    # -------------------------------
                    # Masked vs Unmasked losses
                    # -------------------------------
                    masked_area = mask
                    unmasked_area = 1.0 - mask

                    masked_l = torch.mean(torch.abs(pred - yb) * masked_area)
                    unmasked_l = torch.mean(torch.abs(pred - yb) * unmasked_area)

                    masked_loss_sum += masked_l.item()
                    unmasked_loss_sum += unmasked_l.item()
                    masked_ratio_sum += torch.mean(masked_area).item()

        va_loss /= len(val_loader)
        avg_hf_mae = hf_mae_sum / max(hf_count, 1)
        avg_hf_recall = hf_recall_sum / max(hf_count, 1)

        avg_lf_mae = lf_loss_sum / max(hf_count, 1)
        hf_lf_ratio = avg_hf_mae / (avg_lf_mae + 1e-8)

        avg_mask_sec = mask_sec_sum / max(hf_count, 1)

        avg_masked_loss = masked_loss_sum / max(hf_count, 1)
        avg_unmasked_loss = unmasked_loss_sum / max(hf_count, 1)
        avg_masked_ratio = masked_ratio_sum / max(hf_count, 1)

        scheduler.step(va_loss)

        print(
            f"Epoch {ep+1:02d}/{epochs} | "
            f"train={tr_loss:.6f} | "
            f"val={va_loss:.6f} | "
            f"HF-MAE={avg_hf_mae:.4e} | "
            f"LF-MAE={avg_lf_mae:.4e} | "
            f"HF/LF={hf_lf_ratio:.2f} | "
            f"HF-Recall={avg_hf_recall:.3f} | "
            f"Masked-L={avg_masked_loss:.4e} | "
            f"Unmasked-L={avg_unmasked_loss:.4e} |"
        )
        
        # ===============================
        # WRITE CSV LOG (PER EPOCH)
        # ===============================
        current_lr = optimizer.param_groups[0]["lr"]

        with open(csv_file, "a") as f:
            f.write(
                f"{ep+1},"
                f"{tr_loss:.6e},"
                f"{va_loss:.6e},"
                f"{avg_hf_mae:.6e},"
                f"{avg_hf_recall:.6f},"
                f"{avg_lf_mae:.6e},"
                f"{hf_lf_ratio:.3f},"
                f"{avg_mask_sec:.6f},"
                f"{avg_masked_loss:.6e},"
                f"{avg_unmasked_loss:.6e},"
                f"{avg_masked_ratio:.3f},"
                f"{current_lr:.3e}\n"
            )

        # Save best
        if va_loss < best_val:
            best_val = va_loss
            ckpt = {
                "model_state": model.state_dict(),
                "mu": mu,
                "sigma": sigma,
                "eps": EPS,
                "epoch": ep + 1,
                "val_loss": va_loss,
            }
            torch.save(ckpt, out_dir / "unet_drums_best.pt")
            print(f"  -> saved best (val={va_loss:.6f})")

    print("\n✓ Training complete!")
    
    
    print("Generating report plots...")
    plot_training_history(csv_file, log_path)
    # --------------------------

if __name__ == "__main__":
    main()