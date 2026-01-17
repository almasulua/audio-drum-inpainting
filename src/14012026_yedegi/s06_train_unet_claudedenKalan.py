import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset, random_split

from src.model_unet import UNet
import torch.nn.functional as F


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


# ==========================================
# LOSS FONKSİYONLARI
# ==========================================
def masked_freq_weighted_loss(pred, target, mask, alpha=10.0):
    B, C, F, T = pred.shape
    w_mask = 1.0 + alpha * mask
    
    freq_hz = torch.linspace(0, 22050, steps=F, device=pred.device)
    freq_w = torch.ones(F, device=pred.device)
    mask_freq = (freq_hz >= 100) & (freq_hz <= 5000)
    freq_w[mask_freq] = 2.0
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
    return l_main + 0.5 * l_trans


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
# MAIN
# ==========================================
def main():
    # Config
    epochs = 30
    batch_size = 16  # Azaltabilirsiniz: 8 veya 4
    lr = 1e-3
    val_ratio = 0.05
    
    USE_AUGMENTATION = True
    augment_prob = 0.5

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("Using device:", device)
    print(f"Augmentation: {'ENABLED' if USE_AUGMENTATION else 'DISABLED'}")

    # Dataset paths
    X_path = Path("data/dataset/train/X.npy")
    Y_path = Path("data/dataset/train/Y.npy")
    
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
    model = UNet(in_ch=5, out_ch=1).to(device)
    
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=3
    )

    use_amp = (device == "cuda")
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp)

    out_dir = Path("data/checkpoints")
    out_dir.mkdir(parents=True, exist_ok=True)
    best_val = float("inf")

    # Training loop
    print(f"\nStarting training: {n_train} train, {n_val} val samples")
    
    for ep in range(epochs):
        model.train()
        tr_loss = 0.0

        for batch_idx, (xb, yb) in enumerate(train_loader):
            xb = xb.to(device, non_blocking=True)
            yb = yb.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)

            with torch.cuda.amp.autocast(enabled=use_amp):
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
        with torch.no_grad():
            for xb, yb in val_loader:
                xb = xb.to(device, non_blocking=True)
                yb = yb.to(device, non_blocking=True)
                pred = model(xb)
                mask = xb[:, 4:5, :, :]
                loss = combined_loss(pred, yb, mask)
                va_loss += loss.item()
        va_loss /= len(val_loader)

        scheduler.step(va_loss)

        print(f"Epoch {ep+1:02d}/{epochs} | train={tr_loss:.6f} | val={va_loss:.6f}")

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


if __name__ == "__main__":
    main()