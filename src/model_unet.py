import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

class DoubleConv(nn.Module):
    """(Conv -> BN -> ReLU) * 2 with 'same' padding."""
    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),

            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.net(x)

class AttentionBlock(nn.Module):
    """
    Attention mechanism for skip connections
    """
    def __init__(self, F_g, F_l, F_int):
        super().__init__()
        self.W_g = nn.Sequential(
            nn.Conv2d(F_g, F_int, kernel_size=1, stride=1, padding=0, bias=True),
            nn.BatchNorm2d(F_int)
        )
        
        self.W_x = nn.Sequential(
            nn.Conv2d(F_l, F_int, kernel_size=1, stride=1, padding=0, bias=True),
            nn.BatchNorm2d(F_int)
        )
        
        self.psi = nn.Sequential(
            nn.Conv2d(F_int, 1, kernel_size=1, stride=1, padding=0, bias=True),
            nn.BatchNorm2d(1),
            nn.Sigmoid()
        )
        
        self.relu = nn.ReLU(inplace=True)
        
    def forward(self, g, x):
        """
        g: gating signal (decoder)
        x: skip connection (encoder)
        """
        g1 = self.W_g(g)
        x1 = self.W_x(x)
        psi = self.relu(g1 + x1)
        psi = self.psi(psi)
        
        return x * psi
    

class AttentionGate(nn.Module):
    """
    Checkpoint ile uyumlu Attention Gate yapısı.
    Anahtarlar (W_g, W_x, psi) checkpoint ile birebir eşleşmeli.
    """
    def __init__(self, F_g, F_l, F_int):
        super().__init__()
        self.W_g = nn.Sequential(
            nn.Conv2d(F_g, F_int, kernel_size=1, stride=1, padding=0, bias=True),
            nn.BatchNorm2d(F_int),
        )
        self.W_x = nn.Sequential(
            nn.Conv2d(F_l, F_int, kernel_size=1, stride=1, padding=0, bias=True),
            nn.BatchNorm2d(F_int),
        )
        self.psi = nn.Sequential(
            nn.Conv2d(F_int, 1, kernel_size=1, stride=1, padding=0, bias=True),
            nn.BatchNorm2d(1),
            nn.Sigmoid(),
        )
        self.relu = nn.ReLU(inplace=True)

    def forward(self, g, x):
        # g: gating signal (from decoder), x: skip connection (from encoder)
        g1 = self.W_g(g)
        x1 = self.W_x(x)
        psi = self.relu(g1 + x1)
        psi = self.psi(psi)
        return x * psi


class UNetWithAttention(nn.Module):
    """
    U-Net with Attention for spectrogram inpainting
    """
    def __init__(self, in_ch=5, out_ch=1, base=32):
        super().__init__()

        # Encoder
        self.enc1 = DoubleConv(in_ch, base)          # 32
        self.enc2 = DoubleConv(base, base * 2)       # 64
        self.enc3 = DoubleConv(base * 2, base * 4)   # 128
        self.enc4 = DoubleConv(base * 4, base * 8)   # 256

        self.pool = nn.MaxPool2d(2)

        # Bottleneck
        self.mid = DoubleConv(base * 8, base * 16)   # 512

        # Decoder (upsample + conv)
        self.up4 = nn.ConvTranspose2d(base * 16, base * 8, kernel_size=2, stride=2) # 512->256
        self.dec4 = DoubleConv(base * 16, base * 8)

        self.up3 = nn.ConvTranspose2d(base * 8, base * 4, kernel_size=2, stride=2)  # 256->128
        self.dec3 = DoubleConv(base * 8, base * 4)

        self.up2 = nn.ConvTranspose2d(base * 4, base * 2, kernel_size=2, stride=2)  # 128->64
        self.dec2 = DoubleConv(base * 4, base * 2)

        self.up1 = nn.ConvTranspose2d(base * 2, base, kernel_size=2, stride=2)      # 64->32
        self.dec1 = DoubleConv(base * 2, base)

        # --- DUZELTME BURADA ---
        # Attention Blocks: F_g (gating) kanalları upsample çıkışına (u) eşit olmalı.
        # Örn: up4 çıkışı base*8 (256), bu yüzden F_g=base*8 olmalı.
        
        self.att4 = AttentionGate(F_g=base*8, F_l=base*8, F_int=base*4)
        self.att3 = AttentionGate(F_g=base*4, F_l=base*4, F_int=base*2)
        self.att2 = AttentionGate(F_g=base*2, F_l=base*2, F_int=base)
        self.att1 = AttentionGate(F_g=base,   F_l=base,   F_int=max(1, base//2))
        
        self.out = nn.Conv2d(base, out_ch, kernel_size=1)

    

    @staticmethod
    def _pad_to_multiple_of_16(x):
        """
        Pads input so that H and W are multiples of 16
        """
        h, w = x.shape[-2], x.shape[-1]
        target_h = ((h - 1) // 16 + 1) * 16
        target_w = ((w - 1) // 16 + 1) * 16

        pad_h = target_h - h
        pad_w = target_w - w

        x_padded = F.pad(x, (0, pad_w, 0, pad_h))
        return x_padded, (h, w)

    @staticmethod
    def _match_size(src, ref):
        """
        Ensure src has same H,W as ref
        """
        if src.shape[-2:] == ref.shape[-2:]:
            return src
        return F.interpolate(src, size=ref.shape[-2:], mode="bilinear", align_corners=False)

    def forward(self, x):
        # Dynamic padding
        x_pad, (h0, w0) = self._pad_to_multiple_of_16(x)

        # Encoder
        d1 = self.enc1(x_pad)
        d2 = self.enc2(self.pool(d1))
        d3 = self.enc3(self.pool(d2))
        d4 = self.enc4(self.pool(d3))

        # Bottleneck
        m = self.mid(self.pool(d4))

        # Decoder with attention
        # Decoder akışını güncelle:
        u4 = self.up4(m)
        u4 = self._match_size(u4, d4)
        d4 = self.att4(g=u4, x=d4) # Attention uygulama
        u4 = self.dec4(torch.cat([u4, d4], dim=1))

        u3 = self.up3(u4)
        u3 = self._match_size(u3, d3)
        d3 = self.att3(g=u3, x=d3)
        u3 = self.dec3(torch.cat([u3, d3], dim=1))

        u2 = self.up2(u3)
        u2 = self._match_size(u2, d2)
        d2 = self.att2(g=u2, x=d2)
        u2 = self.dec2(torch.cat([u2, d2], dim=1))

        u1 = self.up1(u2)
        u1 = self._match_size(u1, d1)
        d1 = self.att1(g=u1, x=d1)
        u1 = self.dec1(torch.cat([u1, d1], dim=1))

        out = self.out(u1)

        # Crop back to original size
        out = out[:, :, :h0, :w0]
        return out



class UNet(nn.Module):
    """
    U-Net for spectrogram inpainting.

    Key fix:
    - Dynamic padding to make H and W multiples of 16 (4 pooling stages),
      then crop back to original size.
    - Additionally, during skip-concat, enforce spatial alignment by
      interpolating the upsampled tensor if needed.
    """
    def __init__(self, in_ch=5, out_ch=1, base=32):
        super().__init__()

        # Encoder
        self.enc1 = DoubleConv(in_ch, base)
        self.enc2 = DoubleConv(base, base * 2)
        self.enc3 = DoubleConv(base * 2, base * 4)
        self.enc4 = DoubleConv(base * 4, base * 8)

        self.pool = nn.MaxPool2d(2)

        # Bottleneck
        self.mid = DoubleConv(base * 8, base * 16)

        # Decoder (upsample + conv)
        self.up4 = nn.ConvTranspose2d(base * 16, base * 8, kernel_size=2, stride=2)
        self.dec4 = DoubleConv(base * 16, base * 8)

        self.up3 = nn.ConvTranspose2d(base * 8, base * 4, kernel_size=2, stride=2)
        self.dec3 = DoubleConv(base * 8, base * 4)

        self.up2 = nn.ConvTranspose2d(base * 4, base * 2, kernel_size=2, stride=2)
        self.dec2 = DoubleConv(base * 4, base * 2)

        self.up1 = nn.ConvTranspose2d(base * 2, base, kernel_size=2, stride=2)
        self.dec1 = DoubleConv(base * 2, base)

        self.out = nn.Conv2d(base, out_ch, kernel_size=1)

    @staticmethod
    def _pad_to_multiple_of_16(x):
        """
        Pads input on right/bottom so that H and W become multiples of 16.
        Returns: x_padded, (H_orig, W_orig)
        """
        h, w = x.shape[-2], x.shape[-1]
        target_h = ((h - 1) // 16 + 1) * 16
        target_w = ((w - 1) // 16 + 1) * 16

        pad_h = target_h - h
        pad_w = target_w - w

        # F.pad format: (left, right, top, bottom)
        x_padded = F.pad(x, (0, pad_w, 0, pad_h))
        return x_padded, (h, w)

    @staticmethod
    def _match_size(src, ref):
        """
        Ensure src has same H,W as ref (for safe torch.cat).
        """
        if src.shape[-2:] == ref.shape[-2:]:
            return src
        return F.interpolate(src, size=ref.shape[-2:], mode="bilinear", align_corners=False)

    def forward(self, x):
        # --- Dynamic padding (critical fix) ---
        x_pad, (h0, w0) = self._pad_to_multiple_of_16(x)

        # Encoder
        d1 = self.enc1(x_pad)          # (B, base, H, W)
        d2 = self.enc2(self.pool(d1))  # (B, 2b, H/2, W/2)
        d3 = self.enc3(self.pool(d2))  # (B, 4b, H/4, W/4)
        d4 = self.enc4(self.pool(d3))  # (B, 8b, H/8, W/8)

        # Bottleneck
        m = self.mid(self.pool(d4))    # (B, 16b, H/16, W/16)

        # Decoder
        u4 = self.up4(m)
        u4 = self._match_size(u4, d4)
        u4 = self.dec4(torch.cat([u4, d4], dim=1))

        u3 = self.up3(u4)
        u3 = self._match_size(u3, d3)
        u3 = self.dec3(torch.cat([u3, d3], dim=1))

        u2 = self.up2(u3)
        u2 = self._match_size(u2, d2)
        u2 = self.dec2(torch.cat([u2, d2], dim=1))

        u1 = self.up1(u2)
        u1 = self._match_size(u1, d1)
        u1 = self.dec1(torch.cat([u1, d1], dim=1))

        out = self.out(u1)

        # --- Crop back to original size (critical fix) ---
        out = out[:, :, :h0, :w0]
        
        return out


class ComplexUNet(nn.Module):
    """
    Magnitude + Phase çıktısı veren U-Net
    """
    def __init__(self, in_ch=5, out_ch=2, base=32):  # out_ch=2: [mag, phase]
        super().__init__()
        
        # Encoder (aynı)
        self.enc1 = DoubleConv(in_ch, base)
        self.enc2 = DoubleConv(base, base * 2)
        self.enc3 = DoubleConv(base * 2, base * 4)
        self.enc4 = DoubleConv(base * 4, base * 8)
        self.pool = nn.MaxPool2d(2)
        
        # Bottleneck
        self.mid = DoubleConv(base * 8, base * 16)
        
        # Decoder
        self.up4 = nn.ConvTranspose2d(base * 16, base * 8, kernel_size=2, stride=2)
        self.dec4 = DoubleConv(base * 16, base * 8)
        
        self.up3 = nn.ConvTranspose2d(base * 8, base * 4, kernel_size=2, stride=2)
        self.dec3 = DoubleConv(base * 8, base * 4)
        
        self.up2 = nn.ConvTranspose2d(base * 4, base * 2, kernel_size=2, stride=2)
        self.dec2 = DoubleConv(base * 4, base * 2)
        
        self.up1 = nn.ConvTranspose2d(base * 2, base, kernel_size=2, stride=2)
        self.dec1 = DoubleConv(base * 2, base)
        
        # Final layer: 2 channels (magnitude, phase)
        self.out = nn.Conv2d(base, 2, kernel_size=1)
    
    @staticmethod
    def _pad_to_multiple_of_16(x):
        h, w = x.shape[-2], x.shape[-1]
        target_h = ((h - 1) // 16 + 1) * 16
        target_w = ((w - 1) // 16 + 1) * 16
        pad_h = target_h - h
        pad_w = target_w - w
        x_padded = F.pad(x, (0, pad_w, 0, pad_h))
        return x_padded, (h, w)
    
    @staticmethod
    def _match_size(src, ref):
        if src.shape[-2:] == ref.shape[-2:]:
            return src
        return F.interpolate(src, size=ref.shape[-2:], mode="bilinear", align_corners=False)
    
    def forward(self, x):
        x_pad, (h0, w0) = self._pad_to_multiple_of_16(x)
        
        # Encoder
        d1 = self.enc1(x_pad)
        d2 = self.enc2(self.pool(d1))
        d3 = self.enc3(self.pool(d2))
        d4 = self.enc4(self.pool(d3))
        
        # Bottleneck
        m = self.mid(self.pool(d4))
        
        # Decoder
        u4 = self.up4(m)
        u4 = self._match_size(u4, d4)
        u4 = self.dec4(torch.cat([u4, d4], dim=1))
        
        u3 = self.up3(u4)
        u3 = self._match_size(u3, d3)
        u3 = self.dec3(torch.cat([u3, d3], dim=1))
        
        u2 = self.up2(u3)
        u2 = self._match_size(u2, d2)
        u2 = self.dec2(torch.cat([u2, d2], dim=1))
        
        u1 = self.up1(u2)
        u1 = self._match_size(u1, d1)
        u1 = self.dec1(torch.cat([u1, d1], dim=1))
        
        out = self.out(u1)  # (B, 2, F, T)
        out = out[:, :, :h0, :w0]
        
        # Çıktıyı 2 kanala ayır: [B, 2, F, T] -> Mag (1), Phase (1)
        # Magnitude kanalı: Normalized log-domain'de çıktı
        # Target da normalized log-domain'de olduğu için
        # activation gereksiz. Loss doğrudan hesaplanır.
        mag = out[:, 0:1]  # ✅ Linear (log-mag için doğru)

        # Phase kanalı: [-π, π] aralığına sıkıştır
        phase = torch.tanh(out[:, 1:2]) * np.pi  # ✅   
        
        return mag, phase
        

# ==========================================
# TEST (opsiyonel - import sırasında çalışmaz)
# ==========================================
if __name__ == "__main__":
    print("Testing UNet...")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    
    # Normal U-Net
    model = UNet(in_ch=5, out_ch=1).to(device)
    x = torch.randn(2, 5, 128, 172).to(device)
    y = model(x)
    print(f"UNet - Input: {x.shape}, Output: {y.shape}")
    
    # Attention U-Net
    model_att = UNetWithAttention(in_ch=5, out_ch=1).to(device)
    y_att = model_att(x)
    print(f"UNetWithAttention - Input: {x.shape}, Output: {y_att.shape}")
    
    print("✓ All tests passed!")