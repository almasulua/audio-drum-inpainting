import numpy as np
import matplotlib.pyplot as plt

from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

from src.audio_io import load_stems

# ================================
# PARAMETRELER
# ================================
WIN_SEC = 2.0
HOP_SEC = 1.0
EPS = 1e-8

DRUMS_THR_PCTL = 35
CTX_THR_PCTL   = 55
VOCAL_THR_PCTL = 60

PCA_NCOMP = 2
PCA_ERR_KSIGMA = 2.5


def rms(x):
    return float(np.sqrt(np.mean(x**2) + EPS))


def main():
    # -------------------------------------------------
    # 1) STEM'LERİ YÜKLE
    # -------------------------------------------------
    stems, sr = load_stems("data/stems")
    win = int(WIN_SEC * sr)
    hop = int(HOP_SEC * sr)

    feats, times = [], []

    # -------------------------------------------------
    # 2) FEATURE ÇIKARIMI (RMS)
    # -------------------------------------------------
    for start in range(0, len(stems["drums"]) - win, hop):
        seg = slice(start, start + win)
        feats.append([
            rms(stems["drums"][seg]),
            rms(stems["bass"][seg]),
            rms(stems["piano"][seg]),
            rms(stems["other"][seg]),
            rms(stems["vocals"][seg]),
        ])
        times.append(start / sr)

    X = np.array(feats, dtype=np.float32)
    t = np.array(times, dtype=np.float32)

    rms_drums  = X[:, 0]
    rms_vocals = X[:, 4]
    ctx_energy = X[:, 1] + X[:, 2] + X[:, 3]

    # -------------------------------------------------
    # 3) ADAPTİF THRESHOLD'LAR
    # -------------------------------------------------
    drums_thr = np.percentile(rms_drums, DRUMS_THR_PCTL)
    ctx_thr   = np.percentile(ctx_energy, CTX_THR_PCTL)
    vocal_thr = np.percentile(rms_vocals, VOCAL_THR_PCTL)

    # -------------------------------------------------
    # 4) 4-STATE AJAN MANTIĞI (RULE-BASED)
    # -------------------------------------------------
    state_intro = (
        (rms_drums < drums_thr) &
        (ctx_energy < ctx_thr) &
        (rms_vocals < vocal_thr)
    )

    state_drums_present = rms_drums >= drums_thr

    state_vocal_only = (
        (rms_drums < drums_thr) &
        (ctx_energy < ctx_thr) &
        (rms_vocals >= vocal_thr)
    )

    state_missing_candidate = (
        (rms_drums < drums_thr) &
        (ctx_energy >= ctx_thr)
    )

    # -------------------------------------------------
    # 5) PCA EĞİTİM MASKESİ (SADECE NORMAL BÖLGELER)
    # -------------------------------------------------
    pca_train_idx = state_drums_present & (ctx_energy >= ctx_thr)

    if np.sum(pca_train_idx) < 50:
        print("WARNING: PCA train set too small")
        pca_error = np.zeros_like(rms_drums)
        pca_thr = 0.0
        anomaly = state_missing_candidate

        X_scaled = X.copy()

    else:
        # -------------------------------------------------
        # 6) STANDARD SCALING (ÇOK KRİTİK)
        # -------------------------------------------------
        scaler = StandardScaler()

        X_scaled = X.copy()
        X_scaled[pca_train_idx] = scaler.fit_transform(X[pca_train_idx])
        X_scaled[~pca_train_idx] = scaler.transform(X[~pca_train_idx])

        # -------------------------------------------------
        # 7) PCA (ÖLÇEKLENMİŞ VERİ ÜZERİNDE)
        # -------------------------------------------------
        pca = PCA(n_components=PCA_NCOMP)
        pca.fit(X_scaled[pca_train_idx])

        X_hat = pca.inverse_transform(pca.transform(X_scaled))
        pca_error = np.linalg.norm(X_scaled - X_hat, axis=1)

        pca_thr = (
            np.mean(pca_error[pca_train_idx]) +
            PCA_ERR_KSIGMA * np.std(pca_error[pca_train_idx])
        )

        anomaly = (
            state_missing_candidate &
            (pca_error > pca_thr)
        )

    # -------------------------------------------------
    # 8) GÖRSELLEŞTİRME
    # -------------------------------------------------
    plt.figure(figsize=(13, 8))

    ax1 = plt.subplot(3, 1, 1)
    ax1.plot(t, rms_drums, label="RMS(drums)")
    ax1.axhline(drums_thr, color="r", linestyle="--")
    ax1.set_title("Agent features (scaled PCA)")
    ax1.set_ylabel("RMS")
    ax1.legend()

    ax2 = plt.subplot(3, 1, 2, sharex=ax1)
    ax2.plot(t, ctx_energy, label="Context energy")
    ax2.axhline(ctx_thr, color="r", linestyle="--")
    ax2.set_ylabel("Context")
    ax2.legend()

    ax3 = plt.subplot(3, 1, 3, sharex=ax1)
    ax3.plot(t, pca_error, label="PCA error")
    if pca_thr > 0:
        ax3.axhline(pca_thr, color="r", linestyle="--")

    ax3.scatter(t[state_intro], pca_error[state_intro], s=10, label="STATE 0: intro/silence")
    ax3.scatter(t[state_drums_present], pca_error[state_drums_present], s=10, label="STATE 1: drums present")
    ax3.scatter(t[state_vocal_only], pca_error[state_vocal_only], s=12, label="STATE 3: vocal-only")
    ax3.scatter(t[anomaly], pca_error[anomaly], s=18, label="STATE 2: missing anomaly")

    ax3.set_xlabel("Time (s)")
    ax3.set_ylabel("Error")
    ax3.set_title("4-state context-aware anomaly decision (scaled PCA)")
    ax3.legend(ncols=2)

    plt.tight_layout()
    plt.show()

    # -------------------------------------------------
    # 9) LOG
    # -------------------------------------------------
    print("\n=== Detected TRUE missing-drum anomalies (STATE 2) ===")
    if np.any(anomaly):
        for tt in t[anomaly]:
            print(f"  ~ {tt:.2f} s")
    else:
        print("  None")


if __name__ == "__main__":
    main()
