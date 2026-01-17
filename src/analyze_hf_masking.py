import json
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path


DATASET_DIR = Path("data/dataset")
META_PATH = DATASET_DIR / "meta.json"
HF_FLUX_PATH = DATASET_DIR / "hf_flux_values.npy"


def main():
    # -------------------------
    # Load files
    # -------------------------
    if not META_PATH.exists():
        raise FileNotFoundError(f"{META_PATH} not found")

    if not HF_FLUX_PATH.exists():
        raise FileNotFoundError(f"{HF_FLUX_PATH} not found")

    meta = json.loads(META_PATH.read_text(encoding="utf-8"))
    hf_flux = np.load(HF_FLUX_PATH).astype(np.float32)

    # -------------------------
    # Basic stats
    # -------------------------
    total_masks = meta["hf_mask_stats"]["total_masks"]
    hf_ratio = meta["hf_mask_stats"]["hf_flux_ratio"]

    print("\n=== HF MASK DATASET ANALYSIS ===\n")
    print(f"Total masks           : {total_masks}")
    print(f"HF-flux mask ratio    : {hf_ratio*100:.2f}%")
    print(f"HF flux samples       : {len(hf_flux)}")

    if len(hf_flux) == 0:
        print("\n❌ No HF-flux samples found.")
        print("→ Increase MASK_PICK_MIX_P or lower HF_PICK_PERCENTILE.")
        return

    # -------------------------
    # Distribution stats
    # -------------------------
    stats = {
        "min": np.min(hf_flux),
        "max": np.max(hf_flux),
        "mean": np.mean(hf_flux),
        "median": np.median(hf_flux),
        "p75": np.percentile(hf_flux, 75),
        "p90": np.percentile(hf_flux, 90),
        "p95": np.percentile(hf_flux, 95),
    }

    print("\nHF Flux Statistics:")
    for k, v in stats.items():
        print(f"  {k:>6}: {v:.4e}")

    # -------------------------
    # Histogram (log-scale)
    # -------------------------
    log_flux = np.log10(hf_flux + 1e-12)

    plt.figure(figsize=(8, 4))
    plt.hist(log_flux, bins=80, color="steelblue", alpha=0.85)
    plt.xlabel("log10(HF spectral flux)")
    plt.ylabel("Count")
    plt.title("HF Spectral Flux Distribution")
    plt.grid(alpha=0.3)
    plt.tight_layout()

    out_png = DATASET_DIR / "hf_flux_histogram.png"
    plt.savefig(out_png, dpi=140)
    plt.close()

    print(f"\nHistogram saved to: {out_png}")

    # -------------------------
    # Automatic tuning suggestions
    # -------------------------
    print("\n=== PARAMETER SUGGESTIONS ===\n")

    # 1) HF ratio check
    if hf_ratio < 0.55:
        print("⚠️ HF mask ratio LOW")
        print("  → Increase MASK_PICK_MIX_P (e.g., 0.8 → 0.9)")
        print("  → Or decrease HF_PICK_PERCENTILE (e.g., 80 → 70)")

    elif hf_ratio > 0.90:
        print("⚠️ HF mask ratio VERY HIGH")
        print("  → Decrease MASK_PICK_MIX_P (e.g., 0.9 → 0.7)")
        print("  → Or increase HF_PICK_PERCENTILE (e.g., 80 → 85)")

    else:
        print("✅ HF mask ratio is in a healthy range (≈60–85%)")

    # 2) Distribution spread
    spread_ratio = stats["p95"] / max(stats["p50"] if "p50" in stats else stats["median"], 1e-12)

    if stats["p95"] < 5 * stats["median"]:
        print("\n⚠️ HF flux distribution is narrow")
        print("  → Increase HF_FLUX_GAMMA (e.g., 1.0 → 1.3–1.6)")
    else:
        print("\n✅ HF flux distribution has good spread")

    # 3) Suggested percentile from data
    suggested_percentile = int(
        np.clip(
            100 * np.mean(hf_flux > stats["p75"]),
            60,
            90
        )
    )

    print("\nData-driven suggestion:")
    print(f"  → HF_PICK_PERCENTILE ≈ {suggested_percentile}")

    print("\nAnalysis complete.\n")


if __name__ == "__main__":
    main()
