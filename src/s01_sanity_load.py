import numpy as np
import matplotlib.pyplot as plt
from src.audio_io import load_stems

def main():
    stems, sr = load_stems("data/stems")

    print("Sample rate:", sr)
    print("Duration (s):", len(stems["drums"]) / sr)

    t = np.arange(sr) / sr
    plt.plot(t, stems["drums"][:sr])
    plt.title("Drums – first 1 second")
    plt.xlabel("Time (s)")
    plt.ylabel("Amplitude")
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    main()