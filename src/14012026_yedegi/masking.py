import numpy as np

def seconds_to_frames(sec, sr, hop):
    return int(round(sec * sr / hop))

def make_time_mask(n_frames, start_frame, length_frames):
    """
    1 = masked (missing), 0 = valid
    """
    mask = np.zeros(n_frames, dtype=np.float32)
    end = min(start_frame + length_frames, n_frames)
    mask[start_frame:end] = 1.0
    return mask

def apply_mask_to_mag(mag, mask_t):
    """
    Apply time mask to magnitude spectrogram
    """
    mag_masked = mag.copy()
    mag_masked[:, mask_t > 0.5] = 0.0
    return mag_masked
