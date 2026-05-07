import math
import numpy as np
import scipy.signal as signal
from config import input_size, sample_fs


def dist_dict(Y_onehot, class_names):
    return {class_names[i]: int(Y_onehot[:, i].sum()) for i in range(Y_onehot.shape[1])}


def resample_signal(sig, orig_fs, sample_fs):

    if orig_fs == sample_fs:
        return sig.astype(np.float32)
    g = math.gcd(int(orig_fs), int(sample_fs))
    up = sample_fs // g
    down = orig_fs // g
    return signal.resample_poly(sig.astype(np.float32), up=up, down=down).astype(np.float32)


def find_r_peaks_paper(win_norm):
 
    dx = np.diff(win_norm)
    local_max_idx = np.where((dx[:-1] > 0) & (dx[1:] <= 0))[0] + 1
    if len(local_max_idx) == 0:
        return np.array([], dtype=int)

    r_peaks = local_max_idx[win_norm[local_max_idx] >= 0.9]

    min_dist = int(0.25 * sample_fs)
    if len(r_peaks) > 1:
        filtered = [int(r_peaks[0])]
        for pk in r_peaks[1:]:
            if int(pk) - filtered[-1] >= min_dist:
                filtered.append(int(pk))
        r_peaks = np.array(filtered, dtype=int)
    return r_peaks


def extract_beat(win_norm, center, T):
    seg_len = int(round(1.2 * T))
    half = seg_len // 2

    p_start = max(0, center - half)
    p_end = p_start + seg_len
    if p_end > len(win_norm):
        p_end = len(win_norm)
        p_start = max(0, p_end - seg_len)

    beat = win_norm[p_start:p_end].copy()
    if len(beat) >= input_size:
        beat = beat[:input_size]
    else:
        beat = np.pad(beat, (0, input_size - len(beat)))
    return beat.astype(np.float32)


def normalize_window(win):
    w_min, w_max = float(win.min()), float(win.max())
    if w_max == w_min:
        return None     
    return (win - w_min) / (w_max - w_min)
