import os
import numpy as np
from tqdm import tqdm
import wfdb
import torch
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from config import (sample_fs, window_len, ARRHYTHMIA_classes, N_ARRHY, N_MI, AAMI_MAP,)
from utils import resample_signal, find_r_peaks_paper, extract_beat, normalize_window



class ECGDataset(Dataset):
    def __init__(self, X, Y_onehot):
        self.X = torch.tensor(X, dtype=torch.float32).unsqueeze(1)   # (N,1,300)
        self.y = torch.tensor(Y_onehot.argmax(1), dtype=torch.long)  # (N,)

    def __len__(self):  return len(self.X)
    def __getitem__(self, i):  return self.X[i], self.y[i]


def extract_mitbih_beats(records, dataset_path):
    X_all, Y_all = [], []

    for rec in tqdm(records, desc="MIT-BIH records"):
        rec_path = os.path.join(dataset_path, rec)
        try:
            record = wfdb.rdrecord(rec_path)
            ann = wfdb.rdann(rec_path, "atr")
        except Exception as e:
            print(f"  Skip {rec}: {e}"); continue

        lead_names = [n.upper() for n in record.sig_name]
        if 'MLII' in lead_names:
            ch = lead_names.index('MLII')
        elif 'II' in lead_names:
            ch = lead_names.index('II')
        else:
            ch = 0    

        orig_fs = int(record.fs)
        sig = np.nan_to_num(record.p_signal[:, ch]).astype(np.float32)

        resampled  = resample_signal(sig, orig_fs, sample_fs)
        target_len = len(resampled)

        ann_samples = np.round(ann.sample * sample_fs / orig_fs).astype(int)
        ann_symbols = np.array(ann.symbol)

        valid = np.array([s in AAMI_MAP for s in ann_symbols])
        ann_samples = ann_samples[valid]
        ann_symbols = ann_symbols[valid]

        for start in range(0, target_len - window_len + 1, window_len):
            end = start + window_len
            win = resampled[start:end].copy()

            win_norm = normalize_window(win)
            if win_norm is None:
                continue

            r_peaks = find_r_peaks_paper(win_norm)
            if len(r_peaks) < 2:
                continue    
            T = float(np.median(np.diff(r_peaks)))
            T = np.clip(T, sample_fs * 60/200, sample_fs * 60/30)  

            mask_win = (ann_samples >= start) & (ann_samples < end)
            for ai in np.where(mask_win)[0]:
                sym = ann_symbols[ai]
                aami_cls = AAMI_MAP[sym]
                center = int(ann_samples[ai]) - start   

                beat = extract_beat(win_norm, center, T)
                label = np.zeros(N_ARRHY, dtype=np.float32)
                label[ARRHYTHMIA_classes.index(aami_cls)] = 1.0

                X_all.append(beat)
                Y_all.append(label)

    return np.array(X_all, dtype=np.float32), np.array(Y_all, dtype=np.float32)




def stratified_split(X, Y, ratio, seed=42):
    rng = np.random.RandomState(seed)
    labels = Y.argmax(axis=1)
    a_idx, b_idx = [], []
    for c in np.unique(labels):
        idx = np.where(labels == c)[0]
        rng.shuffle(idx)
        n_b = int(round(ratio * len(idx)))
        b_idx.extend(idx[:n_b].tolist())
        a_idx.extend(idx[n_b:].tolist())
    rng.shuffle(a_idx); rng.shuffle(b_idx)
    return X[a_idx], Y[a_idx], X[b_idx], Y[b_idx]


def make_balanced_test(X_test, Y_test, per_class=819, seed=42):
    rng = np.random.RandomState(seed)
    y = Y_test.argmax(axis=1)
    Xb, Yb = [], []
    for c in range(N_ARRHY):
        idx = np.where(y == c)[0]
        if len(idx) == 0:
            raise ValueError(f"No samples for class {ARRHYTHMIA_classes[c]} in test set!")
        chosen = (idx[:per_class] if len(idx) >= per_class
                  else rng.choice(idx, size=per_class, replace=True))
        Xb.append(X_test[chosen])
        Yb.append(Y_test[chosen])
    Xb = np.concatenate(Xb); Yb = np.concatenate(Yb)
    p  = rng.permutation(len(Xb))
    return Xb[p], Yb[p]


def stratified_split_binary(X, y, test_ratio=0.2, seed=42):
    rng = np.random.RandomState(seed)
    tr_idx, te_idx = [], []
    for c in np.unique(y):
        idx = np.where(y == c)[0]
        rng.shuffle(idx)
        n_te = int(round(test_ratio * len(idx)))
        te_idx.extend(idx[:n_te].tolist())
        tr_idx.extend(idx[n_te:].tolist())
    rng.shuffle(tr_idx); rng.shuffle(te_idx)
    return X[tr_idx], y[tr_idx], X[te_idx], y[te_idx]


def to_onehot(y_int, n_classes):
    oh = np.zeros((len(y_int), n_classes), dtype=np.float32)
    oh[np.arange(len(y_int)), y_int] = 1.0
    return oh



def get_ptb_records(dataset_path):
    records = []
    patient_dirs = sorted([
        d for d in os.listdir(dataset_path)
        if d.startswith('patient') and os.path.isdir(os.path.join(dataset_path, d))
    ])
    for pdir in patient_dirs:
        ppath = os.path.join(dataset_path, pdir)
        for fname in os.listdir(ppath):
            if not fname.endswith('.hea'):
                continue
            rec_path = os.path.join(ppath, fname[:-4])
            try:
                header = wfdb.rdheader(rec_path)
                comments = " ".join(header.comments).lower()
                if 'myocardial infarction' in comments:
                    label = 1
                elif 'healthy control' in comments or 'healthy' in comments:
                    label = 0
                else:
                    continue   
                records.append((rec_path, label))
            except Exception:
                continue
    return records


def extract_ptb_beats(records):
   
    X_all, y_all = [], []

    for rec_path, label in tqdm(records, desc="PTB records"):
        try:
            record = wfdb.rdrecord(rec_path)
        except Exception as e:
            print(f"Skip {rec_path}: {e}"); continue


        lead_names = [n.lower() for n in record.sig_name]
        ch = lead_names.index('ii') if 'ii' in lead_names else 0

        orig_fs = int(record.fs)
        sig = np.nan_to_num(record.p_signal[:, ch]).astype(np.float32)

        resampled = resample_signal(sig, orig_fs, sample_fs)
        target_len = len(resampled)

        for start in range(0, target_len - window_len + 1, window_len):
            end = start + window_len
            win = resampled[start:end].copy()

            win_norm = normalize_window(win)
            if win_norm is None:
                continue

            r_peaks = find_r_peaks_paper(win_norm)
            if len(r_peaks) < 2:
                continue

            T = float(np.median(np.diff(r_peaks)))
            T = np.clip(T, sample_fs * 60/200, sample_fs * 60/30)

            for center in r_peaks:
                beat = extract_beat(win_norm, int(center), T)
                X_all.append(beat)
                y_all.append(label)

    return np.array(X_all, dtype=np.float32), np.array(y_all, dtype=np.int64)


def build_weighted_sampler(Y_onehot, num_classes):
    
    labels = Y_onehot.argmax(1)
    counts = np.bincount(labels, minlength=num_classes)
    class_w = 1.0 / np.maximum(counts, 1)
    print(" Class weights:", {ARRHYTHMIA_classes[i]: round(class_w[i], 5) for i in range(num_classes)})
    sample_w = class_w[labels]
    return WeightedRandomSampler(torch.DoubleTensor(sample_w), len(sample_w), replacement=True)


def make_loaders(X_tr, Y_tr, X_val, Y_val, X_test, Y_test, device, batch=128, num_workers=0, use_balancing=True):

    pin = (device == "cuda")

    if use_balancing:
        sampler   = build_weighted_sampler(Y_tr, N_ARRHY)
        tr_loader = DataLoader(ECGDataset(X_tr, Y_tr), batch_size=batch,
                               sampler=sampler, num_workers=num_workers,
                               pin_memory=pin, persistent_workers=(num_workers > 0))
    else:
        tr_loader = DataLoader(ECGDataset(X_tr, Y_tr), batch_size=batch,
                               shuffle=True, num_workers=num_workers,
                               pin_memory=pin, persistent_workers=(num_workers > 0))

    val_loader  = DataLoader(ECGDataset(X_val, Y_val),   batch_size=batch,
                             shuffle=False, num_workers=num_workers,
                             pin_memory=pin, persistent_workers=(num_workers > 0))
    test_loader = DataLoader(ECGDataset(X_test, Y_test), batch_size=batch,
                             shuffle=False, num_workers=num_workers,
                             pin_memory=pin, persistent_workers=(num_workers > 0))
    return tr_loader, val_loader, test_loader


def make_ptb_loaders(X_tr, Y_tr_oh, X_te, Y_te_oh, device, batch=128, num_workers=0):    
    pin = (device == "cuda")
    ptb_train_loader = DataLoader(ECGDataset(X_tr, Y_tr_oh),
                                  batch_size=batch, shuffle=True,
                                  num_workers=num_workers, pin_memory=pin,
                                  persistent_workers=False)
    ptb_test_loader = DataLoader(ECGDataset(X_te, Y_te_oh),
                                  batch_size=batch, shuffle=False,
                                  num_workers=num_workers, pin_memory=pin,
                                  persistent_workers=False)
    return ptb_train_loader, ptb_test_loader
