"""Question 2.1/2.2: exact trial/channel/segment handling and 80 features."""
from __future__ import annotations
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.io import loadmat
from scipy.signal import butter, sosfiltfilt, welch
from common import ROOT, RESULTS, write_json
FS = 500
CHANNELS = [0, 3]
STARTS = [0, 1250, 2500]
WINDOW = 2500
BANDS = [("delta", 1, 4), ("theta", 4, 8), ("alpha", 8, 12),
         ("beta", 12, 30), ("gamma", 30, 45)]
STAT_NAMES = ["mean", "std", "D1", "D1_norm", "D2_lag", "D2_norm",
              "relative_PSD", "DE"]
FEATURE_NAMES = [f"{ear}_{band}_{stat}" for ear in ["R", "L"]
                 for band, _, _ in BANDS for stat in STAT_NAMES]
def subject_ids(data_dir=None):
    base = Path(data_dir or ROOT / "data/Q2")
    return sorted(int(p.name) for p in base.iterdir() if p.is_dir())
def load_subject(subject, data_dir=None):
    folder = Path(data_dir or ROOT / "data/Q2") / str(subject)
    files = sorted(folder.glob("*.mat"))
    signal_files = [p for p in files if "epoch" in p.name]
    label_files = [p for p in files if p not in signal_files]
    cache = folder / "ears_lossless.npz"
    if len(signal_files) == 1 and len(label_files) == 1:
        cells = loadmat(signal_files[0])["Preprocessed_trials"].reshape(-1)
        labels = loadmat(label_files[0])["matching_ratings"].reshape(-1).astype(int)
        if len(cells) != 21 or len(labels) != 21:
            raise ValueError(f"Subject {subject}: expected 21 trials")
        all_channels = np.stack([np.asarray(cell, dtype=float) for cell in cells])
        if all_channels.shape != (21, 6, 5000):
            raise ValueError(f"Unexpected signal shape {all_channels.shape}")
        trials = all_channels[:, CHANNELS, :]
        nonfinite = (~np.isfinite(all_channels)).sum((0, 2))
        label_name = label_files[0].name
    elif not signal_files and not label_files and cache.exists():
        with np.load(cache, allow_pickle=False) as z:
            trials = z["trials"].copy()
            labels = z["labels"].astype(int)
            assert z["channels_matlab"].tolist() == [1, 4]
            assert z["original_shape"].tolist() == [21, 6, 5000]
            nonfinite = z["original_nonfinite"].copy()
            label_name = str(z["original_label_file"].item())
    else:
        raise ValueError(f"Expected original MAT files or ears_lossless.npz: {folder}")
    if trials.shape != (21, 2, 5000) or labels.shape != (21,):
        raise ValueError(f"Subject {subject}: unexpected selected-ear shape")
    if not np.isfinite(trials).all():
        raise ValueError(f"Nonfinite value in a selected ear channel: {subject}")
    if not set(labels).issubset({-1, 0, 1}): raise ValueError("Invalid label")
    return trials, labels, {
        "subject": subject, "trials": 21, "segments": 63,
        "negative": int((labels == -1).sum()),
        "neutral": int((labels == 0).sum()),
        "positive": int((labels == 1).sum()),
        "label_file": label_name,
        "nonfinite_per_original_channel": nonfinite,
        "ear_min": float(trials.min()), "ear_max": float(trials.max()),
        "max_abs_per_ear": np.abs(trials).max((0, 2)),
    }
def segment_trials(trials, labels):
    segments = np.stack([trial[:, start:start+WINDOW]
                         for trial in trials for start in STARTS])
    y, groups = np.repeat(labels, 3), np.repeat(np.arange(len(labels)), 3)
    assert segments.shape == (63, 2, 2500)
    return segments, y, groups
def band_power(freqs, psd, low, high):
    mask = (freqs >= low) & (freqs <= high)
    return np.trapezoid(psd[..., mask], freqs[mask], axis=-1)
def extract_handcrafted(trials, labels):
    raw, y, groups = segment_trials(trials, labels)
    freqs, psd = welch(raw, fs=FS, window="hann", nperseg=1000,
                       noverlap=500, nfft=2000, detrend="constant", axis=-1)
    total = np.maximum(band_power(freqs, psd, 1, 100), 1e-30)
    blocks = []
    for _, low, high in BANDS:
        sos = butter(4, [low, high], btype="bandpass", fs=FS, output="sos")
        filtered = sosfiltfilt(sos, trials, axis=-1)
        band_segments, _, _ = segment_trials(filtered, labels)
        mu = band_segments.mean(-1)
        sigma = band_segments.std(-1, ddof=0)
        safe_sigma = np.maximum(sigma, 1e-15)
        d1 = np.abs(band_segments[..., 1:] - band_segments[..., :-1]).mean(-1)
        d2 = np.abs(band_segments[..., 2:] - band_segments[..., :-2]).mean(-1)
        rpsd = band_power(freqs, psd, low, high) / total
        de = 0.5 * np.log(2 * np.pi * np.e * safe_sigma ** 2)
        blocks.append(np.stack([mu, sigma, d1, d1/safe_sigma, d2,
                                d2/safe_sigma, rpsd, de], axis=-1))
    features = np.stack(blocks, axis=2).reshape(63, 80)
    assert np.isfinite(features).all()
    return features, y, groups
def run():
    folder = RESULTS / "features_handcrafted"
    folder.mkdir(parents=True, exist_ok=True)
    audits = []
    for sid in subject_ids():
        trials, labels, audit = load_subject(sid)
        x, y, groups = extract_handcrafted(trials, labels)
        np.savez_compressed(folder / f"subject_{sid}.npz", X=x, y=y,
                            groups=groups, trial_labels=labels,
                            feature_names=np.asarray(FEATURE_NAMES))
        audits.append(audit)
        print(f"Handcrafted subject {sid}: {x.shape}", flush=True)
    write_json(RESULTS / "data_audit.json", audits)
    pd.DataFrame([{k: v for k, v in a.items()
                   if k in ["subject", "trials", "segments", "negative", "neutral",
                             "positive", "ear_min", "ear_max"]}
                  for a in audits]).to_csv(RESULTS / "subject_inventory.csv", index=False)
    write_json(RESULTS / "feature_definitions.json", {
        "names": FEATURE_NAMES, "bands": BANDS, "fs": FS,
        "starts": STARTS, "window_samples": WINDOW,
        "bandpass": "Butterworth order 4 SOS, zero-phase, full trial",
        "welch": {"window": "hann", "nperseg": 1000, "noverlap": 500,
                  "nfft": 2000, "detrend": "constant"},
        "D2": "mean(abs(x[t+2]-x[t]))", "DE_log_base": "e",
        "relative_psd_denominator_Hz": [1, 100]})
if __name__ == "__main__": run()