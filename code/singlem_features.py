"""Bonus: real frozen SingLEM checkpoint, channel-wise EEG embeddings.
Upstream model.py is vendored unchanged under vendor/SingLEM (MIT license).
The supplied MAT files do not declare amplitude units. Values are treated as
microvolts; this explicit assumption and the extreme subject-1 amplitudes are
reported. No trial is discarded, clipped or selected using its label.
"""
from __future__ import annotations
import hashlib
import sys
import numpy as np
import torch
from scipy.signal import butter, sosfiltfilt, iirnotch, filtfilt, resample_poly
from common import ROOT, RESULTS, SEED, write_json
from eeg_features import subject_ids, load_subject
UPSTREAM_COMMIT = "6db5b5af95f12b6180ffa762723a71ef06c92a4b"
CHECKPOINT = ROOT / "vendor/checkpoints/singlem_downstream_excluded.pt"
TOKEN_LEN, TOKEN_STRIDE, TARGET_FS = 128, 96, 128
SEGMENT_STARTS = [0, 320, 640]
SEGMENT_LEN = 640
TOKEN_STARTS = list(range(0, SEGMENT_LEN-TOKEN_LEN+1, TOKEN_STRIDE))
def load_encoder():
    sys.path.insert(0, str(ROOT / "vendor"))
    from SingLEM.model import Config, EEGEncoder
    torch.manual_seed(SEED)
    torch.set_num_threads(2)
    payload = torch.load(CHECKPOINT, map_location="cpu", weights_only=True)
    expected = {"input_unit": "microvolt", "input_scale": 0.01,
                "sample_rate_hz": 128.0, "token_samples": 128}
    for key, value in expected.items():
        if payload[key] != value: raise ValueError(f"Unexpected {key}")
    config = Config()
    for key, value in payload["model_config"].items(): setattr(config, key, value)
    config.mask_prob = 0.0
    model = EEGEncoder(config)
    model.load_state_dict(payload["encoder_state_dict"], strict=True)
    model.eval()
    for parameter in model.parameters(): parameter.requires_grad_(False)
    return model, payload
def preprocess(trials):
    b, a = iirnotch(50, Q=30, fs=500)
    filtered = filtfilt(b, a, trials, axis=-1)
    sos = butter(4, [0.5, 50], fs=500, btype="bandpass", output="sos")
    filtered = sosfiltfilt(sos, filtered, axis=-1)
    sampled = resample_poly(filtered, up=32, down=125, axis=-1)
    assert sampled.shape == (21, 2, 1280)
    segments = np.stack([trial[:, start:start+SEGMENT_LEN]
                         for trial in sampled for start in SEGMENT_STARTS])
    return (segments * 0.01).astype(np.float32)
def extract(model, segments, batch_size=12):
    tokens = np.stack([segments[:, :, start:start+TOKEN_LEN]
                       for start in TOKEN_STARTS], axis=2)
    ear_features = []
    with torch.inference_mode():
        for channel in range(2):
            parts = []
            for start in range(0, len(tokens), batch_size):
                inp = torch.from_numpy(np.ascontiguousarray(
                    tokens[start:start+batch_size, channel]))
                reps, mask, length = model(inp)
                assert mask.shape[1] == 0
                assert reps.shape[1:] == (len(TOKEN_STARTS), 16)
                parts.append(reps.numpy().reshape(len(inp), -1))
            ear_features.append(np.concatenate(parts, axis=0))
    # Right ear's 6*16 coordinates, then left ear's 6*16 coordinates.
    features = np.concatenate(ear_features, axis=1)
    assert features.shape == (63, 192) and np.isfinite(features).all()
    return features
def run():
    model, payload = load_encoder()
    folder = RESULTS / "features_singlem"
    folder.mkdir(parents=True, exist_ok=True)
    names = np.asarray([f"{ear}_token{t+1}_dim{d+1}"
                        for ear in ["R", "L"] for t in range(len(TOKEN_STARTS))
                        for d in range(16)])
    for sid in subject_ids():
        trials, labels, _ = load_subject(sid)
        x = extract(model, preprocess(trials))
        np.savez_compressed(folder / f"subject_{sid}.npz", X=x,
                            y=np.repeat(labels, 3),
                            groups=np.repeat(np.arange(21), 3),
                            trial_labels=labels, feature_names=names)
        print(f"SingLEM subject {sid}: {x.shape}, finite={np.isfinite(x).all()}", flush=True)
    metadata = {key: value for key, value in payload.items()
                if key != "encoder_state_dict"}
    metadata.update({"upstream_url": "https://github.com/ttlabtuat/SingLEM",
        "commit": UPSTREAM_COMMIT,
        "checkpoint": str(CHECKPOINT.relative_to(ROOT)),
        "checkpoint_sha256": hashlib.sha256(CHECKPOINT.read_bytes()).hexdigest(),
        "model_source_sha256": hashlib.sha256(
            (ROOT / "vendor/SingLEM/model.py").read_bytes()).hexdigest(),
        "frozen_parameters": sum(p.numel() for p in model.parameters()),
        "device": "cpu", "torch_version": torch.__version__,
        "preprocessing": {"notch_Hz": 50, "notch_Q": 30,
            "bandpass_Hz": [0.5, 50], "butterworth_order": 4,
            "resample_up": 32, "resample_down": 125,
            "assumed_input_unit": "microvolt", "input_scale": 0.01,
            "filter_scope": "each complete trial independently"},
        "token_starts": TOKEN_STARTS, "token_stride": TOKEN_STRIDE,
        "tokens_per_ear": len(TOKEN_STARTS), "dimensions": 192,
        "trailing_samples_unused_per_segment": 32,
        "no_fine_tuning": True})
    write_json(RESULTS / "singlem_metadata.json", metadata)
if __name__ == "__main__": run()