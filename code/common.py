"""Shared, deterministic stimulus transforms and project paths."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
CATEGORIES = ["Head", "Near-Body", "Middle-Body", "Far-Body"]
FOLDER_CATEGORY = {"Heads": "Head", "CloseBody": "Near-Body",
                   "MediumBody": "Middle-Body", "FarBody": "Far-Body"}
SEED = 25749


def stable_seed(text: str, seed: int = SEED) -> int:
    return int.from_bytes(hashlib.sha256(f"{seed}:{text}".encode()).digest()[:4], "little")


def read_config() -> dict:
    return json.loads((ROOT / "code/config.json").read_text(encoding="utf-8"))


def load_manifest() -> pd.DataFrame:
    return pd.read_csv(ROOT / "data/manifest.csv", keep_default_na=False)


def load_image(row, condition: str = "original", config: dict | None = None) -> np.ndarray:
    cfg = config or read_config()
    image = Image.open(ROOT / "data/images" / row["relative_path"]).convert("L")
    if image.size != (256, 256):
        raise ValueError(f"Unexpected source image size: {image.size}")
    array = np.asarray(image, dtype=np.float32) / 255.0
    rng = np.random.default_rng(stable_seed(str(row["stimulus_id"]) + ":" + condition))
    if condition == "noise":
        array = np.clip(array + rng.normal(0, cfg["noise_sd"], array.shape), 0, 1)
    elif condition == "rotation":
        angle = float(rng.uniform(-cfg["rotation_max_degrees"], cfg["rotation_max_degrees"]))
        image = Image.fromarray(np.rint(array * 255).astype(np.uint8))
        image = image.rotate(angle, resample=Image.Resampling.BILINEAR,
                             expand=False, fillcolor=128)
        array = np.asarray(image, dtype=np.float32) / 255.0
    elif condition != "original":
        raise ValueError(f"Unknown condition {condition}")
    return np.asarray(array, dtype=np.float32)


def rotation_angle(stimulus_id: str, config: dict | None = None) -> float:
    cfg = config or read_config()
    rng = np.random.default_rng(stable_seed(stimulus_id + ":rotation"))
    return float(rng.uniform(-cfg["rotation_max_degrees"], cfg["rotation_max_degrees"]))


def scrambled_mask(image: np.ndarray, stimulus_id: str) -> np.ndarray:
    rng = np.random.default_rng(stable_seed(stimulus_id + ":mask"))
    return rng.permutation(image.ravel()).reshape(image.shape).astype(np.float32)


def frame_counts(refresh_hz: float, allow_approximate: bool = False) -> dict:
    durations = {"fixation": 500.0, "stimulus": 20.0, "isi": 30.0, "mask": 80.0}
    counts = {name: max(1, int(np.floor(ms * refresh_hz / 1000 + 0.5)))
              for name, ms in durations.items()}
    errors = {name: abs(1000 * counts[name] / refresh_hz - ms)
              for name, ms in durations.items()}
    if not allow_approximate and max(errors[name] for name in ["stimulus", "isi", "mask"]) > 1.0:
        raise ValueError(
            f"At {refresh_hz:.2f} Hz the requested durations cannot be represented "
            f"within 1 ms ({errors}). Use a 100/200 Hz display, or explicitly "
            "enable --allow-approximate and disclose the actual durations.")
    return counts

