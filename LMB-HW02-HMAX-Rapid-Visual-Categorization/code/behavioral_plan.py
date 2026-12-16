"""Build a reproducible 10-block baseline and matched optional challenge sessions."""
from __future__ import annotations

import re
import numpy as np
import pandas as pd
from common import stable_seed

FIELDS = [
    "subject_id", "session", "block", "trial_in_block", "trial", "phase",
    "stimulus_id", "true_label", "category", "condition", "choice", "correct",
    "confidence", "decision_rt_ms", "decision_prompt_rt_ms", "confidence_rt_ms",
    "status", "animal_key", "non_animal_key", "refresh_hz", "approximate_timing",
    "fixation_frames", "stimulus_frames", "isi_frames", "mask_frames",
    "fixation_actual_ms", "stimulus_actual_ms", "isi_actual_ms", "mask_actual_ms",
    "soa_actual_ms", "timing_ok", "dropped_frames", "max_frame_interval_ms",
    "rotation_degrees", "noise_sd", "is_practice"
]


def build_schedule(manifest: pd.DataFrame, subject_id: str) -> pd.DataFrame:
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,20}", subject_id):
        raise ValueError("Use an anonymous code such as P01; letters, digits, _ and - only.")
    rng = np.random.default_rng(stable_seed("schedule:" + subject_id))
    output = []
    for phase, base in [("train", 0), ("test", 5)]:
        subset = manifest[manifest.split != "test"] if phase == "train" else manifest[manifest.split == "test"]
        cells = []
        for _, group in subset.groupby(["category", "true_label"], sort=True):
            if len(group) != 75:
                raise ValueError("Each phase needs 75 images per class/category cell.")
            cells.append(group.iloc[rng.permutation(len(group))].to_dict("records"))
        for index in range(5):
            block_rows = [row for cell in cells for row in cell[index*15:(index+1)*15]]
            for within, idx in enumerate(rng.permutation(120), 1):
                row = dict(block_rows[idx])
                row.update(subject_id=subject_id, session="baseline", block=base+index+1,
                           trial_in_block=within, trial=(base+index)*120+within,
                           phase=phase, condition="original", is_practice=0)
                output.append(row)
    baseline = pd.DataFrame(output)
    for condition, offset in [("noise", 2), ("rotation", 4)]:
        # Challenges re-use the exact 240 held-out stimuli from baseline blocks 9/10.
        for old_block in [9, 10]:
            rows = baseline[baseline.block == old_block].iloc[rng.permutation(120)].copy()
            rows["session"], rows["condition"] = condition, condition
            rows["block"] = old_block + offset
            rows["trial_in_block"] = np.arange(1, 121)
            rows["trial"] = (old_block + offset - 1)*120 + np.arange(1, 121)
            output.extend(rows.to_dict("records"))
    return pd.DataFrame(output)


def block_summary(rows):
    frame = pd.DataFrame(rows)
    text = []
    for category in ["All", "Head", "Near-Body", "Middle-Body", "Far-Body"]:
        f = frame if category == "All" else frame[frame.category == category]
        if f.empty:
            continue
        accuracy = pd.to_numeric(f.correct, errors="coerce").mean()*100
        rt = pd.to_numeric(f.decision_rt_ms, errors="coerce").mean()
        confidence = pd.to_numeric(f.confidence, errors="coerce").mean()
        responded = pd.to_numeric(f.choice, errors="coerce").notna().sum()
        text.append(f"{category}: accuracy {accuracy:.1f}%, RT {rt:.0f} ms, confidence {confidence:.1f}/100 ({responded}/{len(f)} responses)")
    return "\n".join(text)

