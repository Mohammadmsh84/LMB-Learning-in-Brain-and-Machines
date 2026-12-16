"""Make lossless float64 selected-ear caches from the original supplied MAT data.
This preparation is already done in the submitted package. If the original
six-channel MAT files are placed in data/Q2, this script regenerates the caches.
No filtering, rounding, downsampling or label-dependent selection occurs.
"""
import numpy as np
from common import ROOT
from eeg_features import load_subject, subject_ids
def run():
    for sid in subject_ids():
        trials, labels, audit = load_subject(sid)
        path = ROOT / "data/Q2" / str(sid) / "ears_lossless.npz"
        np.savez_compressed(path, trials=trials, labels=labels,
            channels_matlab=np.array([1, 4]), original_shape=np.array([21, 6, 5000]),
            original_nonfinite=audit["nonfinite_per_original_channel"],
            original_label_file=np.array(audit["label_file"]))
        with np.load(path) as z:
            assert np.array_equal(z["trials"], trials)
            assert np.array_equal(z["labels"], labels)
        print(f"Subject {sid}: exact float64 ear data saved")
if __name__ == "__main__": run()