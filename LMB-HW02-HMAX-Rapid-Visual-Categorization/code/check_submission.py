"""Audit the project; never treat an empty behavioral template as real results."""
from __future__ import annotations

import json
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np
import pandas as pd
from common import ROOT, load_manifest
from analyze_behavioral import validate_trials


def check():
    checks = {}
    model_path = ROOT / "results/model/predictions.csv"
    if model_path.exists():
        pred = pd.read_csv(model_path)
        checks["model_predictions"] = bool(len(pred) == 7200 and
            np.allclose(pred.p_non_animal + pred.p_animal, 1, atol=1e-6) and
            np.allclose(pred.confidence, np.maximum(pred.p_non_animal, pred.p_animal), atol=1e-6) and
            np.allclose(pred.margin, 2*pred.confidence - 1, atol=1e-6) and
            np.array_equal(pred.predicted_label, np.column_stack([pred.p_non_animal, pred.p_animal]).argmax(1)))
    else:
        checks["model_predictions"] = False
    checks["model_metrics"] = (ROOT / "results/model/metrics.csv").exists()
    checks["report_source"] = (ROOT / "report/final_report.tex").exists()
    pdf = ROOT / "report/final_report.pdf"
    checks["report_pdf"] = pdf.exists() and pdf.stat().st_size > 10000
    checks["behavioral_code"] = (ROOT / "code/run_behavioral.py").exists()
    checks["data_dictionary"] = (ROOT / "results/behavioral/data_dictionary.csv").exists()
    checks["readme"] = (ROOT / "README.txt").exists()
    complete_subjects, behavior_error = [], None
    raw_files = sorted((ROOT / "results/behavioral/raw").glob("*.csv"))
    if raw_files:
        try:
            raw = validate_trials(pd.concat([pd.read_csv(x, dtype={"subject_id": str}) for x in raw_files], ignore_index=True), load_manifest())
            for subject, rows in raw[raw.session == "baseline"].groupby("subject_id"):
                if len(rows) == 1200 and rows.stimulus_id.nunique() == 1200 and (rows.phase == "test").sum() == 600:
                    complete_subjects.append(subject)
        except Exception as exc:
            behavior_error = str(exc)
    checks["two_complete_baseline_subjects"] = len(complete_subjects) >= 2 and behavior_error is None
    quality = ROOT / "results/behavioral/quality.json"
    checks["behavioral_analysis_current"] = bool(raw_files and quality.exists() and
            quality.stat().st_mtime >= max(x.stat().st_mtime for x in raw_files))
    video = ROOT / "video/psychophysics_task_demo.mp4"
    video_seconds = None
    checks["group_member_video"] = video.exists() and video.stat().st_size > 5000
    if checks["group_member_video"] and shutil.which("ffprobe"):
        result = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "default=noprint_wrappers=1:nokey=1", str(video)], capture_output=True, text=True)
        try:
            video_seconds = float(result.stdout)
            checks["video_about_one_minute"] = 45 <= video_seconds <= 90
        except ValueError:
            checks["video_about_one_minute"] = False
    checks["report_updated_after_data"] = bool(pdf.exists() and (not raw_files or pdf.stat().st_mtime >= max(x.stat().st_mtime for x in raw_files)))
    return {"complete_for_submission": all(checks.values()), "checks": checks,
            "complete_baseline_subjects": complete_subjects, "behavioral_validation_error": behavior_error,
            "video_seconds": video_seconds,
            "manual_review": "Check participant experience notes, video narration by a group member, CW deadline, and the final PDF."}


def main():
    result = check()
    (ROOT / "submission_status.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))
    return 0 if result["complete_for_submission"] else 2


if __name__ == "__main__":
    sys.exit(main())
