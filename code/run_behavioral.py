"""Real PsychoPy task. Never fabricates participant responses.

Run with PsychoPy Standalone Coder, or an environment that already has PsychoPy.
Primary decision RT is measured from the stimulus-onset flip. A second RT is
measured from the choice-prompt onset. The actual frame durations are logged.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

from common import (ROOT, frame_counts, load_image, load_manifest, read_config,
                    rotation_angle, scrambled_mask)
from behavioral_plan import FIELDS, block_summary, build_schedule


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--subject")
    parser.add_argument("--session", choices=["baseline", "noise", "rotation", "demo"], default="baseline")
    parser.add_argument("--animal-key", choices=["f", "j"], default="f")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--allow-approximate", action="store_true")
    parser.add_argument("--windowed", action="store_true", help="Preview only; use fullscreen for data collection")
    parser.add_argument("--gui", action="store_true")
    args = parser.parse_args()
    try:
        from psychopy import core, event, gui, visual
        from psychopy.hardware import keyboard
    except ImportError as exc:
        raise SystemExit("Open code/start_task.py in PsychoPy Standalone Coder and press Run. "
                         "PsychoPy is intentionally separate from the model environment.") from exc
    if args.gui or args.subject is None:
        settings = {"Anonymous ID": "P01", "Session": ["baseline", "noise", "rotation", "demo"],
                    "Animal key": ["f", "j"], "Resume existing session": False,
                    "Allow approximate timing": False}
        dialog = gui.DlgFromDict(settings, title="Animal categorization - participant settings")
        if not dialog.OK:
            return
        args.subject, args.session = settings["Anonymous ID"], settings["Session"]
        args.animal_key = settings["Animal key"]
        args.resume = settings["Resume existing session"]
        args.allow_approximate = settings["Allow approximate timing"]
    cfg, manifest = read_config(), load_manifest()
    schedule = build_schedule(manifest, args.subject)
    raw_dir = ROOT / "results/behavioral/raw"
    plans = ROOT / "results/behavioral/plans"
    plans.mkdir(parents=True, exist_ok=True)
    raw_dir.mkdir(parents=True, exist_ok=True)
    plan_path = plans / f"{args.subject}_schedule.csv"
    if plan_path.exists():
        old = pd.read_csv(plan_path)
        if not old.equals(schedule):
            raise RuntimeError("Stored schedule differs: do not change the manifest after collecting data.")
    else:
        schedule.to_csv(plan_path, index=False)
    if args.session == "demo":
        selected = schedule[schedule.session == "baseline"].head(6).copy()
        selected["is_practice"] = 1
        selected["session"] = "demo"
        output = ROOT / "video" / f"{args.subject}_demo.csv"
    else:
        selected = schedule[schedule.session == args.session].copy()
        output = raw_dir / f"{args.subject}_{args.session}.csv"
    if args.windowed and args.session != "demo":
        raise SystemExit("Windowed mode is restricted to demo. Collect real trials in fullscreen.")
    if args.session != "baseline" and args.session != "demo":
        baseline_path = raw_dir / f"{args.subject}_baseline.csv"
        if not baseline_path.exists() or len(pd.read_csv(baseline_path)) != 1200:
            raise SystemExit("Complete this participant's baseline before the optional challenge sessions.")
    if output.exists() and not args.resume:
        raise SystemExit(f"{output.name} exists. Select Resume to continue; no file was overwritten.")
    previous = pd.read_csv(output).to_dict("records") if output.exists() else []
    if previous and any(str(row["animal_key"]) != args.animal_key for row in previous):
        raise SystemExit("Key mapping cannot change when resuming a session.")
    completed = {int(row["trial"]) for row in previous}
    non_animal_key = "j" if args.animal_key == "f" else "f"
    win = visual.Window(size=(1024, 768), fullscr=not args.windowed, units="pix", color=0,
                        colorSpace="rgb", waitBlanking=True, checkTiming=True)
    kb = keyboard.Keyboard()
    text = visual.TextStim(win, height=25, color="white", wrapWidth=900, font="Arial")
    fixation = visual.TextStim(win, text="+", height=36, color="white")
    prompt = visual.TextStim(win, height=27, color="white", wrapWidth=900,
                            text=f"Animal?\n\n{args.animal_key.upper()} = Animal     {non_animal_key.upper()} = Non-animal")
    slider = visual.Slider(win, ticks=(0, 25, 50, 75, 100), labels=("0", "25", "50", "75", "100"),
                           granularity=0, size=(700, 60), pos=(0, -50), units="pix",
                           style="rating", labelHeight=20)
    confidence_title = visual.TextStim(win, height=25, pos=(0, 140), wrapWidth=900,
                                      text="How confident are you that YOUR CHOICE is correct?\n0 = not confident at all; 100 = completely confident\nClick the scale, then press ENTER to confirm.")

    def wait_page(message, require="space"):
        text.text = message
        event.clearEvents()
        while True:
            text.draw()
            win.flip()
            keys = event.getKeys(keyList=[require, "escape"])
            if "escape" in keys:
                raise KeyboardInterrupt
            if require in keys:
                return

    def phase(drawable, count, on_first=None):
        stamps = []
        for index in range(count):
            if drawable is not None:
                drawable.draw()
            if index == 0 and on_first is not None:
                win.callOnFlip(on_first)
            stamps.append(win.flip())
            if kb.getKeys(keyList=["escape"], waitRelease=False):
                raise KeyboardInterrupt
        return stamps

    try:
        hz = win.getActualFrameRate(nIdentical=20, nMaxFrames=240, nWarmUpFrames=60)
        if hz is None:
            raise RuntimeError("A stable refresh rate could not be measured. Check display settings and retry.")
        frames = frame_counts(float(hz), args.allow_approximate)
        nominal = {name: 1000*value/hz for name, value in frames.items()}
        info = {"subject_id": args.subject, "session": args.session, "refresh_hz": hz,
                "planned_frames": frames, "quantized_duration_ms": nominal,
                "requested_duration_ms": {"fixation": 500, "stimulus": 20, "isi": 30, "mask": 80},
                "animal_key": args.animal_key, "non_animal_key": non_animal_key,
                "decision_rt_origin": "stimulus onset", "windowed": args.windowed}
        (output.with_suffix(".timing.json")).write_text(json.dumps(info, indent=2))
        wait_page("This is an animal / non-animal visual experiment.\n\n"
                  "Participation is voluntary. Press ESC at any time to stop.\n"
                  "Only the anonymous participant code is saved.\n\n"
                  "Press SPACE to agree and continue.")
        wait_page(f"Look at the center (+). A very brief image and a mask will appear.\n\n"
                  f"Then press {args.animal_key.upper()} for ANIMAL or {non_animal_key.upper()} for NON-ANIMAL.\n\n"
                  "Next rate how sure you are that your OWN CHOICE is correct (0-100).\n"
                  "Rate correctness of the choice, not image visibility or familiarity.\n"
                  "Use low confidence for a guess and high confidence for a sure choice.\n\n"
                  "Click the scale and press ENTER. There is no correct confidence rating.\n"
                  f"Display: {hz:.2f} Hz; image {nominal['stimulus']:.2f} ms, ISI {nominal['isi']:.2f} ms.\n\n"
                  "Press SPACE to begin.")
        first_write = not output.exists()
        with output.open("a", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=FIELDS)
            if first_write:
                writer.writeheader()
                handle.flush()
            for block, block_rows in selected.groupby("block", sort=False):
                pending = block_rows[~block_rows.trial.isin(completed)]
                if pending.empty:
                    continue
                wait_page(f"Block {block} - {args.session}\n\n"
                          "Please rest. Images will load before the block starts.\n"
                          "Press SPACE when ready.")
                textures = []
                text.text = "Loading images..."
                text.draw()
                win.flip()
                for item in pending.to_dict("records"):
                    image = load_image(item, item["condition"], cfg)
                    mask = scrambled_mask(image, item["stimulus_id"])
                    textures.append((item,
                                     visual.ImageStim(win, image=image*2-1, size=(256, 256), units="pix", interpolate=False),
                                     visual.ImageStim(win, image=mask*2-1, size=(256, 256), units="pix", interpolate=False)))
                for item, image_stim, mask_stim in textures:
                    kb.clearEvents()
                    fix_stamps = phase(fixation, frames["fixation"])

                    def reset_decision_clock():
                        kb.clock.reset()
                        kb.clearEvents()

                    stim_stamps = phase(image_stim, frames["stimulus"], reset_decision_clock)
                    isi_stamps = phase(None, frames["isi"])
                    mask_stamps = phase(mask_stim, frames["mask"])
                    timing = {}

                    def start_choice_prompt():
                        kb.clearEvents()
                        timing["prompt_rt_zero"] = kb.clock.getTime()

                    prompt.draw()
                    win.callOnFlip(start_choice_prompt)
                    prompt_stamp = win.flip()
                    choice = None
                    decision_rt = prompt_rt = None
                    while kb.clock.getTime() - timing["prompt_rt_zero"] < cfg["decision_timeout_seconds"]:
                        keys = kb.getKeys(keyList=[args.animal_key, non_animal_key, "escape"], waitRelease=False, clear=True)
                        if any(key.name == "escape" for key in keys):
                            raise KeyboardInterrupt
                        if keys:
                            response = min(keys, key=lambda key: key.rt)
                            choice = int(response.name == args.animal_key)
                            decision_rt = 1000 * response.rt
                            prompt_rt = 1000 * (response.rt - timing["prompt_rt_zero"])
                            break
                        prompt.draw()
                        win.flip()
                    confidence, confidence_rt = None, None
                    status = "choice_timeout" if choice is None else "complete"
                    if choice is not None:
                        slider.reset()
                        confidence_clock = core.Clock()
                        event.clearEvents()
                        confidence_title.draw()
                        slider.draw()
                        win.callOnFlip(confidence_clock.reset)
                        win.flip()
                        while confidence_clock.getTime() < cfg["confidence_timeout_seconds"]:
                            confidence_title.draw()
                            slider.draw()
                            win.flip()
                            keys = event.getKeys(keyList=["return", "escape"])
                            if "escape" in keys:
                                raise KeyboardInterrupt
                            if "return" in keys and slider.getRating() is not None:
                                confidence = float(slider.getRating())
                                confidence_rt = confidence_clock.getTime()*1000
                                break
                        if confidence is None:
                            status = "confidence_timeout"
                    intervals = np.diff(stim_stamps + isi_stamps + mask_stamps + [prompt_stamp])
                    dropped = int(np.sum(intervals > 1.5/hz))
                    row = {field: item.get(field, "") for field in FIELDS}
                    row.update(choice=choice, correct=int(choice == item["true_label"]) if choice is not None else None,
                               confidence=confidence, decision_rt_ms=decision_rt,
                               decision_prompt_rt_ms=prompt_rt, confidence_rt_ms=confidence_rt,
                               status=status, animal_key=args.animal_key, non_animal_key=non_animal_key,
                               refresh_hz=float(hz), approximate_timing=int(args.allow_approximate),
                               fixation_frames=frames["fixation"], stimulus_frames=frames["stimulus"],
                               isi_frames=frames["isi"], mask_frames=frames["mask"],
                               fixation_actual_ms=1000*(stim_stamps[0]-fix_stamps[0]),
                               stimulus_actual_ms=1000*(isi_stamps[0]-stim_stamps[0]),
                               isi_actual_ms=1000*(mask_stamps[0]-isi_stamps[0]),
                               mask_actual_ms=1000*(prompt_stamp-mask_stamps[0]),
                               soa_actual_ms=1000*(mask_stamps[0]-stim_stamps[0]),
                               dropped_frames=dropped, timing_ok=int(dropped == 0),
                               max_frame_interval_ms=float(intervals.max()*1000),
                               rotation_degrees=rotation_angle(item["stimulus_id"], cfg) if item["condition"] == "rotation" else 0,
                               noise_sd=cfg["noise_sd"] if item["condition"] == "noise" else 0)
                    writer.writerow(row)
                    handle.flush()
                    previous.append(row)
                current = [row for row in previous if int(row["block"]) == block]
                wait_page("Block complete\n\n" + block_summary(current) +
                          "\n\nPress SPACE after resting to continue.")
                del textures
        wait_page("Session complete. Your data have been saved.\n\nThank you. Press SPACE to close.")
    except KeyboardInterrupt:
        print("Stopped. Completed rows are saved; select Resume to continue this session.")
    finally:
        win.close()
    print(f"Saved {output}")


if __name__ == "__main__":
    main()
