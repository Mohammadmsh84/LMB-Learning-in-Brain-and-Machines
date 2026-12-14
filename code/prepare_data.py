"""Download the author's stimulus set, verify it, and freeze a balanced split."""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
from pathlib import Path
import time
from urllib.parse import quote
from urllib.request import Request, urlopen

import numpy as np
import pandas as pd
from PIL import Image

from common import ROOT, FOLDER_CATEGORY, read_config


def fetch(url: str) -> bytes:
    last = None
    for attempt in range(4):
        try:
            with urlopen(Request(url, headers={"User-Agent": "MLB-course-project/1.0"}), timeout=60) as response:
                return response.read()
        except Exception as exc:
            last = exc
            time.sleep(0.5 * (attempt + 1))
    raise RuntimeError(f"Could not download {url}: {last}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--offline", action="store_true", help="Verify bundled images without internet")
    args = parser.parse_args()
    cfg = read_config()
    data = ROOT / "data"
    data.mkdir(exist_ok=True)
    repo, revision = cfg["dataset_repo"], cfg["dataset_revision"]
    index = data / "dataset_info.json"
    if not args.offline:
        if not index.exists():
            index.write_bytes(fetch(f"https://huggingface.co/api/datasets/{repo}/revision/{revision}"))
        card = data / "DATASET_CARD.md"
        if not card.exists():
            card.write_bytes(fetch(f"https://huggingface.co/datasets/{repo}/raw/{revision}/README.md"))
    if not index.exists():
        raise FileNotFoundError("Missing dataset_info.json. Run once without --offline.")
    info = json.loads(index.read_text())
    paths = sorted(entry["rfilename"] for entry in info["siblings"]
                   if entry["rfilename"].lower().endswith((".jpg", ".jpeg", ".png")))
    expected = Counter({f"{label}/{category}": 150 for label in ["Targets", "Distractors"]
                        for category in FOLDER_CATEGORY})
    if len(paths) != 1200 or Counter("/".join(p.split("/")[:2]) for p in paths) != expected:
        raise ValueError("The dataset must contain exactly 150 images in each of 8 cells.")

    def install(relative):
        dest = data / "images" / relative
        if not dest.exists():
            if args.offline:
                raise FileNotFoundError(dest)
            content = fetch(f"https://huggingface.co/datasets/{repo}/resolve/{revision}/{quote(relative)}")
            dest.parent.mkdir(parents=True, exist_ok=True)
            temp = dest.with_suffix(dest.suffix + ".part")
            temp.write_bytes(content)
            Image.open(temp).verify()
            temp.replace(dest)
        with Image.open(dest) as image:
            if image.size != (256, 256):
                raise ValueError(f"Invalid dimensions for {relative}: {image.size}")
            pixel_hash = hashlib.sha256(image.convert("L").tobytes()).hexdigest()
        return {"stimulus_id": relative.rsplit(".", 1)[0].replace("/", "_"),
                "relative_path": relative,
                "true_label": int(relative.startswith("Targets/")),
                "category": FOLDER_CATEGORY[relative.split("/")[1]],
                "sha256": hashlib.sha256(dest.read_bytes()).hexdigest(),
                "pixel_sha256": pixel_hash}

    rows = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(install, p) for p in paths]
        for i, future in enumerate(as_completed(futures), 1):
            rows.append(future.result())
            if i % 100 == 0:
                print(f"Verified {i}/1200 images", flush=True)
    manifest = pd.DataFrame(rows).sort_values("relative_path").reset_index(drop=True)
    manifest["split"] = ""
    rng = np.random.default_rng(cfg["seed"])
    # The source contains seven cross-category pairs of pixel-identical images.
    # Keep every duplicate group in ONE split, then fill quotas with singleton images.
    duplicate_mask = manifest.pixel_sha256.duplicated(False)
    for _, group in manifest[duplicate_mask].groupby("pixel_sha256", sort=True):
        if group.true_label.nunique() != 1:
            raise ValueError("A pixel-identical group has contradictory class labels.")
        chosen = rng.choice(["fit", "validation", "test"], p=[0.4, 0.1, 0.5])
        manifest.loc[group.index, "split"] = chosen
    quotas = {"fit": 60, "validation": 15, "test": 75}
    for _, group in manifest.groupby(["category", "true_label"], sort=True):
        indices = rng.permutation(group[group.split == ""].index.to_numpy())
        start = 0
        for split, quota in quotas.items():
            remaining = quota - int((group.split == split).sum())
            if remaining < 0:
                raise ValueError("Duplicate grouping exceeded a stratum quota.")
            manifest.loc[indices[start:start+remaining], "split"] = split
            start += remaining
        if start != len(indices):
            raise RuntimeError("Invalid stratified group allocation.")
    if manifest.groupby("pixel_sha256").split.nunique().max() != 1:
        raise RuntimeError("Pixel-identical images crossed split boundaries.")
    manifest[duplicate_mask].to_csv(data / "duplicates.csv", index=False)
    audit = {"n_files": len(manifest), "n_unique_pixel_images": manifest.pixel_sha256.nunique(),
             "n_duplicate_groups": manifest.loc[duplicate_mask, "pixel_sha256"].nunique(),
             "n_files_in_duplicate_groups": int(duplicate_mask.sum()),
             "pixel_identical_groups_crossing_splits": 0,
             "policy": "Assign duplicate groups to one split; fill exact class/category quotas with singleton images."}
    (data / "audit.json").write_text(json.dumps(audit, indent=2))
    output = data / "manifest.csv"
    if output.exists():
        old = pd.read_csv(output)
        if not old.equals(manifest):
            raise RuntimeError("An existing split differs. Preserve the old manifest; do not silently resplit.")
    else:
        manifest.to_csv(output, index=False)
    manifest.groupby(["split", "category", "true_label"]).size().rename("n").to_csv(data / "split_counts.csv")
    print("Ready: fit=480, validation=120, test=600. All 1200 image files verified.")


if __name__ == "__main__":
    main()
