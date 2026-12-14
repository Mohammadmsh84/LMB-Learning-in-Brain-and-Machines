"""Create the required archive, including a truthful readiness status."""
import hashlib
import json
from pathlib import Path
import zipfile
from common import ROOT
from check_submission import check

OMIT_DIRS = {".cache", ".venv", "venv", "__pycache__", ".git"}
OMIT_SUFFIXES = {".pyc", ".aux", ".log", ".out", ".nav", ".snm", ".toc", ".vrb", ".fls", ".fdb_latexmk"}


def include(path):
    relative = path.relative_to(ROOT)
    return (path.is_file() and not any(part in OMIT_DIRS for part in relative.parts)
            and path.suffix not in OMIT_SUFFIXES and path.name != "build_stdout.txt")


status = check()
(ROOT / "submission_status.json").write_text(json.dumps(status, indent=2))
paths = sorted(p for p in ROOT.rglob("*") if include(p) and p.name != "CHECKSUMS.sha256")
checksums = "\n".join(hashlib.sha256(p.read_bytes()).hexdigest()+"  "+p.relative_to(ROOT).as_posix() for p in paths)+"\n"
(ROOT / "CHECKSUMS.sha256").write_text(checksums)
paths.append(ROOT / "CHECKSUMS.sha256")
destination = ROOT.parent / (ROOT.name + ".zip")
with zipfile.ZipFile(destination, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
    for path in paths:
        archive.write(path, ROOT.name + "/" + path.relative_to(ROOT).as_posix())
with zipfile.ZipFile(destination) as archive:
    error = archive.testzip()
    if error:
        raise RuntimeError(f"Archive CRC failed: {error}")
print(f"Archive: {destination}")
print(f"Files: {len(paths)}; bytes: {destination.stat().st_size}")
print("COMPLETE FOR SUBMISSION" if status["complete_for_submission"] else "PREPARATION PACKAGE: real behavioral trials and/or group video are still required. See submission_status.json.")
