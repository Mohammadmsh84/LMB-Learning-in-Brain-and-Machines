"""Update numerical report sections and compile the Arad/XePersian PDF twice."""
from pathlib import Path
import shutil
import subprocess
import sys
from common import ROOT
from update_report import main as update

update()
compiler = shutil.which("xelatex")
if compiler is None:
    raise SystemExit("XeLaTeX is required. Install TeX Live or MiKTeX with xepersian, or upload the project to Overleaf and select XeLaTeX.")
for _ in range(2):
    result = subprocess.run([compiler, "-interaction=nonstopmode", "-halt-on-error", "final_report.tex"],
                            cwd=ROOT / "report", capture_output=True, text=True)
    (ROOT / "report/build_stdout.txt").write_text(result.stdout, encoding="utf-8")
    if result.returncode:
        print(result.stdout[-5000:])
        raise SystemExit("Report compilation failed. See report/build_stdout.txt and final_report.log.")
print("Created report/final_report.pdf")
