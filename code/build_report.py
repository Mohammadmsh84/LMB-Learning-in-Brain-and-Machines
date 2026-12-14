"""Compile report.tex twice with XeLaTeX, preserving a readable build log."""
import argparse
import os
from pathlib import Path
import shutil
import subprocess
from common import ROOT
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--format", type=Path, help="Optional local xelatex.fmt")
    parser.add_argument("--texmf-dir", type=Path, help="Optional additional TeX tree")
    args = parser.parse_args()
    engine = shutil.which("xelatex")
    if engine is None:
        raise SystemExit("Install TeX Live/XeLaTeX, xepersian and Persian support.")
    build = ROOT / "_build"
    build.mkdir(exist_ok=True)
    env = os.environ.copy()
    if args.texmf_dir:
        env["TEXINPUTS"] = ".:" + str(args.texmf_dir.resolve() / "tex") + "//:" + \
            "/usr/share/texlive/texmf-dist/tex//:" + env.get("TEXINPUTS", "")
        env["TEXFONTS"] = "/usr/share/texlive/texmf-dist/fonts//:/usr/share/texmf/fonts//:"
    command = [engine, "-interaction=nonstopmode", "-halt-on-error",
               "-file-line-error", f"-output-directory={build}"]
    if args.format: command.append("-fmt=" + str(args.format.resolve()))
    command.append("report.tex")
    with (build / "report_compile.log").open("w", encoding="utf-8") as log:
        for pass_number in range(1, 5):
            log.write(f"\nXeLaTeX pass {pass_number}\n"); log.flush()
            result = subprocess.run(command, cwd=ROOT, env=env,
                                    stdout=log, stderr=subprocess.STDOUT)
            if result.returncode:
                raise SystemExit(f"Compilation failed; see {build/'report_compile.log'}")
            transcript = (build / "report.log").read_text(errors="replace")
            if pass_number >= 2 and "Rerun to get" not in transcript and \
                    "Label(s) may have changed" not in transcript:
                break
    shutil.copy2(build / "report.pdf", ROOT / "report.pdf")
    print("Created", ROOT / "report.pdf")
if __name__ == "__main__": main()