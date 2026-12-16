"""Run every numerical experiment and regenerate report tables/figures."""
import argparse
import os
import subprocess
import sys
from pathlib import Path
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--skip-bonus", action="store_true",
                        help="Run only the mandatory experiments")
    args = parser.parse_args()
    code = Path(__file__).resolve().parent
    env = os.environ.copy()
    env.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")
    commands = [["breast_cancer.py"], ["eeg_features.py"],
                ["eeg_evaluate.py", "--representation", "handcrafted"]]
    if not args.skip_bonus:
        commands += [["singlem_features.py"],
                     ["eeg_evaluate.py", "--representation", "singlem"]]
    commands += [["make_report_assets.py"], ["validate.py"]]
    for command in commands:
        print("Running:", " ".join(command), flush=True)
        subprocess.run([sys.executable, str(code / command[0]), *command[1:]],
                       check=True, env=env)
if __name__ == "__main__": main()