"""Open this file in PsychoPy Standalone's Coder, then click Run."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.argv = [__file__, "--gui"]
from run_behavioral import main

main()
