"""Single entry point: runs the four pipeline steps in order."""
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
STEPS = [
    ("src/01_prepare.py", "Step 1: prepare and validate the data"),
    ("src/02_eda.py", "Step 2: exploratory analysis and figures"),
    ("src/03_models.py", "Step 3: model comparison, tuning and thresholds"),
    ("src/04_interpret.py", "Step 4: interpretation and final figures"),
]

if __name__ == "__main__":
    t_all = time.time()
    for script, name in STEPS:
        print(f"\n========== {name} ==========", flush=True)
        t0 = time.time()
        code = subprocess.run([sys.executable, "-u", str(ROOT / script)], cwd=ROOT).returncode
        if code != 0:
            sys.exit(f"{script} failed with exit code {code}")
        print(f"done in {time.time() - t0:.0f}s", flush=True)
    print(f"\nAll steps finished in {(time.time() - t_all) / 60:.1f} min")
