"""Run every experiment in order. Takes roughly 10-20 minutes on a laptop.

    python run_all.py           # everything
    python run_all.py 02 04     # only experiments whose name starts with 02 or 04
"""
import subprocess
import sys
from pathlib import Path

here = Path(__file__).parent / "experiments"
wanted = sys.argv[1:]
scripts = sorted(p for p in here.glob("[0-9]*.py") if not wanted or p.name[:2] in wanted)

for s in scripts:
    print(f"\n=== {s.name} ===", flush=True)
    subprocess.run([sys.executable, s.name], cwd=here, check=True)
