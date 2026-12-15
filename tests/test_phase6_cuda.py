"""Run directly through scripts/phase6.py theory under the project-wide device lock."""

from pathlib import Path
import subprocess
import sys

if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    subprocess.run([sys.executable, "scripts/phase6.py", "theory"], cwd=root, check=True)
