import subprocess
import sys
from pathlib import Path


def test_released_predictions():
    root = Path(__file__).resolve().parents[1]
    subprocess.run(
        [sys.executable, str(root / "reproducibles_lab/transfer/verify.py")],
        check=True,
    )
