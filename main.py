"""
main.py
-------
Entry point for local execution.
On Kaggle, run the notebook directly — this file is for local/CI use.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "src"))

from pipeline import run_pipeline

if __name__ == "__main__":
    run_pipeline()
