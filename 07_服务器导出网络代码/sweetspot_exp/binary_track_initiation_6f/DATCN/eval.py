from __future__ import annotations

from pathlib import Path
import sys

if __package__ is None or __package__ == "":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from binary_track_initiation_6f.DATCN.model import DATCN
from binary_track_initiation_6f.common.training import eval_cli


if __name__ == "__main__":
    eval_cli("DATCN", DATCN)
