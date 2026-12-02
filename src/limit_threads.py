"""Cap BLAS/OpenMP before NumPy or PyTorch import.

OpenBLAS and MKL read these once, at first import. Import this module before
either of those, or the cap does nothing. A shell export still wins
(``setdefault``).

# ponytail: 2 threads, not taskset/nice. Pin cores in the shell if two jobs
# on this box contend for the same CPUs.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

_CAP = "2"
_NAMES = (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
)

for _name in _NAMES:
    os.environ.setdefault(_name, _CAP)
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")


def self_check() -> int:
    """Fresh interpreter, no inherited caps: the module sets 2 and does not clobber."""
    import subprocess

    src = str(Path(__file__).resolve().parent)
    base = os.environ.copy()
    for name in (*_NAMES, "TOKENIZERS_PARALLELISM"):
        base.pop(name, None)
    base["PYTHONPATH"] = src
    unset = subprocess.check_output(
        [sys.executable, "-c", "import limit_threads, os; print(os.environ['OMP_NUM_THREADS'])"],
        env=base,
        text=True,
    ).strip()
    if unset != "2":
        raise SystemExit(f"limit_threads self-check: unset env became {unset!r}")
    kept = base.copy()
    kept["OMP_NUM_THREADS"] = "8"
    stayed = subprocess.check_output(
        [sys.executable, "-c", "import limit_threads, os; print(os.environ['OMP_NUM_THREADS'])"],
        env=kept,
        text=True,
    ).strip()
    if stayed != "8":
        raise SystemExit(f"limit_threads self-check: shell export became {stayed!r}")
    print("limit_threads self-check ok")
    return 0


if __name__ == "__main__":
    sys.exit(self_check())
