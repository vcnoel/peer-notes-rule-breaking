#!/usr/bin/env python3
"""Run the preregistered CPU-only kernel measurement-error calibration."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from spectral_security.p1.kernel_power_v6 import main

if __name__ == "__main__":
    main()
