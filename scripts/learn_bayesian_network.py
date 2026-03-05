#!/usr/bin/env python3
from __future__ import annotations

import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
ROOT_S = str(ROOT)
if ROOT_S in sys.path:
    sys.path.remove(ROOT_S)
sys.path.insert(0, ROOT_S)

from bn.learn_bayesian_network import main


if __name__ == "__main__":
    main()

