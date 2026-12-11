#!/usr/bin/env python
"""Wrist-only HDF5 SmolVLA fine-tuning; launch directly or with torchrun."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from vision_arm.training.wrist_trainer import main

if __name__ == '__main__':
    main()
