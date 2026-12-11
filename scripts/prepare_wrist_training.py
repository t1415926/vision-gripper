#!/usr/bin/env python
"""Build grouped wrist-only splits and train-only normalization from the success index."""
import argparse
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from vision_arm.training.wrist_data import prepare_manifest

if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--index', required=True)
    p.add_argument('--output', required=True)
    p.add_argument('--val-fraction', type=float, default=.1)
    p.add_argument('--seed', type=int, default=42)
    a = p.parse_args()
    prepare_manifest(a.index, a.output, a.val_fraction, a.seed)
