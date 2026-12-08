"""Rebuild the disjoint weather archive for the upwind timing test."""

import argparse
from pathlib import Path
from unittest.mock import patch

import pandas as pd

from phase2_pair2.paths import ROOT

FRESH = ROOT / "data/tirex2-upwind-2022-23"
START = pd.Timestamp("2022-06-01", tz="UTC")
STOP = pd.Timestamp("2023-09-01", tz="UTC")
FIELDS = ("T2M", "P0", "RH2M", "UU", "VV", "RR")


if __name__ == "__main__":
    import phase2_pair2.measurement_perturbations.prepare_measurement_followup as builder

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=FRESH)
    opts = parser.parse_args()
    with patch.multiple(builder, START=START, STOP=STOP, FIELDS=FIELDS):
        builder.acquire(opts.out, ROOT / "data/austria_15km/points_with_labels.csv")
