from pathlib import Path

PAIR = Path(__file__).resolve().parents[1]
ROOT = PAIR.parents[1]
EXPERIMENTS = PAIR / "experiments"
