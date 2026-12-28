"""Run from the repository root. Always write into a new directory."""
import argparse
from pathlib import Path
import traceback

from experiments.scenarios import config
from experiments.stage2 import execute


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/stage2.yaml")
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--replay", type=Path)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("output already exists")
    try:
        execute(config(args.config), args.out, args.replay)
    except Exception:
        if args.out.is_dir():
            (args.out/"failure.txt").write_text(traceback.format_exc(), encoding="utf8")
        raise
