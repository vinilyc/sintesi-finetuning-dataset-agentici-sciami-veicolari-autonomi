"""Stage `build`: curate the raw traces into fine-tuning splits (data/processed, data/splits).

Examples:
    python scripts/build_dataset.py
    python scripts/build_dataset.py --raw data/raw_pilot --out data/processed_pilot --splits data/splits_pilot
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.dataset.build import BuildConfig, build  # noqa: E402
from src.utils.config import CONFIG_DIR, PROJECT_ROOT  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, default=CONFIG_DIR / "dataset.yaml")
    parser.add_argument("--raw", help="override build.raw")
    parser.add_argument("--out", help="override build.out")
    parser.add_argument("--splits", help="override build.splits")
    args = parser.parse_args()

    with open(args.config, encoding="utf-8") as f:
        config = BuildConfig.model_validate(yaml.safe_load(f)["build"])
    for key in ("raw", "out", "splits"):
        if getattr(args, key):
            setattr(config, key, getattr(args, key))
    stats = build(config, PROJECT_ROOT)
    print(json.dumps(stats["totals"], indent=2))


if __name__ == "__main__":
    main()
