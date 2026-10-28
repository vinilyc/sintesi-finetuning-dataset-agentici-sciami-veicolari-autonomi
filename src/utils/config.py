"""Project configuration loader."""

import os
import sys
from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = PROJECT_ROOT / "configs"


def load_paths() -> dict:
    """Load paths configuration."""
    with open(CONFIG_DIR / "paths.yaml") as f:
        return yaml.safe_load(f)


def setup_carla_api():
    """Add CARLA Python API egg to sys.path."""
    paths = load_paths()
    egg_dir = Path(paths["carla"]["egg"])
    if egg_dir.exists():
        eggs = list(egg_dir.glob("carla-*-py3.*-win_amd64.egg"))
        if eggs:
            egg_path = str(eggs[0])
            if egg_path not in sys.path:
                sys.path.insert(0, egg_path)
            return True
    # Fallback: try pip-installed carla
    try:
        import carla  # noqa: F401
        return True
    except ImportError:
        return False


def setup_sumo():
    """Ensure SUMO_HOME is set."""
    paths = load_paths()
    sumo_home = paths["sumo"]["home"]
    if "SUMO_HOME" not in os.environ:
        os.environ["SUMO_HOME"] = sumo_home
    tools = paths["sumo"]["tools"]
    if tools not in sys.path:
        sys.path.insert(0, tools)
