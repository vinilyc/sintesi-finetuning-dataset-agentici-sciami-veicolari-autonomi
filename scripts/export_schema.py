"""Export the JSON Schema of the dataset records to ``docs/schema/``."""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.agents.schema import SCHEMA_VERSION, DecisionStep, EpisodeMetadata  # noqa: E402
from src.utils.config import PROJECT_ROOT  # noqa: E402


def main() -> None:
    out = PROJECT_ROOT / "docs" / "schema"
    out.mkdir(parents=True, exist_ok=True)
    for name, model in (("decision_step", DecisionStep), ("episode_metadata", EpisodeMetadata)):
        schema = model.model_json_schema()
        schema["$id"] = f"{name}-v{SCHEMA_VERSION}"
        path = out / f"{name}.schema.json"
        path.write_text(json.dumps(schema, indent=2), encoding="utf-8")
        print(f"wrote {path}")


if __name__ == "__main__":
    main()
