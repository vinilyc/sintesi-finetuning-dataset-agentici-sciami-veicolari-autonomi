"""Raw traces -> curated fine-tuning splits (``data/processed``) and split assignment (``data/splits``)."""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, StrictInt

from src.agents.schema import SCHEMA_VERSION
from src.dataset.curation import SPLITS, assign_splits, balance, reduce_redundancy
from src.dataset.formats import FORMATS, to_sample
from src.dataset.moments import moment_of
from src.dataset.io import episode_dirs, load_episode


class _Config(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Redundancy(_Config):
    keep_every: int = Field(6, ge=1)


class Balance(_Config):
    max_per_class: int = Field(3000, ge=1)
    # 1.8.0: classes are (scenario, maneuver, moment), so that the cap of the common situations no longer
    # discards the rare rules (emergency vehicle, deadlock, missing claim, ...); see src/dataset/moments.py
    by_moment: bool = False


class BuildConfig(_Config):
    raw: str = "data/raw"
    out: str = "data/processed"
    splits: str = "data/splits"
    split: dict[str, float] = Field(default_factory=lambda: {"train": 0.8, "val": 0.1, "test": 0.1})
    seed: int = 42
    formats: list[str] = Field(default_factory=lambda: list(FORMATS))
    redundancy: Redundancy = Redundancy()
    balance: Balance = Balance()
    # conflict of every crossing claim in the prompt (formats.conflict_feature);
    # true = full (reason and side, v3+t18c), result = only yes (crossing) / yes (merge) / no
    conflict_feature: bool | Literal["full", "result"] = False
    # at the intersection at most this many crossing claims in full in the prompt, the others in
    # one summary line (formats.v2v_view); None = no cap
    v2v_cap: StrictInt | None = Field(None, ge=0)  # strict: a YAML 'true' must not become a cap of 1
    # at the intersection one line says whether the vehicle ahead is moving (formats.leader_line)
    leader_moving: bool = False


def build(config: BuildConfig, root: Path, progress=print) -> dict[str, Any]:
    raw, out, splits_dir = root / config.raw, root / config.out, root / config.splits
    for fmt in config.formats:
        if fmt not in FORMATS:
            raise ValueError(f"unknown format {fmt!r}; available: {FORMATS}")
        (out / fmt).mkdir(parents=True, exist_ok=True)
    splits_dir.mkdir(parents=True, exist_ok=True)

    dirs = episode_dirs(raw)
    if not dirs:
        raise FileNotFoundError(f"no episode found in {raw}")
    infos = []
    for d in dirs:
        gen = d / "generation.json"
        info = json.loads(gen.read_text(encoding="utf-8")) if gen.exists() else {}
        infos.append({"episode_id": d.name, "scenario": d.parent.name, "kind": info.get("kind", "manual"),
                      "forced": info.get("forced", [])})
    assignment = assign_splits(infos, config.split, config.seed)

    counts: dict[str, Counter] = defaultdict(Counter)
    train_keys: list[tuple[str, ...]] = []  # balancing class of every train sample, in file order
    files = {(fmt, s): open(out / fmt / (f"{s}.jsonl" if s != "train" else "train.unbalanced.jsonl"), "w",
                            encoding="utf-8")
             for fmt in config.formats for s in SPLITS}
    try:
        for i, d in enumerate(dirs, 1):
            ep = load_episode(d)
            split = assignment[ep.episode_id]
            kept = reduce_redundancy(ep.records, config.redundancy.keep_every)
            c = counts[ep.scenario]
            c["episodes"] += 1
            c["raw_records"] += ep.n_lines
            c["invalid_records"] += len(ep.invalid)
            c["after_redundancy"] += len(kept)
            c[f"{split}_episodes"] += 1
            meta = {"split": split, "episode_kind": ep.kind, "edge_cases": ep.edge_cases}
            for r in kept:
                moment = moment_of(r)
                row_meta = {**meta, "moment": moment} if config.balance.by_moment else meta
                for fmt in config.formats:
                    sample = to_sample(r, fmt, row_meta, config.conflict_feature, config.v2v_cap, config.leader_moving)
                    files[(fmt, split)].write(json.dumps(sample, ensure_ascii=False) + "\n")
                if split == "train":
                    key = (r.scenario, r.action.maneuver.value)
                    train_keys.append((*key, moment) if config.balance.by_moment else key)
                else:
                    c[f"{split}_samples"] += 1
            if i % 25 == 0 or i == len(dirs):
                progress(f"[{i}/{len(dirs)}] episodes processed")
    finally:
        for f in files.values():
            f.close()

    # Class balancing of the train split: same selection for every format (formats stay aligned).
    keep = set(balance(range(len(train_keys)), lambda i: train_keys[i], config.balance.max_per_class, config.seed))
    for fmt in config.formats:
        src = out / fmt / "train.unbalanced.jsonl"
        with open(src, encoding="utf-8") as fin, open(out / fmt / "train.jsonl", "w", encoding="utf-8") as fout:
            for i, line in enumerate(fin):
                if i in keep:
                    fout.write(line)
        src.unlink()
    for i in keep:
        counts[train_keys[i][0]]["train_samples"] += 1
    for key in train_keys:
        counts[key[0]]["train_before_balance"] += 1
    moments: dict[str, Counter] = defaultdict(Counter)
    if config.balance.by_moment:
        for i, key in enumerate(train_keys):
            moments[key[0]][f"{key[2]} before balance"] += 1
            if i in keep:
                moments[key[0]][key[2]] += 1

    (splits_dir / "episodes.json").write_text(json.dumps({
        "seed": config.seed,
        "fractions": config.split,
        "stratified_by": ["scenario", "kind", "forced"],
        "episodes": {info["episode_id"]: {**info, "split": assignment[info["episode_id"]]} for info in infos},
    }, indent=2), encoding="utf-8")
    stats = {
        "schema_version": SCHEMA_VERSION,
        "config": config.model_dump(mode="json"),
        "per_scenario": {k: dict(sorted(v.items())) for k, v in sorted(counts.items())},
        "totals": dict(sum((Counter(v) for v in counts.values()), Counter())),
        **({"train_moments": {k: dict(sorted(v.items())) for k, v in sorted(moments.items())}}
           if config.balance.by_moment else {}),
    }
    (out / "stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    return stats
