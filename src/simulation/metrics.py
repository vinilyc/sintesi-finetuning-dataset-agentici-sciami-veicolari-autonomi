"""Scenario-independent episode statistics."""

from __future__ import annotations

from collections import Counter

from src.agents.schema import DecisionStep


class EpisodeStats:
    def __init__(self) -> None:
        self.collisions: list[tuple[float, str, str]] = []
        self.teleports: list[tuple[float, str]] = []
        self.departed = 0
        self.arrived = 0
        self.agents: set[str] = set()

    def update(self, time: float, departed: list[str], arrived: list[str],
               collisions: list[tuple[str, str]], teleported: list[str]) -> None:
        self.departed += len(departed)
        self.arrived += len(arrived)
        self.collisions += [(time, a, b) for a, b in collisions]
        self.teleports += [(time, v) for v in teleported]

    def summary(self, records: list[DecisionStep], channel_stats: Counter, sim_time: float) -> dict:
        maneuvers = Counter(r.action.maneuver.value for r in records)
        risks = Counter(r.reasoning.risk.level.value for r in records)
        roles = Counter(r.agent.role.value for r in records)
        ttcs = [r.reasoning.risk.min_ttc for r in records if r.reasoning.risk.min_ttc is not None]
        speeds = [r.perception.ego.speed for r in records]
        agent_collisions = sum(1 for _, a, b in self.collisions if a.startswith("ag_") or b.startswith("ag_"))
        return {
            "sim_time_s": round(sim_time, 2),
            "vehicles_departed": self.departed,
            "vehicles_arrived": self.arrived,
            "n_agents": len(self.agents),
            "n_decisions": len(records),
            "collisions": len(self.collisions),
            "collisions_involving_agents": agent_collisions,
            "collision_events": [{"time": t, "collider": a, "victim": b} for t, a, b in self.collisions],
            "teleports": len(self.teleports),
            "mean_agent_speed": round(sum(speeds) / len(speeds), 3) if speeds else None,
            "min_ttc": round(min(ttcs), 3) if ttcs else None,
            "maneuver_distribution": dict(sorted(maneuvers.items())),
            "risk_distribution": dict(sorted(risks.items())),
            "role_distribution": dict(sorted(roles.items())),
            "messages": dict(sorted(channel_stats.items())),
        }
