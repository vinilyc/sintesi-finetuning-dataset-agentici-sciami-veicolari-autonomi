"""Conversion of decision traces into fine-tuning samples (chat format).

Two target formats share the same prompt:

* ``instruct``: the assistant answers with the decision only (JSON);
* ``cot``: the assistant first writes the typed reasoning steps, then the decision.

The prompt contains only what the agent could know at decision time
(perception, V2V inbox, own profile): options, utilities and outcomes stay out
of it.  The decision JSON is the training target and is machine-checkable, so
the same converter is used to score a model in the evaluation phase.
"""

from __future__ import annotations

import json
import re
from typing import Any

from src.agents.policies.common import safe_gap
from src.agents.policies.merge import INTENT_TTL, merge_gap, merge_urgency
from src.agents.schema import (LEADING_RELATIONS, AgentProfile, DecisionStep, Maneuver, NeighborObservation, Relation,
                               Topic, V2VMessage)

FORMATS = ("instruct", "cot")

SYSTEM_PROMPT = (
    "You are the decision module of a connected autonomous vehicle that is part of a cooperative swarm. "
    "Every 0.5 s you receive your own state, the road context, the vehicles detected by your sensors and the "
    "V2V messages received since the last decision, plus your memory (own state, requests sent and their replies, "
    "messages received earlier). Choose the next high-level maneuver among: "
    + ", ".join(m.value for m in Maneuver)
    + ". You may also send V2V messages (performatives: inform, request, accept, reject, warn). "
    "Answer with a JSON object {\"maneuver\", \"target_speed\", \"messages\"}."
)
COT_INSTRUCTION = (
    "Think step by step inside <reasoning>...</reasoning>, one line per step tagged with its kind "
    "(observe, assess_risk, recall, infer_intent, communicate, consider_options, decide), "
    "then give the decision JSON inside <decision>...</decision>."
)
INSTRUCT_INSTRUCTION = "Give only the decision JSON."

SCENARIO_CONTEXT = {
    "lane_merge": "Highway on-ramp: ramp vehicles must merge from a finite acceleration lane into a two-lane "
                  "highway, negotiating gaps with mainline vehicles over V2V.",
    "unsignalized_intersection": "Four-way intersection without traffic lights: connected vehicles negotiate the "
                                 "crossing order with V2V claims; legacy vehicles follow the right-before-left rule.",
    "adaptive_convoy": "Two-lane highway with a platoon using cooperative adaptive cruise control; it must react to "
                       "hard braking, cut-ins, V2V degradation, speed-limit changes and join requests.",
}

# Facts of the policy state kept in the traces but not shown to the model.  The experts never decide
# from their previous maneuver, yet consecutive labels nearly always repeat it (a merger stopped on the
# acceleration lane stays stopped in 92% of the samples): with it in the prompt the model learns to copy
# it (causal confusion) and, in closed loop, stays locked in its own last maneuver.
HIDDEN_FACTS = frozenset({"last_maneuver"})

_TARGET_LANE = (Relation.LEFT_LEAD, Relation.LEFT_FOLLOW)  # of a vehicle on the acceleration lane
_REASONING_LINE = re.compile(r"^\[(\w+)\] (.+)$")
_TAG = re.compile(r"<(reasoning|decision)>\s*(.*?)\s*</\1>", re.S)


def _num(x: float | None, unit: str = "", nd: int = 2) -> str:
    return "n/a" if x is None else f"{x:.{nd}f}{unit}"


def _compact(content: dict[str, Any]) -> str:
    return json.dumps(content, separators=(", ", ": "), sort_keys=True)


def _safe_gap(n: NeighborObservation, speed: float, profile: AgentProfile,
              merge_urgency_: float | None = None) -> float | None:
    """Safe gap between ego and a vehicle of its own or an adjacent lane, for ego's profile.

    Derived from the perceived speeds like a safety-envelope layer (standstill gap + time headway +
    braking margin): without it a small model has to do this arithmetic in its head to follow a
    leader or judge a merge gap, and misjudges it about half of the time.  On the acceleration lane
    (``merge_urgency_`` given) the target-lane neighbours get the gap accepted for merging instead.
    """
    if n.gap is None or n.speed is None or n.relation == Relation.OTHER:
        return None
    if merge_urgency_ is not None and n.relation in (Relation.LEFT_LEAD, Relation.LEFT_FOLLOW):
        if n.relation == Relation.LEFT_LEAD:
            return merge_gap(speed, n.speed, profile, merge_urgency_)
        return merge_gap(n.speed, speed, profile, merge_urgency_)
    if n.relation in LEADING_RELATIONS:
        return safe_gap(speed, n.speed, profile)
    return safe_gap(n.speed, speed, profile)


def _neighbor_line(n: NeighborObservation, speed: float, profile: AgentProfile,
                   merge_urgency_: float | None = None) -> str:
    if n.gap is None:
        where = f"distance {_num(n.distance, ' m', 1)}"
    elif n.gap < 0:
        where = f"alongside (overlap {-n.gap:.1f} m)"
    else:
        where = f"gap {n.gap:.1f} m"
    safe = _safe_gap(n, speed, profile, merge_urgency_)
    if safe is not None:
        where += f" ({'safe to merge' if merge_urgency_ is not None and n.relation in _TARGET_LANE else 'safe'} " \
                 f"{safe:.1f} m)"
    parts = [f"- {n.id} [{n.relation.value}] {where}", f"speed {_num(n.speed, ' m/s')}",
             f"closing {_num(n.closing_speed, ' m/s')}"]
    if n.ttc is not None:
        parts.append(f"TTC {_num(n.ttc, ' s', 1)}")
    if n.relation.value == "other":
        parts.append(f"heading {n.heading:.0f} deg, lane {n.lane_id}")
    return ", ".join(parts)


def _message_line(m: V2VMessage, ego: str) -> str:
    to = "all" if m.receiver is None else ("me" if m.receiver == ego else m.receiver)
    reply = f" in reply to {m.in_reply_to}" if m.in_reply_to else ""
    return f"- [{m.msg_id}] {m.sender} -> {to}: {m.performative.value}/{m.topic.value}{reply} {_compact(m.content)}"


def render_prompt(r: DecisionStep) -> str:
    """Natural-language rendering of everything the agent knows at decision time."""
    a, p = r.agent, r.perception
    e, road = p.ego, p.road
    prof = a.profile
    lines = [
        f"Scenario: {SCENARIO_CONTEXT.get(r.scenario, r.scenario)}",
        f"Time: {r.time:.1f} s",
        f"Agent: {a.id}, role {a.role.value}, {prof.style.value} style, "
        f"{'cooperative' if prof.cooperative else 'non-cooperative'}, desired time headway {prof.time_headway:.2f} s, "
        f"standstill gap {prof.min_gap:.2f} m" + (", EMERGENCY VEHICLE" if prof.emergency else ""),
        f"Ego: speed {e.speed:.2f} m/s, acceleration {e.acceleration:.2f} m/s^2, lane {e.lane_index} "
        f"({road.num_lanes} lanes) on {e.edge_id}, heading {e.heading:.0f} deg, position ({e.x:.1f}, {e.y:.1f})",
        f"Road: speed limit {road.speed_limit:.2f} m/s, distance to lane end {_num(road.distance_to_lane_end, ' m', 1)}, "
        f"distance to junction {_num(road.distance_to_junction, ' m', 1)}, in junction {str(road.in_junction).lower()}"
        + (f", route ahead {' > '.join(road.route_remaining)}" if road.route_remaining else ""),
    ]
    if road.extras:
        lines.append("Context: " + ", ".join(f"{k}={_extra(v)}" for k, v in sorted(road.extras.items())))
    lines.append("Sensors:" if p.neighbors else "Sensors: no vehicle detected")
    urgency = merge_urgency(road.distance_to_lane_end or 0.0) if road.extras.get("on_acceleration_lane") else None
    lines += [_neighbor_line(n, e.speed, prof, urgency) for n in p.neighbors]
    lines += _merger_lines(r)
    lines.append("V2V inbox:" if p.inbox else "V2V inbox: empty")
    lines += [_message_line(m, a.id) for m in p.inbox]
    if r.belief is not None:
        lines += _memory_lines(r)
    return "\n".join(lines)


def _merger_lines(r: DecisionStep) -> list[str]:
    """Merging vehicles known from their V2V merge beacons, projected onto ego's longitudinal axis.

    The latest beacon of each sender received within ``INTENT_TTL`` (inbox and memory, as the expert
    sees it), its position extrapolated to now with the announced speed: the same fusion the expert
    does before following a merger as a virtual leader or stopping behind a stuck one.  Without it a
    small model has to subtract positions and timestamps in its head and cannot tell whether a merger
    is ahead of it or alongside.
    """
    e = r.perception.ego
    msgs = list(r.perception.inbox) + (list(r.belief.remembered) if r.belief is not None else [])
    latest: dict[str, V2VMessage] = {}
    for m in msgs:
        c = m.content
        if m.topic != Topic.STATE or c.get("intent") != "merge" or m.sender == r.agent.id                 or c.get("x") is None or c.get("speed") is None or r.time - m.timestamp > INTENT_TTL:
            continue
        if m.sender not in latest or m.timestamp > latest[m.sender].timestamp:
            latest[m.sender] = m
    if not latest:
        return []
    lines = ["Merging vehicles (V2V beacons, position projected to now):"]
    for sender, m in sorted(latest.items()):
        c = m.content
        gap = c["x"] + c["speed"] * (r.time - m.timestamp) - e.x - e.length
        where = (f"{gap:.1f} m ahead of me (safe {safe_gap(e.speed, c['speed'], r.agent.profile):.1f} m)" if gap > 0
                 else f"{-gap:.1f} m behind my front")
        lines.append(f"- {sender} on {c.get('segment')}: {where}, speed {c['speed']:.2f} m/s, "
                     f"distance to lane end {_num(c.get('distance_to_lane_end'), ' m', 1)}")
    return lines


def _ago(r: DecisionStep, t: float) -> str:
    return f"{max(0.0, r.time - t):.1f} s ago"


def _fact(v: Any) -> str:
    if v is None or v == [] or v == {}:
        return "none"
    return _compact(v) if isinstance(v, dict) else _extra(v)


def _memory_lines(r: DecisionStep) -> list[str]:
    """The agent's own memory: policy state, own requests and replies, own recent messages, earlier messages."""
    b, ego = r.belief, r.agent.id
    facts = sorted((k, v) for k, v in b.facts.items() if k not in HIDDEN_FACTS)
    lines = ["Memory:", "- state: " + (", ".join(f"{k}={_fact(v)}" for k, v in facts) or "none")]
    replies = {m.in_reply_to: m for m in b.replies}
    for m in b.my_requests:
        reply = replies.get(m.msg_id)
        answer = "no reply yet" if reply is None else (
            f"{reply.performative.value} {_ago(r, reply.timestamp)} {_compact(reply.content)}")
        lines.append(f"- my request [{m.msg_id}] to {m.receiver}: {m.topic.value}, sent {_ago(r, m.timestamp)}, {answer}")
    lines += [f"- sent {_ago(r, m.timestamp)}: {_message_line(m, ego)[2:]}" for m in b.sent]
    lines += [f"- received {_ago(r, m.timestamp)}: {_message_line(m, ego)[2:]}" for m in b.remembered]
    return lines


def _extra(v: Any) -> str:
    if isinstance(v, bool):
        return str(v).lower()
    if isinstance(v, float):
        return f"{v:.2f}"
    if isinstance(v, list):
        return "[" + ", ".join(map(str, v)) + "]"
    return str(v)


def decision_payload(r: DecisionStep) -> dict[str, Any]:
    """Training target: maneuver, target speed and outgoing messages (ids/timestamps are implicit)."""
    return {
        "maneuver": r.action.maneuver.value,
        "target_speed": r.action.target_speed,
        "messages": [
            {
                "to": m.receiver,
                "performative": m.performative.value,
                "topic": m.topic.value,
                **({"in_reply_to": m.in_reply_to} if m.in_reply_to else {}),
                "content": m.content,
            }
            for m in r.action.messages
        ],
    }


def render_reasoning(r: DecisionStep) -> str:
    return "\n".join(f"[{s.kind.value}] {s.text}" for s in r.reasoning.steps)


def render_answer(r: DecisionStep, fmt: str) -> str:
    decision = json.dumps(decision_payload(r), separators=(", ", ": "))
    if fmt == "instruct":
        return decision
    if fmt == "cot":
        return f"<reasoning>\n{render_reasoning(r)}\n</reasoning>\n<decision>{decision}</decision>"
    raise ValueError(f"unknown format {fmt!r}; available: {FORMATS}")


def to_sample(r: DecisionStep, fmt: str, meta: dict[str, Any] | None = None) -> dict[str, Any]:
    """Chat sample (``messages`` format accepted by TRL/HF chat templates) plus metadata."""
    instruction = COT_INSTRUCTION if fmt == "cot" else INSTRUCT_INSTRUCTION
    return {
        "id": f"{r.episode_id}/{r.agent.id}/{r.step}",
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"{render_prompt(r)}\n\n{instruction}"},
            {"role": "assistant", "content": render_answer(r, fmt)},
        ],
        "meta": {
            "episode_id": r.episode_id,
            "scenario": r.scenario,
            "agent_id": r.agent.id,
            "role": r.agent.role.value,
            "time": r.time,
            "maneuver": r.action.maneuver.value,
            "risk": r.reasoning.risk.level.value,
            "n_messages_in": len(r.perception.inbox),
            "n_messages_out": len(r.action.messages),
            **(meta or {}),
        },
    }


def parse_answer(text: str) -> tuple[list[tuple[str, str]], dict[str, Any]]:
    """Inverse of :func:`render_answer`: (reasoning steps, decision dict). Raises ValueError if malformed."""
    blocks = dict(_TAG.findall(text))
    raw = blocks.get("decision", text.strip())
    try:
        decision = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ValueError(f"decision is not valid JSON: {exc}") from exc
    if not isinstance(decision, dict) or decision.get("maneuver") not in {m.value for m in Maneuver}:
        raise ValueError("decision must be an object with a valid 'maneuver'")
    steps = []
    for line in blocks.get("reasoning", "").splitlines():
        match = _REASONING_LINE.match(line.strip())
        if match:
            steps.append((match.group(1), match.group(2)))
    return steps, decision
