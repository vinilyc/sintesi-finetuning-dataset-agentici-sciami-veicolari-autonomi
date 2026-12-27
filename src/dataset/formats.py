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
import math
import re
from types import SimpleNamespace
from typing import Any

from src.agents.policies.common import nearest, safe_gap
from src.agents.policies.intersection import (_IN, _OUT, CLAIM_TTL, RIGHT_OF, STOPPED_SPEED, Claim, path_relation,
                                              side_of, well_formed_claim)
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


def _message_line(m: V2VMessage, ego: str, movement: tuple[str, str] | None = None, style: str = "full") -> str:
    to = "all" if m.receiver is None else ("me" if m.receiver == ego else m.receiver)
    reply = f" in reply to {m.in_reply_to}" if m.in_reply_to else ""
    line = f"- [{m.msg_id}] {m.sender} -> {to}: {m.performative.value}/{m.topic.value}{reply} {_compact(m.content)}"
    if movement is not None and m.topic == Topic.CROSSING and m.sender != ego:
        line += conflict_feature(movement, m.content, style)
    return line


CONFLICT_STYLES = ("full", "result")


def conflict_style(conflict: bool | str | None) -> str | None:
    """Style of the conflict line from the option value: off (False/None), ``full`` (True) or ``result``.

    * ``full`` (v3+t18c): yes/no with the reason of ``path_relation`` and the side the claim comes from;
    * ``result`` (v3+t18r): only the result, one fixed line per claim: ``yes (crossing)``,
      ``yes (merge)`` or ``no``; the reason and the side are the policy's reasoning, which the model
      would be asked to redo.
    """
    if conflict is None or conflict is False:
        return None
    if conflict is True:
        return "full"
    if conflict in CONFLICT_STYLES:
        return conflict
    raise ValueError(f"unknown conflict feature {conflict!r}; available: False, True, {CONFLICT_STYLES}")


def conflict_feature(me: tuple[str, str], content: dict[str, Any], style: str = "full") -> str:
    """Geometry of a crossing claim against my movement, computed like the expert does (perception, not model).

    Whether the claimed path conflicts with mine (``path_relation``, with its reason)
    and the side the other vehicle comes from (``RIGHT_OF``, the right-before-left rule).  The models
    trained so far got this side wrong in 53-75 % of their own priority sentences (closed loop of v3 and
    v3+qa3, seeds 21000-21002), and the jam of v3+qa3 on seed 21002 was two vehicles each yielding to the
    other.  Empty when the claim does not name its movement.
    """
    origin, destination = content.get("origin"), content.get("destination")
    if origin not in _IN or destination not in _OUT or me[0] not in _IN or me[1] not in _OUT:
        return ""
    conflict, reason = path_relation(me, (origin, destination))
    if style == "result":
        kind = "merge" if reason.startswith("merges:") else "crossing"
        return f"; conflict with my path: {f'yes ({kind})' if conflict else 'no'}"
    if conflict and reason.startswith("crosses:"):  # wording of dataset 1.8.0 (1.9.0 names the two arms)
        reason = f"crosses: my {side_of(me, _IN[origin])} to my {side_of(me, _OUT[destination])}"
    text = f"; conflict with my path: {'yes' if conflict else 'no'} ({reason})"
    if origin == me[0]:
        return text  # my own arm: lane order, no side
    if RIGHT_OF[me[0]] == origin:
        side = "my right"
    elif RIGHT_OF[origin] == me[0]:
        side = "my left"
    else:
        side = "the opposite arm"
    return f"{text}; it comes from {side}"


_AGENT_LINE = re.compile(r"^Agent: (\S+),", re.M)
_CONTEXT_LINE = re.compile(r"^Context: (.*)$", re.M)
_CLAIM_LINE = re.compile(r"^(- (?:received [\d.]+ s ago: )?\[[^\]]+\] (\S+) -> \S+: \w+/crossing(?: in reply to \S+)? )"
                         r"(\{.*\})$")


def add_conflict_feature(prompt: str, style: str = "full") -> str:
    """The same lines as ``render_prompt(r, conflict=style)``, added to an already rendered prompt.

    For the frozen evaluation prompts (action benchmark, domain questions, regression prompts), whose
    decision records are not at hand: the claim content and my movement are both printed in the prompt.
    """
    agent, context = _AGENT_LINE.search(prompt), _CONTEXT_LINE.search(prompt)
    if agent is None or context is None:
        return prompt
    extras = dict(kv.split("=", 1) for kv in context.group(1).split(", ") if "=" in kv)
    if "origin" not in extras or "destination" not in extras:
        return prompt
    me, ego = (extras["origin"], extras["destination"]), agent.group(1)
    out = []
    for line in prompt.split("\n"):
        m = _CLAIM_LINE.match(line)
        if m is not None and m.group(2) != ego:
            line += conflict_feature(me, json.loads(m.group(3)), style)
        out.append(line)
    return "\n".join(out)


def _movement(r: DecisionStep) -> tuple[str, str] | None:
    x = r.perception.road.extras
    o, d = x.get("origin"), x.get("destination")
    return (o, d) if isinstance(o, str) and isinstance(d, str) else None


# --------------------------------------------------------------------------- #
# V2V cap: at most ``cap`` crossing claims written in full in the intersection prompt
# --------------------------------------------------------------------------- #
#
# In the busiest scenes the prompt lists up to 26 crossing claims; beyond the model's prompt budget the shield
# hands the decision to the expert.  With option ``v2v_cap`` (dataset ``build.v2v_cap``, model ``model.v2v_cap``):
#
# 1. of the received messages (inbox + memory) the crossing messages of other vehicles are kept only if they are
#    the latest of their sender (memory first, then inbox, ``>=`` on the timestamp, as AgentMemory.ingest), not
#    older than CLAIM_TTL, not ``status == "cleared"`` and usable (:func:`usable_claim`): what the expert uses.
#    Other topics, my own messages, my requests and the replies are untouched;
# 2. the kept claims are ranked: emergency, committed, conflicting with my path (``path_relation``), the rest
#    (not conflicting, my own arm); inside a group by ETA, then sender id.  The first ``cap`` keep their full
#    line, in their own place (inbox or "received X s ago" memory line) and order;
# 3. the others are listed, by ETA then sender id, in one line right after the V2V inbox lines:
#    ``- crossing claims not shown (N more than CAP): <entry>; <entry>; ...`` with <entry> the text the 1.8.0
#    expert writes for a claim in its priority sentences (Claim.describe + path_relation in the 1.8.0 wording).
#    No line when nothing is left out.
# Lane merge and convoy prompts are never changed; ``v2v_cap=None`` (default) is the prompt without the cap.

INTERSECTION = "unsignalized_intersection"
V2V_SUMMARY_HEAD = "- crossing claims not shown ({n} more than {cap}): "
V2V_SUMMARY_SEP = "; "
# Age of an inbox message in a rendered prompt, which does not print it: the decisions are synchronous every 0.5 s
# and the V2V latency is one step (configs/scenarios/*.yaml latency_steps: 1), so every inbox message was sent at
# the previous decision.  Only :func:`cap_v2v_text` needs it (the records carry the timestamps).
INBOX_AGE = 0.5


def check_v2v_cap(cap: int | None) -> int | None:
    if cap is not None and (isinstance(cap, bool) or not isinstance(cap, int) or cap < 0):
        raise ValueError(f"v2v_cap must be None or an integer >= 0, not {cap!r}")
    return cap


def usable_claim(content: dict[str, Any]) -> bool:
    """``well_formed_claim`` and finite numbers (NaN/inf ETA, speed, waiting time or commit time: malformed).

    The finite check is here and not in ``well_formed_claim``, which the policies use to discard received claims:
    changing it would change their closed-loop behaviour.  JSON accepts NaN and Infinity, so a model could send them.
    """
    if not well_formed_claim(content):
        return False
    values = [content["eta"], content["speed"], content.get("waited", 0.0)]
    if content.get("committed_at") is not None:
        values.append(content["committed_at"])
    return all(math.isfinite(v) for v in values)


def _junction_movement(extras: dict[str, Any]) -> tuple[str, str] | None:
    o, d = extras.get("origin"), extras.get("destination")
    return (o, d) if o in _IN and d in _OUT else None


def _relation_18(me: tuple[str, str], other: tuple[str, str]) -> str:
    """``path_relation`` reason in the wording of dataset 1.8.0, as :func:`conflict_feature` (style ``full``)."""
    conflict, reason = path_relation(me, other)
    if conflict and reason.startswith("crosses:"):
        reason = f"crosses: my {side_of(me, _IN[other[0]])} to my {side_of(me, _OUT[other[1]])}"
    return reason


def _claim_group(c: dict[str, Any], me: tuple[str, str] | None) -> int:
    if c.get("emergency"):
        return 0
    if c.get("committed"):
        return 1
    if me is not None and path_relation(me, (c["origin"], c["destination"]))[0]:
        return 2
    return 3


def claim_entry(sender: str, content: dict[str, Any], me: tuple[str, str] | None) -> str:
    """Summary entry of a claim left out: what the 1.8.0 expert writes for it (Claim.describe + relation)."""
    c = Claim.from_message(SimpleNamespace(sender=sender, content=content))
    return c.describe(_relation_18(me, c.movement) if me is not None else None)


def _cap_claims(items: list[tuple[Any, str, float, float, dict[str, Any]]], me: tuple[str, str] | None,
                cap: int) -> tuple[set, list[tuple[Any, str, dict[str, Any]]]]:
    """Rule 1-2 on the crossing messages of the other vehicles, memory first then inbox.

    ``items``: (key, sender, recency, age, content), recency growing with the timestamp.  Returns the keys of the
    claims shown in full and the (key, sender, content) of those left out, in summary order (ETA, sender)."""
    latest: dict[str, tuple] = {}
    for it in items:
        p = latest.get(it[1])
        if p is None or it[2] >= p[2]:
            latest[it[1]] = it
    kept = [it for it in latest.values()
            if it[3] <= CLAIM_TTL and it[4].get("status") != "cleared" and usable_claim(it[4])]
    ranked = sorted(kept, key=lambda it: (_claim_group(it[4], me), float(it[4]["eta"]), it[1]))
    omitted = sorted(ranked[cap:], key=lambda it: (float(it[4]["eta"]), it[1]))
    return {it[0] for it in ranked[:cap]}, [(it[0], it[1], it[4]) for it in omitted]


def v2v_summary(omitted: list[tuple[str, dict[str, Any]]], me: tuple[str, str] | None, cap: int) -> str | None:
    """The line of the claims left out (rule 3), None when there is none."""
    if not omitted:
        return None
    return V2V_SUMMARY_HEAD.format(n=len(omitted), cap=cap) + V2V_SUMMARY_SEP.join(
        claim_entry(s, c, me) for s, c in omitted)


def v2v_view(r: DecisionStep, cap: int | None) -> tuple[DecisionStep, list[V2VMessage]]:
    """``r`` with the crossing claims of the other vehicles reduced to the ``cap`` shown in full (rules 1-2), and
    the claims left out in summary order.  Other scenarios and ``cap=None``: ``r`` itself and no claim left out."""
    if check_v2v_cap(cap) is None or r.scenario != INTERSECTION:
        return r, []
    ego, now = r.agent.id, r.perception.timestamp
    rem = list(r.belief.remembered) if r.belief is not None else []
    inbox = list(r.perception.inbox)
    msgs = {("rem", i): m for i, m in enumerate(rem)} | {("in", i): m for i, m in enumerate(inbox)}
    items = [(k, m.sender, m.timestamp, now - m.timestamp, m.content) for k, m in msgs.items()
             if m.topic == Topic.CROSSING and m.sender != ego]
    shown, omitted = _cap_claims(items, _junction_movement(r.perception.road.extras), cap)
    left_out = [msgs[k] for k, _, _ in omitted]

    def keep(where: str, ms: list[V2VMessage]) -> list[V2VMessage]:
        return [m for i, m in enumerate(ms) if m.topic != Topic.CROSSING or m.sender == ego or (where, i) in shown]
    upd: dict[str, Any] = {"perception": r.perception.model_copy(update={"inbox": keep("in", inbox)})}
    if r.belief is not None:
        upd["belief"] = r.belief.model_copy(update={"remembered": keep("rem", rem)})
    return r.model_copy(update=upd), left_out


_V2V_HEADER = "V2V inbox:"
_CROSSING_LINE = re.compile(r"^- (?:received (\d+(?:\.\d+)?) s ago: )?\[[^\]]+\] (\S+) -> \S+: \w+/crossing"
                            r"(?: in reply to \S+)? (?=\{)")
_CONFLICT_TAIL = "; conflict with my path:"
_SUMMARY_START = V2V_SUMMARY_HEAD.split("(")[0]


def cap_v2v_text(prompt: str, cap: int, inbox_age: float = INBOX_AGE) -> str:
    """:func:`v2v_view` + summary line on an already rendered prompt (or user message): the same text as
    ``render_prompt(r, conflict, v2v_cap=cap)`` from ``render_prompt(r, conflict)``, for every conflict style.

    For the frozen evaluation prompts and the existing dataset files, whose records are not at hand.  The claims,
    my movement (Context origin/destination) and my id are printed; the age of a memory line is printed, that of
    an inbox line is ``inbox_age`` (see :data:`INBOX_AGE`).  Only the observation (the text before the first blank
    line) is read; prompts of other scenarios come back unchanged.  Idempotent."""
    check_v2v_cap(cap)
    head, sep, tail = prompt.partition("\n\n")
    lines = head.split("\n")
    if lines[0] != f"Scenario: {SCENARIO_CONTEXT[INTERSECTION]}":
        return prompt
    headers = [i for i, s in enumerate(lines) if s.startswith(_V2V_HEADER)]
    agent = _AGENT_LINE.search(head)
    if len(headers) != 1 or agent is None:
        raise ValueError("an intersection prompt has one agent line and one V2V inbox header")
    ego, h = agent.group(1), headers[0]
    context = _CONTEXT_LINE.search(head)
    extras = dict(kv.split("=", 1) for kv in context.group(1).split(", ") if "=" in kv) if context else {}
    me = _junction_movement(extras)
    end_inbox = h + 1
    while end_inbox < len(lines) and lines[end_inbox].startswith("- "):
        end_inbox += 1
    end_memory = end_inbox
    if end_inbox < len(lines) and lines[end_inbox] == "Memory:":
        end_memory = end_inbox + 1
        while end_memory < len(lines) and lines[end_memory].startswith("- "):
            end_memory += 1
    items_in, items_rem = [], []
    for i in range(h + 1, end_memory):
        m = _CROSSING_LINE.match(lines[i])
        if m is None or m.group(2) == ego or (m.group(1) is None) != (i < end_inbox):
            continue
        content, end = json.JSONDecoder().raw_decode(lines[i], m.end())
        if lines[i][end:] and not lines[i].startswith(_CONFLICT_TAIL, end):
            raise ValueError(f"unexpected text after a crossing claim: {lines[i]!r}")
        if m.group(1) is None:
            age = inbox_age
            items_in.append((i, m.group(2), -age, age, content))
        else:
            age = float(m.group(1))
            if age < inbox_age:  # the memory holds messages of earlier decisions than the inbox
                raise ValueError(f"memory claim {age} s old, younger than the inbox ({inbox_age} s): {lines[i]!r}")
            items_rem.append((i, m.group(2), -age, age, content))
    shown, omitted = _cap_claims(items_rem + items_in, me, cap)
    drop = {it[0] for it in items_rem + items_in} - shown
    inbox = [s for i, s in enumerate(lines[h + 1:end_inbox], h + 1) if i not in drop]
    done = [s for s in inbox if s.startswith(_SUMMARY_START)]  # already capped: the line stays, no claim is left out
    inbox = [s for s in inbox if not s.startswith(_SUMMARY_START)]
    memory = [s for i, s in enumerate(lines[end_inbox:], end_inbox) if i not in drop]
    summary = v2v_summary([(s, c) for _, s, c in omitted], me, cap)
    if summary is not None and done:
        raise ValueError("the prompt is already capped, with a larger cap")
    out = lines[:h] + [_V2V_HEADER if inbox else f"{_V2V_HEADER} empty"] + inbox + done \
        + ([summary] if summary else []) + memory
    return "\n".join(out) + sep + tail


# --------------------------------------------------------------------------- #
# Vehicle ahead: moving or stopped, computed in the intersection prompt
# --------------------------------------------------------------------------- #

_LEADER_START = "Vehicle ahead"
_LEAD_LINE = re.compile(r"^- (\S+) \[lead\] (gap |distance |alongside \(overlap )(-?\d+(?:\.\d+)?) m.*?, "
                        r"speed (\d+(?:\.\d+)?) m/s")


def leader_line(lead: tuple[str, float] | None) -> str:
    """Whether the vehicle ahead (id, speed) is moving, as the expert's queue rule decides it (perception, not model).

    Only the result, one fixed line under the sensors: ``Vehicle ahead (ag_E_3) moving: yes|no``, or
    ``Vehicle ahead: none``.  Stopped is slower than ``STOPPED_SPEED``, the threshold with which the expert waits
    in the queue; the models also wait behind vehicles that are moving.
    """
    if lead is None:
        return f"{_LEADER_START}: none"
    vid, speed = lead
    return f"{_LEADER_START} ({vid}) moving: {'no' if speed < STOPPED_SPEED else 'yes'}"


def _leader(r: DecisionStep) -> tuple[str, float] | None:
    lead = nearest(r.perception, Relation.LEAD)
    return None if lead is None else (lead.id, lead.speed)


def add_leader_line(prompt: str) -> str:
    """The line of ``render_prompt(r, leader_moving=True)`` added to an already rendered prompt (or user message).

    For the frozen evaluation prompts and the existing dataset files, whose records are not at hand: the vehicle
    ahead and its speed (two decimals, as perceived) are printed.  Only the observation (the text before the first
    blank line) is read; prompts of other scenarios come back unchanged.  Idempotent."""
    head, sep, tail = prompt.partition("\n\n")
    lines = head.split("\n")
    if lines[0] != f"Scenario: {SCENARIO_CONTEXT[INTERSECTION]}":
        return prompt
    sensors = [i for i, s in enumerate(lines) if s.startswith("Sensors:")]
    headers = [i for i, s in enumerate(lines) if s.startswith(_V2V_HEADER)]
    if len(sensors) != 1 or len(headers) != 1 or sensors[0] > headers[0]:
        raise ValueError("an intersection prompt has one sensors header, then one V2V inbox header")
    s, h = sensors[0], headers[0]
    if lines[h - 1].startswith(_LEADER_START):
        return prompt
    leads = []
    for line in lines[s + 1:h]:
        if "[lead]" not in line:
            continue
        m = _LEAD_LINE.match(line)
        if m is None:
            raise ValueError(f"unexpected line of the vehicle ahead: {line!r}")
        where = float(m.group(3))
        leads.append((-where if m.group(2).startswith("alongside") else where, m.group(1), float(m.group(4))))
    lead = min(leads, key=lambda x: x[0])[1:] if leads else None
    return "\n".join(lines[:h] + [leader_line(lead)] + lines[h:]) + sep + tail


def render_prompt(r: DecisionStep, conflict: bool | str = False, v2v_cap: int | None = None,
                  leader_moving: bool = False) -> str:
    """Natural-language rendering of everything the agent knows at decision time.

    ``conflict``: each crossing claim received (inbox and memory) also gets :func:`conflict_feature`
    (dataset option ``build.conflict_feature``, model option ``model.conflict_feature``), in the style of
    :func:`conflict_style` (True = ``full``).
    ``v2v_cap``: at the intersection at most this many crossing claims in full, the others in one summary line
    (:func:`v2v_view`, :func:`v2v_summary`; dataset option ``build.v2v_cap``, model option ``model.v2v_cap``).
    ``leader_moving``: at the intersection one line under the sensors says whether the vehicle ahead is moving
    (:func:`leader_line`; dataset option ``build.leader_moving``, model option ``model.leader_moving``).
    """
    summary = None
    if v2v_cap is not None:
        r, omitted = v2v_view(r, v2v_cap)
        summary = v2v_summary([(m.sender, m.content) for m in omitted],
                              _junction_movement(r.perception.road.extras), v2v_cap)
    style = conflict_style(conflict)
    movement = _movement(r) if style else None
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
    if leader_moving and r.scenario == INTERSECTION:
        lines.append(leader_line(_leader(r)))
    lines.append("V2V inbox:" if p.inbox else "V2V inbox: empty")
    lines += [_message_line(m, a.id, movement, style or "full") for m in p.inbox]
    if summary is not None:
        lines.append(summary)
    if r.belief is not None:
        lines += _memory_lines(r, movement, style or "full")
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


def _memory_lines(r: DecisionStep, movement: tuple[str, str] | None = None, style: str = "full") -> list[str]:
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
    lines += [f"- received {_ago(r, m.timestamp)}: {_message_line(m, ego, movement, style)[2:]}" for m in b.remembered]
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


def to_sample(r: DecisionStep, fmt: str, meta: dict[str, Any] | None = None,
              conflict: bool | str = False, v2v_cap: int | None = None,
              leader_moving: bool = False) -> dict[str, Any]:
    """Chat sample (``messages`` format accepted by TRL/HF chat templates) plus metadata.

    The metadata describe the record, also with ``v2v_cap`` (``n_messages_in`` counts the whole inbox), so that
    a file built with the cap and one capped afterwards (scripts/apply_v2v_cap.py) are the same."""
    instruction = COT_INSTRUCTION if fmt == "cot" else INSTRUCT_INSTRUCTION
    return {
        "id": f"{r.episode_id}/{r.agent.id}/{r.step}",
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"{render_prompt(r, conflict, v2v_cap, leader_moving)}\n\n{instruction}"},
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
