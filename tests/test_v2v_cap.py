"""V2V cap: at most ``cap`` crossing claims in full in the intersection prompt (formats.v2v_view)."""

from __future__ import annotations

import random

import pytest

from src.agents.schema import BeliefState, Performative, Topic
from src.dataset.formats import (INBOX_AGE, cap_v2v_text, claim_entry, render_prompt, to_sample, usable_claim,
                                 v2v_view)
from src.training.config import ModelSettings
from src.training.data import conversation, with_conflict, with_view
from tests.conftest import message
from tests.test_benchmark import scene

NOW = 10.0
STYLES = (False, "full", "result")
SUMMARY = "- crossing claims not shown ("


def claim(sender, origin, destination, eta=3.0, age=INBOX_AGE, msg=None, **extra):
    content = {"origin": origin, "destination": destination, "eta": eta, "committed": False, "emergency": False,
               "speed": 2.0, "status": "approaching", "waited": 0.0, **extra}
    t = NOW - age
    return message(sender, Performative.REQUEST, Topic.CROSSING, content, t=t, msg_id=msg or f"{sender}#{int(t * 10)}")


def junction(inbox=(), remembered=(), me=("E", "W"), agent="ag_E_1", sent=()):
    r = scene(inbox=list(inbox), scenario="unsignalized_intersection", agent=agent, time=NOW,
              extras={"origin": me[0], "destination": me[1], "segment": "approach"})
    return r.model_copy(update={"belief": BeliefState(facts={"waiting_s": 0.0}, remembered=list(remembered),
                                                      sent=list(sent))})


def shown(text):
    """Senders of the crossing claim lines printed in full, in order."""
    out = []
    for line in text.split("\n"):
        if "/crossing" in line and "-> " in line and not line.startswith("- sent"):
            out.append(line.split("] ", 1)[1].split(" ->")[0])
    return out


def summary_line(text):
    lines = [s for s in text.split("\n") if s.startswith(SUMMARY)]
    assert len(lines) <= 1
    return lines[0] if lines else None


def check_twin(r, cap):
    """Text twin == record rendering, for every conflict style, also through with_view and to_sample."""
    for style in STYLES:
        capped = render_prompt(r, style, cap)
        assert cap_v2v_text(render_prompt(r, style), cap) == capped
        assert cap_v2v_text(capped, cap) == capped  # idempotent
        for fmt in ("cot", "instruct"):
            assert with_view(conversation(r, fmt), style, cap) == conversation(r, fmt, style, cap)
    return render_prompt(r, "full", cap)


# -- rule 2: ranking -------------------------------------------------------------------------------------------- #

def test_ranking_emergency_committed_conflicting_then_rest():
    # me E->W: N->S crosses my path, S->W merges into it, E->S is my own arm, W->S has both ends on my left
    inbox = [claim("ag_E_5", "E", "S", eta=0.5),                       # own arm: rest, earliest ETA
             claim("ag_N_2", "N", "S", eta=4.0),                       # conflicting
             claim("ag_S_3", "S", "W", eta=6.0, committed=True),       # committed
             claim("ag_W_4", "W", "S", eta=1.0),                       # W and S both on my left: rest
             claim("ag_N_6", "N", "W", eta=9.0, emergency=True),       # emergency
             claim("ag_N_7", "N", "S", eta=2.0)]                       # conflicting, earlier
    r = junction(inbox=inbox)
    order = ["ag_N_6", "ag_S_3", "ag_N_7", "ag_N_2", "ag_E_5", "ag_W_4"]
    for cap in range(len(order) + 1):
        view, omitted = v2v_view(r, cap)
        kept = [m.sender for m in view.perception.inbox]
        assert set(kept) == set(order[:cap])
        assert kept == [m.sender for m in inbox if m.sender in kept]  # original place and order
        assert [m.sender for m in omitted] == sorted(order[cap:], key=lambda s: (
            next(m.content["eta"] for m in inbox if m.sender == s), s))
        check_twin(r, cap)


def test_ties_on_eta_go_by_sender_id():
    r = junction(inbox=[claim(s, "N", "S", eta=3.0) for s in ("ag_N_9", "ag_N_10", "ag_N_2")])
    view, omitted = v2v_view(r, 1)
    assert [m.sender for m in view.perception.inbox] == ["ag_N_10"] and [m.sender for m in omitted] == \
        ["ag_N_2", "ag_N_9"]
    check_twin(r, 1)


# -- rule 3: summary line ----------------------------------------------------------------------------------------- #

def test_summary_format_and_entries():
    inbox = [claim("ag_N_2", "N", "S", eta=4.04), claim("ag_W_4", "W", "S", eta=1.0, waited=6.5),
             claim("ag_E_5", "E", "S", eta=2.5), claim("ag_S_3", "S", "W", eta=7.0)]
    r = junction(inbox=inbox)
    text = check_twin(r, 1)
    line = summary_line(text)
    assert line == ("- crossing claims not shown (3 more than 1): "
                    "ag_W_4 (W->S, ETA 1.0s, waiting 6s; W and S both on my left); "
                    "ag_E_5 (E->S, ETA 2.5s; my own arm E: lane order); "
                    "ag_S_3 (S->W, ETA 7.0s; merges: also exits to W)")
    assert shown(text) == ["ag_N_2"]  # conflicting, earlier than ag_S_3
    assert claim_entry("ag_N_2", inbox[0].content, ("E", "W")) == \
        "ag_N_2 (N->S, ETA 4.0s; crosses: my right to my left)"
    assert claim_entry("ag_S_3", inbox[3].content, None) == "ag_S_3 (S->W, ETA 7.0s)"
    # the entries keep the 1.8.0 relation whatever the conflict style of the full lines
    for style in STYLES:
        assert summary_line(render_prompt(r, style, 1)) == line


def test_no_summary_when_nothing_is_left_out():
    r = junction(inbox=[claim("ag_N_2", "N", "S"), claim("ag_S_3", "S", "W")])
    for style in STYLES:
        assert render_prompt(r, style, 2) == render_prompt(r, style, 15) == render_prompt(r, style)
    check_twin(r, 2)


def test_summary_placement_after_the_inbox_before_memory():
    inbox = [claim("ag_N_2", "N", "S", eta=1.0), message("ag_N_8", Performative.INFORM, Topic.STATE, {"speed": 1.0},
                                                         t=NOW - INBOX_AGE),
             claim("ag_S_3", "S", "W", eta=2.0)]
    rem = [claim("ag_W_4", "W", "N", eta=5.0, age=1.0)]
    r = junction(inbox=inbox, remembered=rem)
    lines = check_twin(r, 1).split("\n")
    i = next(k for k, s in enumerate(lines) if s.startswith(SUMMARY))
    assert lines[i - 1].startswith("- [ag_N_8#") and lines[i + 1] == "Memory:"  # after the last inbox line kept
    assert "ag_S_3 (S->W, ETA 2.0s" in lines[i] and "ag_W_4 (W->N, ETA 5.0s" in lines[i]
    assert not any(s.startswith("- received") and "ag_W_4" in s for s in lines)  # memory line removed


def test_summary_under_an_empty_inbox_and_without_memory():
    r = junction(remembered=[claim(f"ag_N_{i}", "N", "S", eta=float(i), age=1.0) for i in range(3)])
    lines = check_twin(r, 1).split("\n")
    i = lines.index("V2V inbox: empty")
    assert lines[i + 1].startswith("- crossing claims not shown (2 more than 1): ag_N_1 ") and lines[i + 2] == "Memory:"
    # every inbox line left out: the header says empty, as for the record without them
    r = junction(inbox=[claim("ag_N_2", "N", "S", eta=5.0)], remembered=[claim("ag_S_3", "S", "W", eta=1.0, age=1.0)])
    lines = check_twin(r, 1).split("\n")
    assert lines[lines.index("V2V inbox: empty") + 1].startswith(SUMMARY)
    # no belief: the summary is the last line of the observation
    r = junction(inbox=[claim("ag_N_2", "N", "S"), claim("ag_S_3", "S", "W")]).model_copy(update={"belief": None})
    text = check_twin(r, 1)
    assert text.split("\n")[-1].startswith(SUMMARY)
    sample = to_sample(r, "cot", v2v_cap=1)["messages"][1]["content"]
    assert sample.startswith(render_prompt(r, False, 1) + "\n\n")
    assert cap_v2v_text(to_sample(r, "cot")["messages"][1]["content"], 1) == sample


# -- rule 1: what is kept --------------------------------------------------------------------------------------- #

def test_rule1_drops_stale_cleared_malformed_and_older_claims():
    inbox = [claim("ag_N_2", "N", "S"),
             claim("ag_S_3", "S", "W", status="cleared"),
             claim("ag_W_4", "W", "N", eta="soon"),                     # malformed
             claim("ag_W_5", "W", "E", eta=float("nan")),               # not finite
             claim("ag_W_6", "W", "E", speed=float("inf")),
             claim("ag_E_7", "E", "N", committed_at=float("-inf"), committed=True)]
    rem = [claim("ag_N_9", "N", "E", age=2.0),                         # older than CLAIM_TTL
           claim("ag_N_10", "N", "E", age=1.5),                        # exactly CLAIM_TTL: kept
           claim("ag_N_2", "N", "W", age=1.0, msg="ag_N_2#old")]       # older claim of a sender in the inbox
    r = junction(inbox=inbox, remembered=rem)
    view, omitted = v2v_view(r, 15)
    assert [m.sender for m in view.perception.inbox] == ["ag_N_2"] and omitted == []
    assert [m.sender for m in view.belief.remembered] == ["ag_N_10"]
    text = check_twin(r, 15)
    assert shown(text) == ["ag_N_2", "ag_N_10"] and summary_line(text) is None
    assert not usable_claim(inbox[3].content) and not usable_claim(inbox[4].content)
    assert not usable_claim(inbox[5].content) and usable_claim(inbox[0].content)
    # a NaN claim never ranks before the others nor reaches the summary ("ETA nans")
    r = junction(inbox=[claim("ag_N_2", "N", "S", eta=float("nan")), claim("ag_N_3", "N", "S", eta=3.0),
                        claim("ag_N_4", "N", "S", eta=4.0)])
    text = check_twin(r, 1)
    assert shown(text) == ["ag_N_3"] and "nan" not in summary_line(text)


def test_latest_per_sender_ties_go_to_the_inbox():
    same = claim("ag_N_2", "N", "S", eta=4.0, msg="ag_N_2#a")
    dup = claim("ag_N_2", "N", "S", eta=1.0, msg="ag_N_2#b")  # same timestamp, in memory
    r = junction(inbox=[same], remembered=[dup])
    view, _ = v2v_view(r, 15)
    assert [m.msg_id for m in view.perception.inbox] == ["ag_N_2#a"] and view.belief.remembered == []
    check_twin(r, 15)


def test_my_own_messages_other_topics_and_requests_are_untouched():
    mine = claim("ag_E_1", "E", "W", eta=1.0)
    other_topic = message("ag_N_2", Performative.INFORM, Topic.STATE, {"speed": 3.0}, t=NOW - INBOX_AGE)
    reply = message("ag_N_3", Performative.ACCEPT, Topic.CROSSING, {}, receiver="ag_E_1", in_reply_to="ag_E_1#9",
                    t=NOW - INBOX_AGE, msg_id="ag_N_3#7")  # a crossing reply: not a usable claim, dropped by rule 1
    r = junction(inbox=[mine, other_topic, reply, claim("ag_N_4", "N", "S")],
                 sent=[claim("ag_E_1", "E", "W", eta=1.5, age=0.5, msg="ag_E_1#95")])
    view, _ = v2v_view(r, 0)
    assert [m.msg_id for m in view.perception.inbox] == [mine.msg_id, other_topic.msg_id]
    text = check_twin(r, 0)
    assert "- sent 0.5 s ago: [ag_E_1#95]" in text and summary_line(text).startswith(
        "- crossing claims not shown (1 more than 0): ag_N_4 ")


def test_my_movement_unknown_no_relation_no_conflict_group():
    r = junction(inbox=[claim("ag_N_2", "N", "S", eta=5.0), claim("ag_W_3", "W", "N", eta=1.0)], me=("E", "X"))
    view, omitted = v2v_view(r, 1)
    assert [m.sender for m in view.perception.inbox] == ["ag_W_3"]  # ETA order only
    assert summary_line(check_twin(r, 1)).endswith("ag_N_2 (N->S, ETA 5.0s)")


def test_emergency_me_and_committed_others_are_shown_first():
    inbox = [claim(f"ag_N_{i}", "N", "S", eta=float(i)) for i in range(4)] + [
        claim("ag_W_9", "W", "S", eta=9.0, committed=True, committed_at=8.0)]
    r = junction(inbox=inbox)
    assert "ag_W_9" in shown(check_twin(r, 1)) and shown(check_twin(r, 1)) == ["ag_W_9"]


# -- other scenarios, default, options ----------------------------------------------------------------------- #

@pytest.mark.parametrize("scenario", ["lane_merge", "adaptive_convoy"])
def test_other_scenarios_are_unchanged(scenario):
    inbox = [claim(f"ag_N_{i}", "N", "S", eta=float(i)) for i in range(5)]
    r = scene(inbox=inbox, scenario=scenario, time=NOW, extras={"origin": "E", "destination": "W"})
    assert v2v_view(r, 1) == (r, [])
    for style in STYLES:
        assert render_prompt(r, style, 1) == render_prompt(r, style) == cap_v2v_text(render_prompt(r, style), 1)


def test_none_is_the_prompt_without_cap():
    r = junction(inbox=[claim(f"ag_N_{i}", "N", "S", eta=float(i)) for i in range(20)],
                 remembered=[claim("ag_S_1", "S", "W", age=2.0)])
    assert v2v_view(r, None) == (r, [])
    for style in STYLES:
        assert render_prompt(r, style, None) == render_prompt(r, style)
        assert to_sample(r, "cot", None, style, None) == to_sample(r, "cot", None, style)
    plain = conversation(r, "cot")
    assert with_view(plain, False, None) == plain and with_view(plain, "full", None) == with_conflict(plain, "full")


def test_meta_is_the_record_s():
    r = junction(inbox=[claim(f"ag_N_{i}", "N", "S", eta=float(i)) for i in range(5)])
    a, b = to_sample(r, "cot", {"x": 1}, "full", 2), to_sample(r, "cot", {"x": 1}, "full")
    assert a["meta"] == b["meta"] and a["meta"]["n_messages_in"] == 5 and a["messages"][2] == b["messages"][2]
    assert a["messages"][1]["content"] == cap_v2v_text(b["messages"][1]["content"], 2)


def test_option_values():
    assert ModelSettings(base="b").v2v_cap is None and ModelSettings(base="b", v2v_cap=15).v2v_cap == 15
    with pytest.raises(ValueError):
        ModelSettings(base="b", v2v_cap=-1)
    r = junction(inbox=[claim("ag_N_2", "N", "S")])
    for bad in (-1, 1.5, True):
        with pytest.raises(ValueError):
            render_prompt(r, False, bad)


def test_text_twin_rejects_a_memory_claim_younger_than_the_inbox():
    r = junction(inbox=[claim("ag_N_2", "N", "S")], remembered=[claim("ag_S_3", "S", "W", age=0.0)])
    with pytest.raises(ValueError, match="younger than the inbox"):
        cap_v2v_text(render_prompt(r), 15)


def test_frozen_question_prompts_keep_their_question():
    r = junction(inbox=[claim(f"ag_N_{i}", "N", "S", eta=float(i)) for i in range(4)])
    question = "\n\nQuestion: which vehicle?\nOptions: a, b\n\nAnswer with the option only."
    msgs = [{"role": "system", "content": "s"}, {"role": "user", "content": render_prompt(r) + question}]
    out = with_view(msgs, "full", 2)
    assert out[0] == msgs[0] and out[1]["content"] == render_prompt(r, "full", 2) + question


# -- random scenes: text twin == record rendering --------------------------------------------------------------- #

def test_random_scenes_text_twin_equals_record():
    rng = random.Random(7)
    arms = "NESW"
    for k in range(300):
        me = tuple(rng.sample(arms, 2))
        inbox, rem = [], []
        for i in range(rng.randint(0, 22)):
            o, d = rng.sample(arms, 2)
            extra = {"committed": rng.random() < 0.15, "emergency": rng.random() < 0.05,
                     "waited": rng.choice([0.0, 2.5, 6.0]), "eta": round(rng.uniform(0, 9), rng.choice([0, 1, 2]))}
            if rng.random() < 0.1:
                extra["status"] = "cleared"
            if rng.random() < 0.05:
                extra["eta"] = rng.choice([float("nan"), "x"])
            c = claim(f"ag_{o}_{rng.randint(1, 12)}", o, d, msg=f"m{k}_{i}", **extra)
            if rng.random() < 0.3:
                c = c.model_copy(update={"timestamp": NOW - rng.choice([1.0, 1.5, 2.0])})
                rem.append(c)
            else:
                inbox.append(c)
        r = junction(inbox=inbox, remembered=sorted(rem, key=lambda m: (m.timestamp, m.msg_id)), me=me,
                     agent=f"ag_{me[0]}_1")
        check_twin(r, rng.choice([0, 1, 3, 5, 15]))


def test_capping_again_with_a_smaller_cap_is_refused():
    r = junction(inbox=[claim(f"ag_N_{i}", "N", "S", eta=float(i)) for i in range(4)])
    capped = render_prompt(r, "full", 2)
    assert cap_v2v_text(capped, 2) == cap_v2v_text(capped, 3) == capped
    with pytest.raises(ValueError, match="already capped"):
        cap_v2v_text(capped, 1)


# -- question generators: never about a claim the capped prompt does not show in full --------------------------- #

def test_question_generators_ask_only_about_claims_in_full():
    from src.benchmark import questions as Q
    from src.dataset import qa

    inbox = [claim("ag_N_2", "N", "S", eta=5.0), claim("ag_S_3", "S", "W", eta=6.5), claim("ag_W_4", "W", "S", eta=8.0),
             claim("ag_E_5", "E", "S", eta=9.5)]
    r = junction(inbox=inbox, remembered=[claim("ag_N_7", "N", "E", eta=7.0, age=2.0)])  # stale: not in full
    r = r.model_copy(update={"perception": r.perception.model_copy(update={
        "road": r.perception.road.model_copy(update={"distance_to_junction": 40.0})})})
    full = {"ag_N_2", "ag_S_3"}  # cap 2: the two conflicting claims
    ids = ("ag_N_2", "ag_S_3", "ag_W_4", "ag_E_5", "ag_N_7")
    gens = {"S2": Q.s2_side, "T3": Q.t3_arrival_order, "P2": qa.p2_claim_origin, "P3": qa.p3_eta_order,
            "P9": qa.p9_vehicle_side}
    for tid, gen in gens.items():
        named, named_uncapped = set(), set()
        for seed in range(40):
            for cap, out in ((2, named), (None, named_uncapped)):
                kw = {} if cap is None else {"v2v_cap": cap}
                c = gen(r, random.Random(seed), future=lambda dt: None, horizon=3.0, **kw)
                if c is not None:
                    out.update(v for v in ids if v in c.question or v in c.options)
        assert named and named <= full, (tid, named)
        assert named_uncapped - full, tid  # without the cap the other claims are asked about too
    assert set(qa.latest_claims(r, 2)) == full and set(qa.latest_claims(r)) == full | {"ag_W_4", "ag_E_5", "ag_N_7"}
    c = Q.s2_side(r, random.Random(0), v2v_cap=2)
    assert Q.messages(r, c, 2)[1]["content"].startswith(render_prompt(r, False, 2) + "\n\nQuestion: ")
    assert Q.messages(r, c) == Q.messages(r, c, None)
    pairs = Q.candidates([r], 0, 3.0, ["S2", "T3"], v2v_cap=2)
    assert pairs and all(p[0] is r for items in pairs.values() for p in items)
    assert Q.candidates([r], 0, 3.0, ["S2", "T3"]) == Q.candidates([r], 0, 3.0, ["S2", "T3"], v2v_cap=None)


def test_p11_yield_never_cites_a_blocker_hidden_by_the_cap(monkeypatch):
    from src.benchmark import questions as Q
    from src.dataset import qa

    r = junction(inbox=[claim("ag_N_2", "N", "S", eta=1.0), claim("ag_S_3", "S", "W", eta=2.0)])
    why = {"rule": "yield", "prediction": "no", "reach": 10.0, "distance": 20.0,
           "blockers": [{"vehicle": "ag_S_3", "why": "it arrives first"}]}
    monkeypatch.setattr(qa, "entry_evidence", lambda r, h: dict(why))
    monkeypatch.setattr(Q, "t5_junction_entry", lambda r, rng, **_: Q.Candidate("T5", "q", ["yes", "no"], "no", "no", {}))
    ask = lambda cap: qa.p11_entry(r, random.Random(0), lambda dt: None, **({} if cap is None else {"v2v_cap": cap}))
    assert ask(None).cls == "no-yield" and ask(2).cls == "no-yield"
    assert ask(1) is None  # ag_S_3 (ETA 2.0) only in the summary line


def test_config_cap_is_strict():
    """A YAML 'v2v_cap: true' (next to 'conflict_feature: true') must be rejected, not read as a cap of 1."""
    import pytest
    from pydantic import ValidationError

    from src.dataset.build import BuildConfig
    from src.training.config import ModelSettings
    assert ModelSettings(base="b", v2v_cap=15).v2v_cap == 15 and ModelSettings(base="b").v2v_cap is None
    for bad in (True, "15", -1):
        with pytest.raises(ValidationError):
            ModelSettings(base="b", v2v_cap=bad)
    assert "v2v_cap" in BuildConfig.model_fields
    assert BuildConfig.model_fields["v2v_cap"].annotation == ModelSettings.model_fields["v2v_cap"].annotation
