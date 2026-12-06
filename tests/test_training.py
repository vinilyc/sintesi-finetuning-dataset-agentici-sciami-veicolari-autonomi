"""Unit tests of the training: decoding, closed-loop controller, agreement, selection, curriculum."""

from __future__ import annotations

import copy
import json
import random

import pytest
import torch
from transformers import Qwen2Config, Qwen2ForCausalLM

from src.agents.policies import MergeAgent
from src.agents.policies.merge import merge_gap, merge_urgency
from src.agents.policies.common import MAX_DECEL, safe_gap
from src.agents.schema import DecisionStep, Maneuver, Performative, Relation, RiskLevel, Role, Topic
from src.dataset.formats import decision_payload, render_prompt
from src.training.config import load_training_config
from src.training.controller import LearnedController, parse_decision
from src.training.evaluation import compare, open_loop_metrics
from src.training import inference
from src.training.inference import GraphDecoder
from src.training.rollout import curriculum
from src.utils.config import CONFIG_DIR
from tests.conftest import descriptor, ego_state, message, neighbor, perception


@pytest.fixture(scope="module")
def tiny_model():
    torch.manual_seed(0)
    config = Qwen2Config(vocab_size=96, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                         num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=256)
    return Qwen2ForCausalLM(config).eval()


def test_static_decoder_equals_greedy_generate(tiny_model):
    """Left padding, static cache, attended length and the in-place mask give the same tokens as
    ``generate`` with the eager attention of Transformers."""
    reference = copy.deepcopy(tiny_model)
    reference.set_attn_implementation("eager")
    decoder = GraphDecoder(tiny_model, eos_ids=[95], pad_id=0, cache_len=96, max_new_tokens=12, max_batch=4)
    decoder.lengths = [32, 64, 96]  # first chunk (width 30) attends 64 positions, the second (width 12) 32
    rng = random.Random(1)
    prompts = [[rng.randrange(1, 95) for _ in range(n)] for n in (5, 17, 9, 30, 12)]
    outputs = decoder.generate(prompts)  # 5 prompts with max_batch 4: two chunks, padded bucket
    for prompt, out in zip(prompts, outputs):
        ref = reference.generate(torch.tensor([prompt]), max_new_tokens=12, do_sample=False, eos_token_id=95,
                                 pad_token_id=0)[0, len(prompt):].tolist()
        assert out == ref[:len(out)] and (len(out) == 12 or ref[len(out)] == 95)



def test_single_bucket_pads_every_batch_to_max_batch(tiny_model):
    """One static cache (models without grouped K/V heads): same tokens, a single slot of max_batch rows."""
    reference = GraphDecoder(copy.deepcopy(tiny_model), eos_ids=[95], pad_id=0, cache_len=64, max_new_tokens=8,
                             max_batch=4)
    single = GraphDecoder(tiny_model, eos_ids=[95], pad_id=0, cache_len=64, max_new_tokens=8, max_batch=4,
                          single_bucket=True)
    assert reference.buckets == [1, 2, 4] and single.buckets == [4]
    rng = random.Random(2)
    prompts = [[rng.randrange(1, 95) for _ in range(n)] for n in (6, 11)]
    assert single.generate(prompts) == reference.generate(prompts) and list(single._slots) == [4]


def test_gqa_attention_equals_sdpa_with_repeated_heads():
    torch.manual_seed(0)
    b, h, kvh, q, keys, d, length = 3, 14, 2, 5, 40, 16, 24
    key, value = torch.randn(b, kvh, keys, d), torch.randn(b, kvh, keys, d)
    k = key[:, :, :length].repeat_interleave(h // kvh, dim=1)  # head i uses K/V head i // (h // kvh)
    v = value[:, :, :length].repeat_interleave(h // kvh, dim=1)
    module = torch.nn.Module()
    module.num_key_value_groups, module.is_causal = h // kvh, True
    for rows in (1, q):  # decoding step (own kernel) and prompt (SDPA)
        query = torch.randn(b, h, rows, d)
        mask = torch.where(torch.rand(b, 1, rows, length) < 0.3, inference.NEG, 0.0)
        out, _ = inference._gqa_attention(module, query, key, value, mask, scaling=0.25)
        ref = torch.nn.functional.scaled_dot_product_attention(query, k, v, attn_mask=mask, scale=0.25)
        torch.testing.assert_close(out, ref.transpose(1, 2), atol=1e-5, rtol=1e-5)


def test_decoder_skips_prompts_that_do_not_fit(tiny_model):
    decoder = GraphDecoder(tiny_model, eos_ids=[95], pad_id=0, cache_len=40, max_new_tokens=12, max_batch=2)
    assert decoder.generate([[1] * 29, [2] * 5])[0] is None


# --------------------------------------------------------------------------- controller


def _merge_record(rng, inbox=()) -> tuple[MergeAgent, DecisionStep]:
    agent = MergeAgent(descriptor("ramp_0", Role.MERGING), rng)
    p = perception(ego_state(speed=15.0, edge="accel"), [neighbor("main_1", Relation.LEFT_FOLLOW, 4.0, 25.0, 15.0)],
                   inbox, num_lanes=3, speed_limit=27.8, distance_to_lane_end=20.0,
                   extras={"segment": "accel", "on_acceleration_lane": True})
    reasoning, action = agent.step(p)
    record = DecisionStep(episode_id="e", scenario="lane_merge", step=100, time=10.0, agent=agent.descriptor,
                          perception=p, reasoning=reasoning, action=action)
    return agent, record


def _answer(maneuver: str, speed: float | None = 10.0, messages=()) -> str:
    return json.dumps({"maneuver": maneuver, "target_speed": speed, "messages": list(messages)})


def test_valid_answer_replaces_the_expert_action(rng):
    agent, record = _merge_record(rng)
    [request] = [m for m in record.action.messages if m.performative == Performative.REQUEST]
    assert request.msg_id in agent.memory.sent
    controller = LearnedController(lambda convs: [_answer("decelerate", 12.0)])
    [action] = controller.decide([(agent, record)])
    assert action.maneuver == Maneuver.DECELERATE and action.target_speed == 12.0 and not action.messages
    assert request.msg_id not in agent.memory.sent  # the expert request was never sent
    assert controller.steps[0].executed == "learner" and controller.steps[0].intervention is None


def test_model_messages_get_real_ids_and_are_remembered(rng):
    agent, record = _merge_record(rng)
    msg = {"to": "main_1", "performative": "request", "topic": "merge_gap", "content": {"speed": 15.0}}
    controller = LearnedController(lambda convs: [_answer("stop", 0.0, [msg])])
    [action] = controller.decide([(agent, record)])
    [sent] = action.messages
    assert sent.sender == "ramp_0" and "pending" not in sent.msg_id and sent.msg_id in agent.memory.sent


@pytest.mark.parametrize("answer", [
    "not json",
    _answer("teleport"),
    _answer("decelerate", -3.0),
    _answer("stop", 0.0, [{"to": "main_1", "performative": "accept", "topic": "merge_gap"}]),  # accept without request
    _answer("stop", 0.0, [{"to": "main_1", "performative": "accept", "topic": "merge_gap",
                           "in_reply_to": "main_1#99"}]),  # reply to a request that was never received
    None,  # prompt too long
])
def test_invalid_answers_fall_back_to_the_expert(rng, answer):
    agent, record = _merge_record(rng)
    controller = LearnedController(lambda convs: [answer])
    [action] = controller.decide([(agent, record)])
    assert action == record.action and controller.steps[0].intervention == "invalid"


def test_reply_to_a_received_request_is_valid(rng):
    request = message("main_1", Performative.REQUEST, Topic.MERGE_GAP, receiver="ramp_0", msg_id="main_1#7")
    agent, _ = _merge_record(rng, inbox=[request])
    reply = {"to": "main_1", "performative": "reject", "topic": "merge_gap", "in_reply_to": "main_1#7"}
    _, action = parse_decision(_answer("stop", 0.0, [reply]), agent)
    assert action.messages[0].in_reply_to == "main_1#7"


def test_reply_to_another_vehicle_than_the_requester_is_invalid(rng):
    request = message("main_1", Performative.REQUEST, Topic.MERGE_GAP, receiver="ramp_0", msg_id="main_1#7")
    agent, _ = _merge_record(rng, inbox=[request])
    reply = {"to": "main_2", "performative": "reject", "topic": "merge_gap", "in_reply_to": "main_1#7"}
    with pytest.raises(ValueError, match="not to its sender"):
        parse_decision(_answer("stop", 0.0, [reply]), agent)


@pytest.mark.parametrize("message_", [
    {"to": None, "performative": "inform", "topic": "platoon", "content": {"platoon_id": "P0", "members": ["a"]}},
    {"to": None, "performative": "inform", "topic": "platoon", "content": {"speed": "fast", "x": 1.0, "y": 2.0}},
    {"to": None, "performative": "inform", "topic": "state", "content": {"intent": "merge", "x": "40", "speed": 20.0}},
    {"to": None, "performative": "warn", "topic": "hazard", "content": {"recommended_speed": "slow"}},
])
def test_messages_without_what_the_receivers_read_are_invalid(rng, message_):
    """A malformed message would make the receiving expert fail and end the episode: the answer is invalid."""
    agent, record = _merge_record(rng)
    controller = LearnedController(lambda convs: [_answer("maintain_speed", 20.0, [message_])])
    [action] = controller.decide([(agent, record)])
    assert action == record.action and controller.steps[0].intervention == "invalid"
    assert "content" in controller.steps[0].error


def test_join_acceptance_needs_the_joiner_in_the_member_list(rng):
    from src.agents.schema import V2VMessage
    from src.training.controller import check_content

    def accept(members):
        return V2VMessage(msg_id="ag_pl_0#1", sender="ag_pl_0", receiver="ag_join_0", performative=Performative.ACCEPT,
                          topic=Topic.PLATOON_JOIN, timestamp=1.0, in_reply_to="ag_join_0#1",
                          content={"platoon_id": "P0", **({} if members is None else {"members": members})})
    check_content(accept(["ag_pl_0", "ag_join_0"]))
    for members in (None, ["ag_pl_0"], ["ag_join_0", "ag_pl_0"], "ag_pl_0,ag_join_0"):
        with pytest.raises(ValueError):
            check_content(accept(members))


def test_shield_leaves_the_expert_maneuver_alone(rng):
    """Under critical risk the expert itself may not brake (e.g. clearing the junction): the same answer is the
    expert's, not an intervention."""
    agent, record = _merge_record(rng)
    critical = record.model_copy(deep=True)
    critical.reasoning.risk.level = RiskLevel.CRITICAL
    critical.action = critical.action.model_copy(update={"maneuver": Maneuver.MAINTAIN_SPEED})
    controller = LearnedController(lambda convs: [_answer("maintain_speed", 20.0)])
    controller.decide([(agent, critical)])
    assert controller.steps[0].intervention is None
    controller = LearnedController(lambda convs: [_answer("accelerate", 20.0)])
    controller.decide([(agent, critical)])
    assert controller.steps[0].intervention == "safety"


def test_shield_overrides_a_non_braking_answer_in_a_critical_situation(rng):
    agent, record = _merge_record(rng)
    critical = record.model_copy(deep=True)
    critical.reasoning.risk.level = RiskLevel.CRITICAL
    for shield, expected in ((True, "safety"), (False, None)):
        controller = LearnedController(lambda convs: [_answer("accelerate", 20.0)], shield=shield)
        controller.decide([(agent, critical)])
        assert controller.steps[0].intervention == expected


# --------------------------------------------------------------------------- evaluation


def test_agreement_requires_maneuver_speed_and_messages():
    expert = {"maneuver": "decelerate", "target_speed": 20.0,
              "messages": [{"to": None, "performative": "inform", "topic": "state", "content": {"a": 1}}]}
    same = {**expert, "target_speed": 20.6, "messages": [{**expert["messages"][0], "content": {"a": 2}}]}
    assert compare(expert, same, 1.0) == {"maneuver": True, "agrees": True, "messages": True}
    assert not compare(expert, {**same, "target_speed": 22.0}, 1.0)["agrees"]
    assert not compare(expert, {**same, "messages": []}, 1.0)["messages"]
    assert not compare(expert, {**same, "target_speed": "27.78 m/s"}, 1.0)["agrees"]  # text, not a number
    assert compare(expert, None, 1.0) == {"maneuver": False, "agrees": False, "messages": False}


def test_open_loop_metrics(rng):
    _, record = _merge_record(rng)
    reference = json.dumps(decision_payload(record))
    sample = {"messages": [{}, {}, {"content": reference}], "meta": {"scenario": "lane_merge"}}
    m = open_loop_metrics([sample, sample, sample], [reference, "garbage", None])
    assert m["overall"]["parse_rate"] == pytest.approx(1 / 3, abs=1e-3)
    assert m["overall"]["maneuver_accuracy"] == pytest.approx(1 / 3, abs=1e-3)
    assert m["confusion"]["stop"] == {"stop": 1, "invalid": 2}


def test_curriculum_favours_edge_cases_with_more_failures():
    rates = {"lane_merge": {"comm_loss": 0.9}}
    specs = curriculum(["lane_merge"], 200, 5000, 0.2, rates, random.Random(0))
    forced = [s.forced[0] for s in specs if s.forced]
    assert len({s.seed for s in specs}) == 200
    assert forced.count("comm_loss") > len(forced) / 2
    assert 0.1 < sum(s.kind == "nominal" for s in specs) / 200 < 0.3


@pytest.mark.parametrize("name", sorted(p.name for p in CONFIG_DIR.glob("training*.yaml")))
def test_training_config_loads_and_benchmark_is_disjoint_from_rollouts(name):
    cfg = load_training_config(CONFIG_DIR / name)
    bench = {(s.scenario, s.seed) for s in cfg.benchmark.specs()}
    ro = cfg.loop.rollout
    for r in range(1, cfg.loop.rounds + 1):
        specs = curriculum(list(cfg.benchmark.scenarios), ro.episodes_per_scenario, ro.seed_start + 100 * r,
                           ro.nominal_share, {}, random.Random(r))
        assert not bench & {(s.scenario, s.seed) for s in specs}


# --------------------------------------------------------------------------- belief state


def test_belief_records_requests_replies_and_policy_state(rng):
    agent, record = _merge_record(rng)
    [request] = [m for m in record.action.messages if m.performative == Performative.REQUEST]
    reply = message("main_1", Performative.REJECT, Topic.MERGE_GAP, {"reason": "x"}, receiver="ramp_0",
                    in_reply_to=request.msg_id, t=10.4, msg_id="main_1#3")
    p = perception(ego_state(speed=14.0, edge="accel"), [], [reply], now=10.5, num_lanes=3, speed_limit=27.8,
                   distance_to_lane_end=15.0, extras={"segment": "accel", "on_acceleration_lane": True})
    agent.step(p)
    b = agent.belief
    assert [m.msg_id for m in b.my_requests] == [request.msg_id] and b.replies[0].msg_id == "main_1#3"
    assert request.msg_id in {m.msg_id for m in b.sent}  # sent at the previous decision
    assert b.facts["desired_speed"] == 27.8 and b.facts["last_maneuver"] == "stop"
    record = record.model_copy(update={"belief": b, "time": 10.5})
    prompt = render_prompt(record)
    assert "Memory:" in prompt and f"my request [{request.msg_id}] to main_1" in prompt and "reject 0.1 s ago" in prompt
    assert "desired_speed=27.80" in prompt and "last_maneuver" not in prompt  # the model must not copy it


def test_prompt_gives_the_safe_gap_of_lane_neighbors(rng):
    """Leader: ego follows it; follower in the target lane: it follows ego (as the merge expert checks).

    On the acceleration lane the target-lane neighbours get the (shorter) gap the merger accepts."""
    agent, record = _merge_record(rng)  # ego 15 m/s on the acceleration lane, main_1 left follower at 25 m/s
    prof = agent.profile
    follow = merge_gap(25.0, 15.0, prof, merge_urgency(20.0))
    assert follow < prof.min_gap + prof.time_headway * 25.0 + (25.0**2 - 15.0**2) / (2 * MAX_DECEL)
    assert f"main_1 [left_follow] gap 4.0 m (safe to merge {follow:.1f} m)" in render_prompt(record)
    lead = neighbor("main_2", Relation.LEAD, 30.0, 10.0, 15.0)
    p = record.perception.model_copy(update={"neighbors": [lead]})
    lead_gap = prof.min_gap + prof.time_headway * 15.0 + (15.0**2 - 10.0**2) / (2 * MAX_DECEL)
    assert f"gap 30.0 m (safe {lead_gap:.1f} m)" in render_prompt(record.model_copy(update={"perception": p}))


def test_prompt_projects_merge_beacons_onto_ego_lane(rng):
    """A beacon 0.5 s old is extrapolated with its speed, as the expert does before following the merger."""
    agent = MergeAgent(descriptor("main_0", Role.MAINLINE), rng)
    beacon = message("ramp_0", Performative.INFORM, Topic.STATE, t=9.5, content={
        "intent": "merge", "segment": "accel", "distance_to_lane_end": 80.0, "speed": 20.0, "x": 130.0})
    old = message("ramp_1", Performative.INFORM, Topic.STATE, t=7.0, msg_id="ramp_1#1", content={
        "intent": "merge", "segment": "accel", "distance_to_lane_end": 10.0, "speed": 0.0, "x": 200.0})
    p = perception(ego_state(speed=25.0, x=100.0, edge="accel", lane_index=1), [], [beacon, old], num_lanes=3,
                   speed_limit=27.8, extras={"segment": "accel", "on_acceleration_lane": False})
    reasoning, action = agent.step(p)
    record = DecisionStep(episode_id="e", scenario="lane_merge", step=100, time=10.0, agent=agent.descriptor,
                          perception=p, reasoning=reasoning, action=action, belief=agent.belief)
    prompt = render_prompt(record)
    safe = safe_gap(25.0, 20.0, agent.profile)
    assert f"- ramp_0 on accel: 35.0 m ahead of me (safe {safe:.1f} m), speed 20.00 m/s" in prompt  # 130 + 10 - 105
    assert "ramp_1 on" not in prompt  # older than the beacon TTL


def test_retracted_messages_leave_the_belief(rng):
    agent, record = _merge_record(rng)
    agent.retract(record.action)
    assert not agent.memory.sent and not agent._sent_log


def test_records_without_belief_render_as_before(rng):
    _, record = _merge_record(rng)
    assert "Memory:" not in render_prompt(record.model_copy(update={"belief": None}))
