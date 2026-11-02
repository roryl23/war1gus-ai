"""Offline checks of curriculum evidence gates (no engine claims)."""
import gzip
import importlib.util
import json
import re
import subprocess
import sys
from pathlib import Path
import pytest

HERE = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("curriculum", HERE / "curriculum.py")
CURRICULUM = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(CURRICULUM)


def demonstration(cycle, identity, selected=1, stage=None, verb=None, actor=28):
    header = [5] + [0] * 7 + [64, 64, 1, 2] + [0] * 10
    entity = [0] * 19
    kind = {"actor": 13, "action": 14, "entity": 15, "x": 16, "y": 17}
    choice = [kind.get(stage, 13), 1] + [0] * 10 + [1 if stage in (None, "actor") else 0]
    candidates = [0] * 13 + choice
    record = {"type": "war1gus-ai.demonstration", "cycle": cycle,
              "demonstration_id": identity, "state": header + entity + candidates,
              "selected": selected}
    if stage is not None:
        record.update(stage=stage, command={"actor": actor, "verb": verb})
    return record


def test_first_hall_requires_spend_and_completed_hall_effect(tmp_path):
    for race, roster in CURRICULUM.MANIFEST["normal_races"].items():
        key = f"{race}:build-at:{roster['first_hall']}"
        first_hall = roster["first_hall"]
        hall = f"unit-{race}-town-hall"
        events = [
            {"type": "war1gus-ai.publish", "published": True, "verb": "build-at",
             "argument_type": first_hall, "argument_x": 17, "argument_y": 19,
             "actor": 28, "player": 0, "cycle": 128},
            {"type": "order_effect", "actor": 28, "cycle": 129,
             "before_action": 1, "after_action": 17},
            {"type": "construction_start_effect", "actor": 28, "unit": 70,
             "ident": first_hall, "x": 17, "y": 19, "cycle": 129},
            {"type": "unit_spawn_effect", "actor": -1, "unit": 70, "owner": 0,
             "ident": first_hall, "x": 17, "y": 19, "cycle": 130},
            {"type": "unit_effect", "target": 70, "field": "Ident",
             "before": first_hall, "after": hall, "cycle": 131},
        ]
        output = tmp_path / f"{race}.json"
        assert key in CURRICULUM.report(events, race, "evaluate", output)["uncovered"]
        events.insert(1, {"type": "resource_spend", "cycle": 129})
        assert key in CURRICULUM.report(events, race, "evaluate", output)["proved"]


def test_road_needs_neutral_unit_at_published_site_and_spend(tmp_path):
    key = "human:build-at:unit-road"
    publication = {"type": "war1gus-ai.publish", "published": True, "cycle": 128,
                   "actor": 28, "verb": "build-at", "argument_type": "unit-road",
                   "argument_x": 17, "argument_y": 19}
    worker = {"type": "order_effect", "actor": 28, "cycle": 129,
              "before_action": 1, "after_action": 17}
    effect = {"type": "terrain_effect", "key": key, "attempt_cycle": 128,
              "cycle": 256, "x": 17, "y": 19, "before": 0, "after": 1}
    spend = {"type": "resource_spend", "cycle": 192}
    provenance = [
        {"type": "construction_start_effect", "actor": 28, "unit": 70,
         "ident": "unit-road", "x": 17, "y": 19, "cycle": 129},
        {"type": "unit_spawn_effect", "actor": -1, "unit": 70, "owner": 15,
         "ident": "unit-road", "x": 17, "y": 19, "cycle": 200},
    ]
    output = tmp_path / "road.json"
    assert key in CURRICULUM.report([publication, worker, effect, *provenance],
                                    "human", "evaluate", output)["uncovered"]
    assert key in CURRICULUM.report([publication, worker, spend, provenance[0],
                                     provenance[1] | {"x": 18}],
                                    "human", "evaluate", output)["uncovered"]
    assert key in CURRICULUM.report([publication, worker, effect, spend, *provenance],
                                    "human", "collect", output)["proved"]
    attempt = {"type": "teacher_attempt", "accepted": True, "cycle": 120,
               "attempt_cycle": 120, "attempt_id": "road", "actor": 28, "verb": "build-at"}
    issued = {"type": "teacher_publication", "accepted": True, "cycle": 128,
              "attempt_cycle": 120, "attempt_id": "road", "demonstration_id": "road",
              "actor": 28, "verb": "build-at"}
    labels = [demonstration(120, "road"), demonstration(124, "road")]
    corpus = tmp_path / "road.jsonl"
    assert CURRICULUM.promote_corpus([attempt, publication, issued, worker, spend,
                                      provenance[0], provenance[1] | {"x": 18}, effect,
                                      *labels], corpus) == 0
    assert CURRICULUM.promote_corpus([attempt, publication, issued, worker, spend,
                                      provenance[0], *provenance[1:], effect, *labels],
                                     corpus) == 2


def test_attack_requires_damage_by_published_actor_to_published_target(tmp_path):
    publication = {"type": "war1gus-ai.publish", "published": True, "verb": "attack",
                   "cycle": 128, "actor": 7, "actor_ident": "unit-footman", "argument_target": 31}
    order = {"type": "order_effect", "cycle": 129, "actor": 7, "ident": "unit-footman",
             "before_action": 1, "after_action": 6}
    hit = {"type": "execution_damage", "cycle": 140, "actor": 8, "target": 31, "amount": 5}
    output = tmp_path / "attack.json"
    key = "human:owned-trained:unit-footman:attack"
    assert key in CURRICULUM.report([publication, order, hit], "human", "evaluate", output)["uncovered"]
    assert key in CURRICULUM.report([publication, order, hit | {"actor": 7, "target": 32}],
                                    "human", "evaluate", output)["uncovered"]
    assert key in CURRICULUM.report([publication, order, hit | {"actor": 7}],
                                    "human", "evaluate", output)["proved"]
    assert key in CURRICULUM.report([publication, order, hit | {"actor": 7},
                                     {"type": "execution_dropped", "cycle": 141, "count": 1}],
                                    "human", "evaluate", output)["uncovered"]


def test_attack_proof_ends_at_next_accepted_native_order_not_rejected_one():
    key = "human:owned-trained:unit-footman:attack"
    first = {"type": "war1gus-ai.publish", "published": True,
             "cycle": 100, "player": 0, "actor": 7,
             "actor_ident": "unit-footman", "verb": "attack",
             "argument_target": 31}
    first_entry = {"type": "order_effect", "cycle": 101, "actor": 7,
                   "before_action": 1, "after_action": 6}
    reissue = {**first, "cycle": 120}
    first_exit = {"type": "order_effect", "cycle": 118, "actor": 7,
                  "before_action": 6, "after_action": 1}
    second_entry = {**first_entry, "cycle": 121}
    hit = {"type": "execution_damage", "cycle": 140, "actor": 7,
           "target": 31, "amount": 5}

    def proved(events, publication):
        return key in CURRICULUM.report(
            events, "human", "collect", None,
            publication_event=publication)["proved"]

    # A same-action reissue emits no 6 -> 6 order_effect; without a new
    # observed attack entry, the reissue itself cannot claim the later hit.
    assert not proved([first, first_entry, reissue, hit], first)
    assert not proved([first, first_entry, reissue, hit], reissue)
    # An actual 6 -> 1 exit then 1 -> 6 re-entry supplies the new order
    # observation: only the later accepted publication owns subsequent hits.
    stream = [first, first_entry, first_exit, reissue, second_entry, hit]
    assert not proved(stream, first)
    assert proved(stream, reissue)
    stop = {**first, "cycle": 120, "verb": "stop"}
    assert not proved([first, first_entry, stop,
                       first_exit | {"cycle": 121}, hit], first)
    assert proved([first, first_entry, stop | {"published": False}, hit], first)
    other_target = {**reissue, "argument_target": 32}
    assert not proved([first, first_entry, other_target, hit], first)


def test_damage_spell_excludes_ordinary_attacks_and_other_spells(tmp_path):
    key = "human:cast:spell-rain-of-fire"
    publication = {"type": "war1gus-ai.publish", "published": True, "verb": "cast-position",
                   "cycle": 128, "actor": 7, "player": 0, "actor_current_action": 1,
                   "argument_spell": "spell-rain-of-fire", "argument_x": 20, "argument_y": 20}
    spell = {"type": "execution_spell", "cycle": 130, "actor": 7, "target": -1,
             "spell": "spell-rain-of-fire", "x": 20, "y": 20, "automatic": False}
    damage = {"type": "execution_damage", "cycle": 131, "actor": 7,
              "target": 31, "amount": 5, "x": 21, "y": 20}
    affected = {"type": "unit_effect", "cycle": 132, "target": 31, "owner": 2,
                "field": "HitPoints", "before": 20, "after": 15}
    events = [publication, spell, damage, affected]
    output = tmp_path / "damage.json"
    assert key in CURRICULUM.report(events, "human", "evaluate", output)["proved"]
    attack = {"type": "order_effect", "cycle": 129, "actor": 7, "after_action": 6}
    assert key in CURRICULUM.report([*events, attack], "human", "evaluate", output)["uncovered"]
    other = spell | {"spell": "spell-hail", "cycle": 129}
    assert key in CURRICULUM.report([*events, other], "human", "evaluate", output)["uncovered"]
    freeze = spell | {"spell": "spell-freeze", "cycle": 120}
    assert key in CURRICULUM.report([freeze, *events], "human", "evaluate", output)["proved"]
    old_hail = spell | {"spell": "spell-hail", "cycle": 100}
    assert key in CURRICULUM.report([old_hail, *events], "human", "evaluate", output)["uncovered"]


def test_autocast_needs_automatic_spell_and_changed_target(tmp_path):
    key = "human:cast-auto:spell-slow"
    publication = {"type": "war1gus-ai.publish", "published": True, "verb": "cast-auto",
                   "cycle": 128, "actor": 72, "player": 0, "argument_value": "spell-slow"}
    execution = {"type": "execution_spell", "cycle": 130, "actor": 72,
                 "target": 31, "spell": "spell-slow", "automatic": False}
    effect = {"type": "unit_effect", "cycle": 132, "target": 31, "owner": 2,
              "field": "Slow", "before": 0, "after": 800}
    output = tmp_path / "autocast.json"
    assert key in CURRICULUM.report([publication, execution, effect],
                                    "human", "evaluate", output)["uncovered"]
    assert key in CURRICULUM.report([publication, execution | {"automatic": True}],
                                    "human", "evaluate", output)["uncovered"]
    assert key in CURRICULUM.report([publication, execution | {"automatic": True}, effect],
                                    "human", "evaluate", output)["proved"]


def test_research_needs_changed_stat_or_native_spell_availability(tmp_path):
    stat_key = "human:research:upgrade-sword1"
    research = {"type": "war1gus-ai.publish", "published": True, "cycle": 128,
                "actor": 9, "player": 0, "verb": "research", "argument_value": "upgrade-sword1"}
    completed = {"type": "capability_effect", "key": stat_key,
                 "before": "A", "after": "R", "cycle": 200}
    stat = {"type": "research_stat_effect", "key": stat_key, "field": "PiercingDamage",
            "actor": 7, "before": 2, "after": 3, "cycle": 200}
    output = tmp_path / "research.json"
    working = {"type": "order_effect", "cycle": 129, "actor": 9,
               "before_action": 1, "after_action": 12}
    assert stat_key in CURRICULUM.report([research, working, completed],
                                         "human", "evaluate", output)["uncovered"]
    observed_stat = {"type": "unit_effect", "cycle": 200, "target": 7, "owner": 0,
                     "field": "PiercingDamage", "before": 2, "after": 3}
    assert stat_key in CURRICULUM.report([research, working, completed, stat], "human",
                                         "evaluate", output)["uncovered"]
    assert stat_key in CURRICULUM.report([research, working, completed, stat, observed_stat],
                                         "human", "evaluate", output)["proved"]
    spell_key = "human:research:upgrade-freeze"
    research = research | {"argument_value": "upgrade-freeze"}
    completed = completed | {"key": spell_key}
    cast = {"type": "war1gus-ai.publish", "published": True, "cycle": 220, "actor": 14,
            "player": 0, "verb": "cast-unit", "argument_spell": "spell-freeze", "argument_target": 31}
    execution = {"type": "execution_spell", "cycle": 221, "actor": 14, "target": 31,
                 "spell": "spell-freeze", "automatic": False}
    effect = {"type": "unit_effect", "cycle": 230, "target": 31, "owner": 2,
              "field": "Slow", "before": 0, "after": 800}
    assert spell_key in CURRICULUM.report([research, working, completed, cast, execution],
                                          "human", "evaluate", output)["uncovered"]
    cast_key = "human:cast:spell-freeze"
    observed_cast = [research, working, completed, cast, execution, effect]
    cast_proof = CURRICULUM.report(observed_cast, "human", "evaluate", output)
    assert cast_key in cast_proof["proved"]
    assert spell_key in cast_proof["uncovered"]
    unchanged = "actor14:unit-sorceress:full-mana;target31:enemy:Slow0"
    unlock = {"type": "research_spell_availability_effect", "key": spell_key,
              "upgrade": "upgrade-freeze", "spell": "spell-freeze",
              "player": 0, "mode": "evaluate", "cycle": 200, "baseline_cycle": 1,
              "actor": 14, "actor_ident": "unit-sorceress", "verb": "cast-unit",
              "target_kind": "enemy-unit", "target": 31, "target_owner": 2,
              "before": False, "after": True, "allow_before": "A", "allow_after": "R",
              "mana_before": 100, "mana_after": 100, "hp_before": 40, "hp_after": 40,
              "target_hp_before": 60, "target_hp_after": 60,
              "spell_executions_before": 0, "spell_executions_after": 0,
              "diagnostic_drops_before": 0, "diagnostic_drops_after": 0,
              "precondition_same": True, "precondition_before": unchanged,
              "precondition_after": unchanged}
    assert spell_key in CURRICULUM.report([*observed_cast, unlock],
                                          "human", "evaluate", output)["proved"]


def test_wait_demonstration_requires_later_pending_job_effect(tmp_path):
    issued = {"type": "teacher_attempt", "accepted": True, "cycle": 128,
              "attempt_cycle": 128, "attempt_id": "train-1",
              "actor": 28, "verb": "train"}
    publication = {"type": "war1gus-ai.publish", "published": True, "cycle": 143,
                   "actor": 28, "player": 0, "verb": "train", "argument_value": "unit-peasant"}
    receipt = {"type": "teacher_publication", "accepted": True, "cycle": 143,
               "attempt_cycle": 128, "attempt_id": "train-1",
               "demonstration_id": "train-1", "actor": 28, "verb": "train"}
    working = {"type": "order_effect", "cycle": 144, "actor": 28,
               "before_action": 1, "after_action": 10}
    wait = {"type": "teacher_wait", "accepted": True, "cycle": 192,
            "attempt_cycle": 128, "publication_cycle": 143,
            "attempt_id": "train-1", "demonstration_id": "wait-1", "actor": 28}
    labels = [demonstration(128, "train-1"), demonstration(133, "train-1"),
              demonstration(138, "train-1"), demonstration(192, "wait-1", 0)]
    events = [issued, publication, receipt, working, wait, *labels]
    output = tmp_path / "corpus.jsonl"
    assert CURRICULUM.promote_corpus(events, output) == 0
    effect = {"type": "command_effect", "key": "human:train:unit-peasant",
              "attempt_cycle": 128, "publication_cycle": 143,
              "attempt_id": "train-1", "actor": 28, "cycle": 256}
    spawn = {"type": "unit_spawn_effect", "cycle": 256, "actor": 28, "unit": 70,
             "ident": "unit-peasant", "owner": 0}
    assert CURRICULUM.promote_corpus([*events, spawn, effect], output) == 4
    assert [json.loads(line)["cycle"] for line in output.read_text().splitlines()] == [
        128, 133, 138, 192]
    # Focused spell passes intentionally omit other productive actions, so
    # their Wait labels are partial-oracle negatives even when a job completes.
    assert CURRICULUM.promote_corpus(
        [issued, publication, receipt, working, wait | {"focused": True},
         *labels, spawn, effect], output) == 3
    assert [json.loads(line)["cycle"] for line in output.read_text().splitlines()] == [
        128, 133, 138]
    assert CURRICULUM.promote_corpus(
        [issued, publication, receipt | {"focused": True}, working,
         wait | {"focused": True}, *labels,
         demonstration(133, "train-1", 0), spawn, effect], output) == 3
    assert all(json.loads(line)["selected"] != 0
               for line in output.read_text().splitlines())
    assert CURRICULUM.promote_corpus(
        [*events, spawn, effect, demonstration(257, "train-1")], output) == 4
    assert CURRICULUM.promote_corpus(
        [*events, spawn, effect | {"attempt_id": "other"}], output) == 3
    assert CURRICULUM.promote_corpus(
        [*events, {"type": "order_effect", "cycle": 200, "actor": 28,
                   "before_action": 10, "after_action": 1},
         spawn | {"cycle": 400}, effect | {"cycle": 400}], output) == 0
    assert CURRICULUM.promote_corpus(
        [issued, publication, receipt | {"accepted": False}, working, wait,
         *labels, spawn, effect], output) == 0
    assert CURRICULUM.promote_corpus(
        [issued, publication | {"cycle": 128}, receipt, working, wait,
         *labels, spawn, effect], output) == 0
    assert CURRICULUM.promote_corpus(
        [issued | {"accepted": False}, publication, receipt, working, wait,
         *labels, spawn, effect], output) == 0


def test_publication_without_engine_effect_never_passes(tmp_path):
    command = {"type": "war1gus-ai.publish", "published": True, "verb": "train",
               "argument_value": "unit-peasant", "cycle": 128}
    result = CURRICULUM.report([command], "human", "evaluate", tmp_path / "result.json")
    assert not result["proved"]
    assert "human:train:unit-peasant" in result["uncovered"]


def test_failed_demonstration_is_not_promoted(tmp_path):
    output = tmp_path / "corpus.jsonl"
    assert CURRICULUM.promote_corpus([demonstration(128, "failed")], output) == 0
    assert output.read_text() == ""
    good = demonstration(128, "stale")["state"]
    for state in ([3, 0], good[:-1], [4, *good[1:]],
                  [*good[:22 + 19 + 13 + 12], 0, *good[22 + 19 + 13 + 13:]],
                  [*good[:22 + 19 + 13 + 12], 1 << 27, *good[22 + 19 + 13 + 13:]],
                  [*good[:22 + 19 + 12], 1, *good[22 + 19 + 13:]],
                  [*good[:22 + 19], 1, *good[22 + 19 + 1:]]):
        try:
            CURRICULUM.promote_corpus(
                [demonstration(128, "stale") | {"state": state}], output)
        except ValueError:
            pass
        else:
            raise AssertionError("stale, malformed or invented verb-mask state must be rejected")

def test_observed_root_offers_use_exact_semantic_verb_bit_range():
    state = demonstration(128, "root")["state"]
    actor_mask = 22 + 19 + 13 + 12
    state[actor_mask] = (1 << 0) | (1 << 26)
    CURRICULUM.validate_demonstration(demonstration(128, "root") | {"state": state})
    state[actor_mask - 12] = 14
    try:
        CURRICULUM.validate_demonstration(demonstration(128, "root") | {"state": state})
    except ValueError:
        pass
    else:
        raise AssertionError("nonroot candidates must not claim root offered verbs")

def test_report_metadata_does_not_relabel_historical_event_only_evidence(tmp_path):
    historical = CURRICULUM.report(
        [{"type": "war1gus-ai.demonstration", "state": [3, 0], "cycle": 128}],
        "human", "evaluate", tmp_path / "historical.json")
    assert historical["learning_contract"] is None
    contract = CURRICULUM.MANIFEST["learning_contract"]
    assert (contract["state_protocol"], contract["header_words"],
            contract["entity_words"], contract["entity_features"],
            contract["candidate_words"], contract["candidate_features"],
            contract["catalog_version"], contract["policy_version"],
            contract["checkpoint_version"]) == (5, 22, 19, 64, 13, 115, 10, 5, 7)
    current = CURRICULUM.report([], "human", "evaluate", tmp_path / "current.json",
                                learning_contract=contract)
    assert current["learning_contract"] == contract


def test_combine_rejects_collection_as_model_proof(tmp_path):
    source = tmp_path / "teacher.json"
    source.write_text(json.dumps({"schema": 1, "mode": "collect", "proved": ["human:train:unit-peasant"]}))
    try:
        CURRICULUM.combine([source], tmp_path / "combined.json")
    except ValueError:
        pass
    else:
        raise AssertionError("teacher publication must not be counted as model gameplay")


def test_combine_requires_one_completed_greedy_checkpoint(tmp_path):
    first, second = tmp_path / "first.json", tmp_path / "second.json"
    identity = {"checkpoint_sha256": "a" * 64, "selection": "greedy",
                "mode": "league-evaluate", "read_only": True,
                "eval_training_mixture": False, "rebalanced_stats": True}
    audit = {"ok": True, "entries": 1, "unclassified": []}
    first.write_text(json.dumps({"schema": 1, "mode": "evaluate", "completed": True,
                                 "catalog_audit": audit, "model_identity": identity,
                                 "proved": ["human:train:unit-peasant"]}))
    second.write_text(json.dumps({"schema": 1, "mode": "evaluate", "completed": True,
                                  "catalog_audit": audit,
                                  "model_identity": identity | {"checkpoint_sha256": "b" * 64},
                                  "proved": ["orc:train:unit-peon"]}))
    try:
        CURRICULUM.combine([first, second], tmp_path / "combined.json")
    except ValueError:
        pass
    else:
        raise AssertionError("separate specialist checkpoints cannot prove one model's coverage")
    second.write_text(json.dumps({"schema": 1, "mode": "evaluate", "completed": True,
                                  "catalog_audit": audit, "model_identity": identity,
                                  "proved": ["orc:train:unit-peon"]}))
    result = CURRICULUM.combine([first, second], tmp_path / "combined.json")
    assert {"human:train:unit-peasant", "orc:train:unit-peon"} <= set(result["proved"])
    assert result["model_identity"] == identity


def test_catalog_rejects_unclassified_available_action(tmp_path):
    options = [
        {"type": "curriculum_catalog", "actor": "unit-peasant", "verb": "build-at",
         "argument": "unit-human-farm"},
        {"type": "curriculum_catalog", "actor": "unit-conjurer", "verb": "cast-auto",
         "argument": "spell-invisibility"},
        {"type": "curriculum_catalog", "actor": "unit-medivh", "verb": "cast-auto",
         "argument": "spell-summon-spiders"},
    ]
    closed = {"type": "curriculum_catalog_end", "count": len(options),
              "player": 0, "rebalanced_stats": True}
    specs = CURRICULUM.capabilities("human")
    assert CURRICULUM.audit_catalog([*options, closed], "human", specs, player=0)["ok"]
    assert not CURRICULUM.audit_catalog(options, "human", specs, player=0)["ok"]
    unseen = {"type": "curriculum_catalog", "actor": "unit-sorceress",
              "verb": "cast-unit", "argument": "spell-unknown"}
    result = CURRICULUM.report([*options, unseen, closed | {"count": len(options) + 1}],
                               "human", "evaluate", tmp_path / "result.json",
                               completed=True, expected_player=0,
                               initial_resources={"gold": 2000, "wood": 1000}, map_size=128)
    assert not result["completed"]
    assert not result["full_coverage"]
    assert result["initial_resources"] == {"gold": 2000, "wood": 1000}
    assert result["map_size"] == 128
    assert result["catalog_audit"]["unclassified"] == [
        {"actor": "unit-sorceress", "verb": "cast-unit", "argument": "spell-unknown"}
    ]


def test_return_goods_precondition_alone_is_not_model_proof(tmp_path):
    key = "human:order:return-goods"
    precondition = {"type": "curriculum_precondition_ready", "cycle": 80, "player": 0,
                    "actor": 18, "held": 100, "resource_id": 1,
                    "source": "saved-unit-cargo"}
    publication = {"type": "war1gus-ai.publish", "published": True, "cycle": 128,
                   "actor": 18, "player": 0, "verb": "return-goods",
                   "actor_resources_held": 100}
    deposit = {"type": "resource_deposit_effect", "cycle": 145, "actor": 18,
               "player": 0, "resource": "gold", "amount": 100}
    output = tmp_path / "cargo.json"
    precondition_only = CURRICULUM.report([precondition], "human", "collect", output)
    assert precondition_only["offline_preconditions"] == [precondition]
    assert key in precondition_only["uncovered"]
    assert key in CURRICULUM.report([precondition, publication, deposit | {"actor": 19}],
                                    "human", "collect", output)["uncovered"]
    assert key in CURRICULUM.report([precondition, publication, deposit],
                                    "human", "collect", output)["proved"]
    assert key in CURRICULUM.report([precondition, publication | {"actor_resources_held": 0},
                                     deposit], "human", "collect", output)["uncovered"]
    catalog = [{"type": "curriculum_catalog", "actor": "unit-peasant", "verb": "train",
                "argument": "unit-peasant"},
               {"type": "curriculum_catalog_end", "count": 1, "player": 0,
                "rebalanced_stats": True}]
    evaluation = CURRICULUM.report([precondition, *catalog], "human", "evaluate",
                                   output, completed=True, expected_player=0)
    assert evaluation["completed"]
    assert key in evaluation["uncovered"]
    scripted_setup = precondition | {"source": "real-harvest-then-stop"}
    evaluation = CURRICULUM.report([scripted_setup, *catalog], "human", "evaluate",
                                   output, completed=True, expected_player=0)
    assert not evaluation["completed"]


def test_move_and_repair_need_actor_field_changes_not_order_transitions(tmp_path):
    output = tmp_path / "orders.json"
    move = {"type": "war1gus-ai.publish", "published": True, "cycle": 128,
            "actor": 7, "verb": "move"}
    move_order = {"type": "order_effect", "cycle": 130, "actor": 7,
                  "before_action": 1, "after_action": 5}
    move_effect = {"type": "actor_effect", "cycle": 131, "actor": 7,
                   "before_x": 10, "before_y": 10, "after_x": 11, "after_y": 10}
    key = "human:order:move"
    assert key in CURRICULUM.report([move, move_order], "human", "evaluate", output)["uncovered"]
    assert key in CURRICULUM.report([move, move_effect | {"after_x": 10}],
                                    "human", "evaluate", output)["uncovered"]
    assert key in CURRICULUM.report([move, move_effect], "human", "evaluate", output)["proved"]

    repair = {"type": "war1gus-ai.publish", "published": True, "cycle": 128,
              "actor": 7, "verb": "repair", "argument_target": 19}
    repair_order = move_order | {"after_action": 19}
    target_order = repair_order | {"actor": 19, "cycle": 131}
    target_healed = {"type": "actor_effect", "cycle": 132, "actor": 19,
                     "before_hp": 50, "after_hp": 60}
    key = "human:order:repair"
    assert key in CURRICULUM.report([repair, repair_order, target_order],
                                    "human", "evaluate", output)["uncovered"]
    assert key in CURRICULUM.report([repair, repair_order, target_healed | {"after_hp": 50}],
                                    "human", "evaluate", output)["uncovered"]
    assert key in CURRICULUM.report([repair, repair_order, target_healed],
                                    "human", "evaluate", output)["proved"]


def test_explore_proves_point_targeted_move_without_intervening_command(tmp_path):
    output = tmp_path / "explore.json"
    key = "human:order:explore"
    explore = {"type": "war1gus-ai.publish", "published": True, "cycle": 128,
               "actor": 7, "verb": "explore", "argument_x": 18, "argument_y": 20}
    moving = {"type": "order_effect", "cycle": 130, "actor": 7,
              "before_action": 1, "after_action": 5}
    moved = {"type": "actor_effect", "cycle": 131, "actor": 7,
             "before_x": 10, "before_y": 10, "after_x": 11, "after_y": 10}
    assert key in CURRICULUM.report([explore, moving], "human",
                                    "evaluate", output)["uncovered"]
    assert key in CURRICULUM.report([explore, moved], "human",
                                    "evaluate", output)["uncovered"]
    assert key in CURRICULUM.report([explore, moving, moved], "human",
                                    "evaluate", output)["proved"]
    assert key in CURRICULUM.report(
        [explore, moved | {"after_x": 18, "after_y": 20}],
        "human", "evaluate", output)["proved"]
    prior_arrival = moved | {"cycle": 128, "after_x": 18, "after_y": 20}
    assert key in CURRICULUM.report([prior_arrival, explore],
                                    "human", "evaluate", output)["uncovered"]
    interrupted = {"type": "war1gus-ai.publish", "published": True,
                   "cycle": 130, "actor": 7, "verb": "stop"}
    assert key in CURRICULUM.report([explore, moving, interrupted, moved],
                                    "human", "evaluate", output)["uncovered"]


def test_cancel_build_needs_native_foundation_removal(tmp_path):
    key = "human:order:cancel-build"
    start = {"type": "construction_start_effect", "cycle": 100, "actor": 7,
             "unit": 19, "owner": 0, "ident": "unit-human-farm", "x": 17, "y": 19}
    publication = {"type": "war1gus-ai.publish", "published": True, "cycle": 128,
                   "actor": 19, "player": 0, "verb": "cancel-build",
                   "actor_current_action": 13}
    became_idle = {"type": "order_effect", "cycle": 130, "actor": 19,
                   "before_action": 13, "after_action": 1}
    cancelled = {"type": "construction-cancelled", "cycle": 130, "actor": 19,
                 "unit": 19, "owner": 0, "ident": "unit-human-farm",
                 "x": 17, "y": 19, "refund_gold": 375, "refund_wood": 225}
    output = tmp_path / "cancel.json"
    assert key in CURRICULUM.report([start, publication, became_idle],
                                    "human", "evaluate", output)["uncovered"]
    assert key in CURRICULUM.report([start, publication, cancelled | {"unit": 20}],
                                    "human", "evaluate", output)["uncovered"]
    assert key in CURRICULUM.report([start, publication, cancelled],
                                    "human", "evaluate", output)["proved"]
    prior_completion = {"type": "unit_spawn_effect", "cycle": 110,
                        "unit": 19, "ident": "unit-human-farm", "owner": 0}
    assert key in CURRICULUM.report([start, prior_completion, publication, cancelled],
                                    "human", "evaluate", output)["uncovered"]


def test_prepared_cancellations_require_matching_native_refund_receipts(tmp_path):
    ready = {"cycle": 128, "player": 0, "builder": 7, "builder_contained": True,
             "foundation": 19, "trainer": 3, "researcher": 6,
             "building_ident": "unit-human-farm", "trainee": "unit-peasant",
             "upgrade": "upgrade-sword1", "x": 17, "y": 19,
             "gold": 4700, "wood": 3600, "slots": "3:hall:0,6:smith:0"}
    restored = {"type": "curriculum_restore_ready", **ready, "teacher_hooks": False}
    publications = [
        {"type": "war1gus-ai.publish", "published": True, "cycle": 135,
         "sequence": 0, "actor": 19, "player": 0, "verb": "cancel-build",
         "actor_current_action": 13},
        {"type": "war1gus-ai.publish", "published": True, "cycle": 145,
         "sequence": 1, "actor": 3, "player": 0, "verb": "cancel-training",
         "actor_current_action": 10, "actor_ident": "unit-human-town-hall"},
        {"type": "war1gus-ai.publish", "published": True, "cycle": 155,
         "sequence": 2, "actor": 6, "player": 0, "verb": "cancel-research",
         "actor_current_action": 12, "actor_ident": "unit-human-blacksmith"},
    ]
    receipts = [
        {"type": "construction-cancelled", "cycle": 136, "actor": 19, "unit": 19,
         "owner": 0, "ident": "unit-human-farm", "x": 17, "y": 19,
         "refund_gold": 375, "refund_wood": 225},
        {"type": "training-cancelled", "cycle": 146, "actor": 3,
         "owner": 0, "ident": "unit-peasant", "progress": 10,
         "refund_gold": 400, "refund_wood": 0},
        {"type": "research-cancelled", "cycle": 156, "actor": 6,
         "owner": 0, "ident": "upgrade-sword1", "progress": 10,
         "refund_gold": 800, "refund_wood": 50},
    ]
    executed = [{"cycle": receipt["cycle"], "player": 0, "sequence": index,
                 "actor": receipt["actor"], "verb": publication["verb"],
                 "source": "native-replay.log", "line": index + 1}
                for index, (publication, receipt) in enumerate(zip(publications, receipts))]
    output = tmp_path / "prepared-cancels.json"
    expected = {f"human:order:cancel-{verb}" for verb in ("build", "training", "research")}

    def proved(events, snapshot=ready, batches=executed):
        return set(CURRICULUM.report(events, "human", "evaluate", output,
                                     prepared=snapshot, executed_batches=batches)["proved"]) & expected

    assert proved([restored, *publications]) == set()
    assert proved([restored, *publications, *receipts]) == expected
    assert proved([*publications, *receipts]) == set()
    assert proved([restored | {"gold": 9999}, *publications, *receipts]) == set()
    for index, bad in ((1, {"actor": 99}), (1, {"ident": "unit-footman"}),
                       (1, {"progress": 0}), (2, {"owner": 2}),
                       (2, {"ident": "upgrade-sword2"}), (2, {"progress": 0}),
                       (2, {"refund_gold": 0, "refund_wood": 0})):
        modified = receipts.copy()
        modified[index] = receipts[index] | bad
        assert expected - {f"human:order:cancel-{('build', 'training', 'research')[index]}"} >= (
            proved([restored, *publications, *modified]))
        assert f"human:order:cancel-{('build', 'training', 'research')[index]}" not in (
            proved([restored, *publications, *modified]))
    idle = {"type": "order_effect", "cycle": 146, "actor": 3,
            "before_action": 10, "after_action": 1}
    assert "human:order:cancel-training" not in proved([restored, publications[1], idle])
    assert proved([restored, *publications, *receipts], batches=[]) == set()
    assert proved([restored, *publications, *receipts],
                  batches=[executed[0], executed[1] | {"sequence": 91}, executed[2]]) == (
                      expected - {"human:order:cancel-training"})


def test_repromotion_preserves_native_cancellation_proof(tmp_path):
    ready = {"cycle": 128, "player": 0, "builder": 7, "builder_contained": True,
             "foundation": 19, "trainer": 3, "researcher": 6,
             "building_ident": "unit-human-farm", "trainee": "unit-peasant",
             "upgrade": "upgrade-sword1", "x": 17, "y": 19,
             "gold": 4700, "wood": 3600, "slots": "3:hall:0,6:smith:0"}
    events = [{"type": "curriculum_restore_ready", **ready, "teacher_hooks": False}]
    source_log = "private-user/wc1/logs/log_of_stratagus_native.log"
    batches = []
    for sequence, (verb, actor, action, ident, receipt_type, cancelled_ident) in enumerate((
        ("cancel-build", 19, 13, "unit-human-farm", "construction-cancelled",
         "unit-human-farm"),
        ("cancel-training", 3, 10, "unit-human-town-hall", "training-cancelled",
         "unit-peasant"),
        ("cancel-research", 6, 12, "unit-human-blacksmith", "research-cancelled",
         "upgrade-sword1"),
    )):
        cycle = 135 + sequence * 10
        identity = f"cancel-{sequence}"
        events.extend([
            {"type": "teacher_attempt", "accepted": True, "cycle": cycle - 5,
             "attempt_cycle": cycle - 5, "attempt_id": identity, "actor": actor,
             "verb": verb},
            {"type": "war1gus-ai.publish", "published": True, "cycle": cycle,
             "sequence": sequence, "actor": actor, "player": 0, "verb": verb,
             "actor_current_action": action, "actor_ident": ident},
            {"type": "teacher_publication", "accepted": True, "cycle": cycle,
             "attempt_cycle": cycle - 5, "attempt_id": identity,
             "demonstration_id": identity, "actor": actor, "verb": verb},
            demonstration(cycle - 5, identity, stage="actor", verb=verb, actor=actor),
            demonstration(cycle - 4, identity, stage="action", verb=verb, actor=actor),
            {"type": receipt_type, "cycle": cycle + 1, "actor": actor,
             "owner": 0, "ident": cancelled_ident, "progress": 10,
             "unit": actor, "x": 17, "y": 19,
             "refund_gold": 375, "refund_wood": 225},
        ])
        batches.append({"cycle": cycle + 1, "player": 0, "sequence": sequence,
                        "actor": actor, "verb": verb, "source": source_log,
                        "line": sequence + 1})
    original = {"schema": 1, "mode": "collect", "completed": True, "race": "human",
                "learning_contract": CURRICULUM.MANIFEST["learning_contract"],
                "events": events, "native_preparation": {"ready": ready},
                "native_execution": {"sources": [{"path": source_log,
                                                    "sha256": "a" * 64}],
                                     "batches": batches}}

    def replay(name, report):
        source = tmp_path / name / "capabilities.result.json"
        source.parent.mkdir()
        source.write_text(json.dumps(report))
        destination = tmp_path / f"{name}-replayed"
        results = CURRICULUM.repromote([source], destination)
        labels = [json.loads(line) for line in
                  (destination / name / "demonstrations.jsonl").read_text().splitlines()]
        return results[0]["promoted_records"], labels

    count, labels = replay("complete", original)
    assert count == 6
    assert [label["demonstration_id"] for label in labels] == [
        "cancel-0", "cancel-0", "cancel-1", "cancel-1", "cancel-2", "cancel-2"]
    assert [(label["stage"], label["command"]["verb"], label["command"]["actor"])
            for label in labels] == [
        (stage, verb, actor)
        for verb, actor in (("cancel-build", 19), ("cancel-training", 3),
                            ("cancel-research", 6))
        for stage in ("actor", "action")]
    wrong_batch = original | {"native_execution": {
        **original["native_execution"],
        "batches": [batches[0], batches[1] | {"sequence": 91}, batches[2]]}}
    count, labels = replay("wrong-batch", wrong_batch)
    assert count == 4
    assert all(label["demonstration_id"] != "cancel-1" for label in labels)
    for name, report in (
        ("missing", {key: value for key, value in original.items()
                     if key not in ("native_preparation", "native_execution")}),
        ("partial", {key: value for key, value in original.items()
                     if key != "native_execution"}),
        ("wrong-ready", original | {"native_preparation": {
            "ready": ready | {"trainer": 99}}}),
    ):
        source = tmp_path / name / "capabilities.result.json"
        source.parent.mkdir()
        source.write_text(json.dumps(report))
        destination = tmp_path / f"{name}-replayed"
        with pytest.raises(ValueError, match="native cancellation"):
            CURRICULUM.repromote([source], destination)
        assert not destination.exists()


def test_repromotion_preserves_prepared_owned_control_without_cancellation_context(tmp_path):
    source = tmp_path / "owned-control" / "capabilities.result.json"
    source.parent.mkdir()
    key = "human:owned-hero:unit-wounded-lothar:stop"
    events = [
        {"type": "curriculum_control_restore_ready", "cycle": 128, "key": key,
         "actor": 3, "action": 10, "teacher_hooks": False},
        {"type": "teacher_attempt", "accepted": True, "cycle": 130,
         "attempt_cycle": 130, "attempt_id": "stop", "actor": 3, "verb": "stop"},
        {"type": "war1gus-ai.publish", "published": True, "cycle": 135, "actor": 3,
         "player": 0, "verb": "stop", "actor_ident": "unit-wounded-lothar"},
        {"type": "teacher_publication", "accepted": True, "cycle": 135,
         "attempt_cycle": 130, "attempt_id": "stop", "demonstration_id": "stop",
         "actor": 3, "verb": "stop"},
        demonstration(130, "stop", stage="actor", verb="stop", actor=3),
        demonstration(131, "stop", stage="action", verb="stop", actor=3),
        {"type": "order_effect", "cycle": 136, "actor": 3,
         "before_action": 10, "after_action": 1},
    ]
    source.write_text(json.dumps({
        "schema": 1, "mode": "collect", "completed": True, "race": "human",
        "learning_contract": CURRICULUM.MANIFEST["learning_contract"],
        "events": events,
        "native_preparation": {
            "ready": {"type": "curriculum_control_preparation_ready", "cycle": 128,
                      "key": key, "actor": 3, "action": 10, "player": 0},
            "save_sha256": "b" * 64},
    }))
    destination = tmp_path / "replayed"
    result = CURRICULUM.repromote([source], destination)
    assert result[0]["promoted_records"] == 2
    corpus = destination / "owned-control" / "demonstrations.jsonl"
    labels = [json.loads(row) for row in corpus.read_text().splitlines()]
    assert [(label["stage"], label["command"]["verb"]) for label in labels] == [
        ("actor", "stop"), ("action", "stop")]


def test_native_replay_dispatch_selects_first_publication_not_queued_duplicate(tmp_path):
    ready = {"cycle": 128, "player": 0, "builder": 7, "builder_contained": True,
             "foundation": 19, "trainer": 3, "researcher": 6,
             "building_ident": "unit-human-farm", "trainee": "unit-peasant",
             "upgrade": "upgrade-sword1", "x": 17, "y": 19,
             "gold": 4700, "wood": 3600, "slots": "3:hall:0,6:smith:0"}
    restored = {"type": "curriculum_restore_ready", **ready, "teacher_hooks": False}
    first = {"type": "war1gus-ai.publish", "published": True, "cycle": 140,
             "sequence": 7, "actor": 3, "player": 0, "verb": "cancel-training",
             "actor_current_action": 10, "actor_ident": "unit-human-town-hall"}
    duplicate = first | {"cycle": 150, "sequence": 8}
    receipt = {"type": "training-cancelled", "cycle": 151, "actor": 3,
               "owner": 0, "ident": "unit-peasant", "progress": 33,
               "refund_gold": 350, "refund_wood": 0}
    replay = tmp_path / "private-user" / "wc1" / "logs"
    replay.mkdir(parents=True)
    source = replay / "log_of_stratagus_native.log"
    source.write_text(
        'Log( { GameCycle = 151, AiBatch = { Player = 0, Sequence = 7, '
        'Commands = { { Verb = "cancel-training", Actor = 3, X = 0, Y = 0, '
        'Target = 0 }, } }, Action = "ai-command-batch", Flush = 0 } )\n')
    batches, provenance = CURRICULUM.native_executed_batches(replay.parents[2], ready)
    assert batches == [{"cycle": 151, "player": 0, "sequence": 7, "verb": "cancel-training",
                        "actor": 3, "source": str(source), "line": 1}]
    assert provenance == [{"path": str(source), "sha256": CURRICULUM.checkpoint_digest(source)}]
    events = [restored, first, duplicate, receipt]
    key = "human:order:cancel-training"
    assert key in CURRICULUM.report(events, "human", "evaluate", tmp_path / "proof.json",
                                    prepared=ready, executed_batches=batches,
                                    publication_event=first)["proved"]
    assert key not in CURRICULUM.report(events, "human", "evaluate", None,
                                        prepared=ready, executed_batches=batches,
                                        publication_event=duplicate)["proved"]
    attempt1 = {"type": "teacher_attempt", "accepted": True, "cycle": 135,
                "attempt_cycle": 135, "attempt_id": "first", "actor": 3,
                "verb": "cancel-training"}
    attempt2 = attempt1 | {"cycle": 145, "attempt_cycle": 145, "attempt_id": "duplicate"}
    teacher1 = {"type": "teacher_publication", "accepted": True, "cycle": 140,
                "attempt_cycle": 135, "attempt_id": "first", "demonstration_id": "first",
                "actor": 3, "verb": "cancel-training"}
    teacher2 = teacher1 | {"cycle": 150, "attempt_cycle": 145,
                           "attempt_id": "duplicate", "demonstration_id": "duplicate"}
    timeline = [restored, attempt1, first, teacher1, demonstration(135, "first"),
                attempt2, duplicate, teacher2, demonstration(145, "duplicate"), receipt]
    corpus = tmp_path / "demonstrations.jsonl"
    assert CURRICULUM.promote_corpus(timeline, corpus, "human", prepared=ready,
                                     executed_batches=batches) == 1
    assert [json.loads(line)["demonstration_id"] for line in corpus.read_text().splitlines()] == [
        "first"]




def test_native_save_audit_requires_paid_progress_and_contained_builder(tmp_path):
    ready = {"cycle": 128, "player": 0, "builder": 7, "foundation": 19,
             "trainer": 3, "researcher": 6, "building_ident": "unit-human-farm",
             "trainee": "unit-peasant", "upgrade": "upgrade-sword1",
             "x": 17, "y": 19, "gold": 4700, "wood": 3600, "live_server": False}
    prepared = {"trainer": "unit-human-town-hall", "trainee": "unit-peasant",
                "researcher": "unit-human-blacksmith"}
    save = tmp_path / "cancel-ready.sav.gz"
    content = '''local oldCreateUnit = CreateUnit
GameCycle = 128
DefineAllow("upgrade-sword1", "AAAAAAAA")
Player(0, "name", "Native (human) player", "ai-name", "war1gus-ai",
 "resources", {"gold", 4700, "wood", 3600},
 "timers", {15})
Unit(7, {"type", "unit-peasant", "player", 0, "removed",
 "orders", {{"action-build"}}})
Unit(19, {"type", "unit-human-farm", "player", 0, "tile", {17, 19},
 "units-contained", {"U0007"},
 "orders", {{"action-built", "worker", "U0007", "progress", 18, "frame", 1}}})
Unit(3, {"type", "unit-human-town-hall", "player", 0,
 "orders", {{"action-train", "type", "unit-peasant", "ticks", 12}}})
Unit(6, {"type", "unit-human-blacksmith", "player", 0,
 "orders", {{"action-research", "upgrade", "upgrade-sword1"}}})
'''
    with gzip.open(save, "wt") as stream:
        stream.write(content)
    audit = CURRICULUM.saved_job_audit(save, ready, prepared)
    assert (audit["foundation_progress"], audit["training_ticks"],
            audit["research_timer"], audit["contained_slots"]) == (18, 12, 15, [7])
    for damaged in (content.replace('"progress", 18', '"progress", 0'),
                    content.replace('"ticks", 12', '"ticks", 0'),
                    content.replace('"timers", {15}', '"timers", {0}'),
                    content.replace('"units-contained", {"U0007"}', ''),
                    content.replace('"worker", "U0007"', '"worker", "U0008"'),
                    content.replace('"resources", {"gold", 4700', '"resources", {"gold", 4701')):
        with gzip.open(save, "wt") as stream:
            stream.write(damaged)
        try:
            CURRICULUM.saved_job_audit(save, ready, prepared)
        except ValueError:
            pass
        else:
            raise AssertionError("tampered native save progress/containment/balance was accepted")


def test_long_research_proves_original_job_not_cancelled_reissue(tmp_path):
    key = "human:research:upgrade-sword1"
    first = {"type": "war1gus-ai.publish", "published": True, "cycle": 128,
             "actor": 9, "player": 0, "verb": "research", "argument_value": "upgrade-sword1",
             "actor_current_action": 1}
    entered = {"type": "order_effect", "cycle": 130, "actor": 9,
               "before_action": 1, "after_action": 12}
    exited = {"type": "order_effect", "cycle": 8920, "actor": 9,
              "before_action": 12, "after_action": 1}
    finished = {"type": "capability_effect", "key": key, "cycle": 9000,
                "before": "A", "after": "R"}
    stat = {"type": "research_stat_effect", "key": key, "cycle": 9000,
            "actor": 7, "field": "PiercingDamage", "before": 2, "after": 3}
    unit = {"type": "unit_effect", "cycle": 9000, "target": 7, "owner": 0,
            "field": "PiercingDamage", "before": 2, "after": 3}
    output = tmp_path / "long-research.json"
    events = [first, entered, exited, finished, stat, unit]
    assert key in CURRICULUM.report(events, "human", "evaluate", output)["proved"]
    next_tier = first | {"cycle": 9000, "argument_value": "upgrade-sword2"}
    assert key in CURRICULUM.report([first, entered, exited, stat, unit,
                                     finished, next_tier],
                                    "human", "evaluate", output)["proved"]
    same_cycle_reissue = first | {"cycle": 9000}
    assert key not in CURRICULUM.report([first, entered, exited, same_cycle_reissue,
                                         stat, unit, finished], "human", "collect", None,
                                        publication_cycle=128)["proved"]
    assert key in CURRICULUM.report([first, finished, stat, unit],
                                    "human", "evaluate", output)["uncovered"]
    cancelled = exited | {"cycle": 4000}
    assert key in CURRICULUM.report([first, entered, cancelled, finished, stat, unit],
                                    "human", "evaluate", output)["uncovered"]
    same_cycle_cancel = exited | {"cycle": 130}
    assert key in CURRICULUM.report([first, entered, same_cycle_cancel, finished, stat, unit],
                                    "human", "evaluate", output)["uncovered"]
    second = first | {"cycle": 4992}
    resumed = entered | {"cycle": 4994}
    events = [first, entered, cancelled, second, resumed, exited, finished, stat, unit]
    assert key not in CURRICULUM.report(events, "human", "collect", None,
                                         publication_cycle=128)["proved"]
    assert key in CURRICULUM.report(events, "human", "collect", None,
                                    publication_cycle=4992)["proved"]
    first_attempt = {"type": "teacher_attempt", "cycle": 115, "attempt_cycle": 115,
                     "attempt_id": "research-1", "accepted": True, "actor": 9, "verb": "research"}
    second_attempt = first_attempt | {"cycle": 4976, "attempt_cycle": 4976,
                                      "attempt_id": "research-2"}
    first_receipt = {"type": "teacher_publication", "cycle": 128, "attempt_cycle": 115,
                     "attempt_id": "research-1", "demonstration_id": "research-1",
                     "accepted": True, "actor": 9, "verb": "research"}
    second_receipt = first_receipt | {"cycle": 4992, "attempt_cycle": 4976,
                                     "attempt_id": "research-2",
                                     "demonstration_id": "research-2"}
    wait = {"type": "teacher_wait", "cycle": 6000, "attempt_cycle": 4976,
            "publication_cycle": 4992, "attempt_id": "research-2",
            "demonstration_id": "wait-2", "actor": 9, "accepted": True}
    changed = {"type": "command_effect", "cycle": 9000, "attempt_cycle": 4976,
               "publication_cycle": 4992, "attempt_id": "research-2",
               "actor": 9, "key": key}
    staged = [first_attempt, first, first_receipt, entered, cancelled,
              second_attempt, second, second_receipt, resumed, wait, exited,
              finished, stat, unit, changed, demonstration(115, "research-1"),
              demonstration(4976, "research-2"), demonstration(6000, "wait-2", 0)]
    corpus = tmp_path / "research.jsonl"
    assert CURRICULUM.promote_corpus(staged, corpus, "human") == 2
    assert [json.loads(line)["cycle"] for line in corpus.read_text().splitlines()] == [4976, 6000]

def _model_research_job_events():
    key = "human:research:upgrade-human-CatapultAmmo1"
    first = {"type": "war1gus-ai.publish", "published": True, "cycle": 62,
             "sequence": 12, "actor": 6, "actor_ident": "unit-human-blacksmith",
             "player": 0, "verb": "research", "argument_value": "upgrade-human-CatapultAmmo1",
             "actor_current_action": 1}
    start = {"type": "order_effect", "cycle": 65, "actor": 6,
             "before_action": 1, "after_action": 12}
    exit_job = {"type": "order_effect", "cycle": 4260, "actor": 6,
                "before_action": 12, "after_action": 1}
    next_job = first | {"cycle": 4267, "sequence": 853,
                        "argument_value": "upgrade-human-LightArmor1"}
    next_start = start | {"cycle": 4270}
    allow = {"type": "capability_effect", "key": key, "cycle": 4352,
             "before": "A", "after": "R"}
    stat = {"type": "research_stat_effect", "key": key, "cycle": 4352,
            "actor": 13, "field": "PiercingDamage", "before": 0, "after": 20}
    witness = {"type": "unit_effect", "cycle": 4352, "target": 13, "owner": 0,
               "field": "PiercingDamage", "before": 0, "after": 20}
    return key, [first, start, exit_job, next_job, next_start, witness, stat, allow]


def test_finished_model_research_survives_different_job_before_periodic_snapshot(tmp_path):
    key, events = _model_research_job_events()
    first, start, exit_job, next_job, next_start, witness, stat, allow = events
    output = tmp_path / "completed-model-research.json"

    def proved(observed):
        return key in CURRICULUM.report(observed, "human", "evaluate", output)["proved"]

    assert proved(events)
    # Collection must still require the teacher's exact completion receipt;
    # a successor-before-poll evaluation inference cannot promote a label.
    assert key not in CURRICULUM.report(events, "human", "collect", output)["proved"]
    wrong_receipt = {"type": "command_effect", "cycle": 4261, "key": key,
                     "actor": 6, "publication_cycle": 4267,
                     "before": "A", "after": "R"}
    assert key not in CURRICULUM.report(
        [*events[:3], wrong_receipt, *events[3:]],
        "human", "collect", output)["proved"]
    # Cancelling the successor after the original 12 -> 1 exit cannot undo
    # research already completed by the original model-selected job.
    cancel_successor = first | {"cycle": 4300, "verb": "cancel-research",
                                "argument_value": None}
    assert proved([*events[:5], cancel_successor, *events[5:]])
    assert not proved([first, start, next_job | {"cycle": 4200},
                       exit_job, next_start, witness, stat, allow])
    assert not proved([first, start, cancel_successor | {"cycle": 4200},
                       exit_job, next_job, next_start, witness, stat, allow])
    assert not proved([*events[:2], {"type": "unit_birth", "cycle": 4240,
                                    "slot": 6, "ident": "unit-human-blacksmith", "owner": 1},
                       *events[2:]])
    assert not proved([*events[:2], {"type": "unit_effect", "cycle": 4240,
                                    "target": 6, "field": "Ident",
                                    "before": "unit-human-blacksmith",
                                    "after": "unit-human-barracks"}, *events[2:]])
    assert not proved([*events[:-1], allow | {"before": "R"}])
    assert not proved([*events[:4], first | {"cycle": 4290, "actor": 7},
                       *events[4:]])
    late = lambda event: event | {"cycle": 4400}
    assert not proved([*events[:5], late(witness), late(stat), late(allow)])

def test_evaluate_research_rejects_overlapping_same_upgrade_producers(tmp_path):
    key, events = _model_research_job_events()
    first, start, exit_job, next_job, next_start, witness, stat, allow = events
    prior = first | {"cycle": 50, "sequence": 10, "actor": 7}
    prior_start = start | {"cycle": 53, "actor": 7}
    prior_exit = exit_job | {"cycle": 4259, "actor": 7}
    prior_next = next_job | {"cycle": 4264, "actor": 7}
    competing = [prior, prior_start, first, start, prior_exit, exit_job,
                 prior_next, next_job, next_start, witness, stat, allow]
    output = tmp_path / "overlapping-research.json"
    assert key not in CURRICULUM.report(
        competing, "human", "evaluate", output)["proved"]
    # A queued earlier same-upgrade publication with no observed job entry
    # cannot be assumed to have disappeared before the later one starts.
    queued = [prior, *events]
    assert key not in CURRICULUM.report(
        queued, "human", "evaluate", output)["proved"]


def test_evaluate_research_ignores_rejected_cancel_attempt(tmp_path):
    key, events = _model_research_job_events()
    first = events[0]
    rejected = first | {"cycle": 4200, "verb": "cancel-research",
                        "argument_value": None, "published": False}
    output = tmp_path / "rejected-research-cancel.json"
    assert key in CURRICULUM.report(
        [*events[:2], rejected, *events[2:]],
        "human", "evaluate", output)["proved"]


def test_evaluate_research_allows_retry_after_native_cancellation(tmp_path):
    key, events = _model_research_job_events()
    first, start = events[:2]
    prior = first | {"cycle": 30, "sequence": 6, "actor": 7}
    prior_start = start | {"cycle": 33, "actor": 7}
    cancel = prior | {"cycle": 50, "verb": "cancel-research",
                      "argument_value": None}
    receipt = {"type": "research-cancelled", "cycle": 52, "actor": 7,
               "owner": 0, "ident": "upgrade-human-CatapultAmmo1"}
    prior_exit = {"type": "order_effect", "cycle": 53, "actor": 7,
                  "before_action": 12, "after_action": 1}
    output = tmp_path / "cancelled-research-retry.json"
    assert key in CURRICULUM.report(
        [prior, prior_start, cancel, receipt, prior_exit, *events],
        "human", "evaluate", output)["proved"]
    # The receipt lacks a decision sequence: without the prior native
    # research entry it cannot identify that earlier publication.
    assert key not in CURRICULUM.report(
        [prior, cancel, receipt, prior_exit, *events],
        "human", "evaluate", output)["proved"]
    reused_slot = {"type": "unit_birth", "cycle": 51, "slot": 7,
                   "owner": 0, "ident": "unit-human-blacksmith"}
    assert key not in CURRICULUM.report(
        [prior, prior_start, cancel, reused_slot, receipt, prior_exit, *events],
        "human", "evaluate", output)["proved"]


def test_early_native_research_completion_survives_next_tier_before_periodic_poll(tmp_path):
    key = "human:research:upgrade-sword1"
    attempt = {"type": "teacher_attempt", "accepted": True, "cycle": 120,
               "attempt_cycle": 120, "attempt_id": "sword1", "actor": 9, "verb": "research"}
    publish = {"type": "war1gus-ai.publish", "published": True, "cycle": 128,
               "actor": 9, "player": 0, "verb": "research", "argument_value": "upgrade-sword1",
               "actor_current_action": 1}
    receipt = {"type": "teacher_publication", "accepted": True, "cycle": 128,
               "attempt_cycle": 120, "attempt_id": "sword1", "demonstration_id": "sword1",
               "actor": 9, "verb": "research"}
    entry = {"type": "order_effect", "cycle": 130, "actor": 9,
             "before_action": 1, "after_action": 12}
    exit_job = entry | {"cycle": 7258, "before_action": 12, "after_action": 1}
    completed = {"type": "command_effect", "cycle": 7260,
                 "publication_cycle": 128, "attempt_id": "sword1", "actor": 9,
                 "key": key, "before": "A", "after": "R"}
    next_tier = publish | {"cycle": 7265, "argument_value": "upgrade-sword2"}
    stat = {"type": "research_stat_effect", "key": key, "cycle": 7296,
            "actor": 11, "field": "PiercingDamage", "before": 1, "after": 2}
    witness = {"type": "unit_effect", "cycle": 7296, "target": 11, "owner": 0,
               "field": "PiercingDamage", "before": 1, "after": 2}
    allow = {"type": "capability_effect", "key": key, "cycle": 7296,
             "before": "A", "after": "R"}
    events = [attempt, publish, receipt, entry, exit_job, completed,
              next_tier, stat, witness, allow, demonstration(120, "sword1")]
    output = tmp_path / "research.json"
    assert key in CURRICULUM.report(events, "human", "collect", output)["proved"]
    assert CURRICULUM.promote_corpus(events, tmp_path / "corpus.jsonl", "human") == 1
    assert key not in CURRICULUM.report(
        [*events[:5], completed | {"publication_cycle": 7265}, *events[6:]],
        "human", "collect", output)["proved"]
    assert key not in CURRICULUM.report(
        [*events[:5], completed | {"before": "R"}, *events[6:]],
        "human", "collect", output)["proved"]
    assert key not in CURRICULUM.report(
        [*events[:5], completed, next_tier, stat, allow], "human",
        "collect", output)["proved"]


def test_repromotion_rejects_incomplete_and_preserves_source(tmp_path):
    source = tmp_path / "original" / "capabilities.result.json"
    source.parent.mkdir()
    report = {"schema": 1, "mode": "collect", "completed": False, "race": "human",
              "learning_contract": CURRICULUM.MANIFEST["learning_contract"], "events": []}
    source.write_text(json.dumps(report))
    destination = tmp_path / "recovered"
    try:
        CURRICULUM.repromote([source], destination)
    except ValueError:
        pass
    else:
        raise AssertionError("incomplete engine run must not be re-promoted")
    report["completed"] = True
    report["learning_contract"] = {**CURRICULUM.MANIFEST["learning_contract"],
                                   "state_protocol": 4, "candidate_words": 12}
    source.write_text(json.dumps(report))
    try:
        CURRICULUM.repromote([source], destination)
    except ValueError:
        pass
    else:
        raise AssertionError("old root reports cannot invent protocol-5 offered verbs")
    assert not destination.exists()
    report["learning_contract"] = CURRICULUM.MANIFEST["learning_contract"]
    source.write_text(json.dumps(report))
    original_sha = CURRICULUM.checkpoint_digest(source)
    result = CURRICULUM.repromote([source], destination)
    assert result[0]["source_sha256"] == original_sha
    assert CURRICULUM.checkpoint_digest(source) == original_sha
    assert (destination / "original" / "demonstrations.jsonl").read_text() == ""


def test_spell_research_requires_native_unchanged_preconditions_unlock(tmp_path):
    key = "human:research:upgrade-healing"
    publication = {"type": "war1gus-ai.publish", "published": True, "cycle": 128,
                   "actor": 9, "player": 0, "verb": "research",
                   "argument_value": "upgrade-healing", "actor_current_action": 1}
    entered = {"type": "order_effect", "cycle": 129, "actor": 9,
               "before_action": 1, "after_action": 12}
    completed = {"type": "capability_effect", "cycle": 9000, "key": key,
                 "before": "A", "after": "R"}
    snapshot = "actor:7:unit-cleric:mana100:hp40;target:17:unit-footman:hp45:x14:y21"
    unlock = {"type": "research_spell_availability_effect", "cycle": 9000,
              "baseline_cycle": 1, "mode": "evaluate",
              "key": key, "upgrade": "upgrade-healing",
              "spell": "spell-healing", "player": 0, "actor": 7,
              "actor_ident": "unit-cleric", "verb": "cast-unit", "target": 17,
              "before": False, "after": True, "target_kind": "wounded-ally",
              "allow_before": "A", "allow_after": "R", "mana_before": 100,
              "mana_after": 100, "hp_before": 40, "hp_after": 40,
              "target_hp_before": 45, "target_hp_after": 45,
              "spell_executions_before": 0, "spell_executions_after": 0,
              "diagnostic_drops_before": 0, "diagnostic_drops_after": 0,
              "precondition_same": True, "precondition_before": snapshot,
              "precondition_after": snapshot}
    output = tmp_path / "spell-research.json"
    events = [publication, entered, completed]
    assert key in CURRICULUM.report(events, "human", "evaluate", output)["uncovered"]
    assert key in CURRICULUM.report([*events, unlock],
                                    "human", "evaluate", output)["proved"]
    assert key in CURRICULUM.report([*events, unlock | {"mode": "collect"}],
                                    "human", "collect", output)["proved"]
    assert key in CURRICULUM.report([*events, unlock],
                                    "human", "collect", output)["uncovered"]
    for alteration in ({"before": True}, {"after": False}, {"player": 1},
                       {"actor_ident": "unit-conjurer"}, {"attempt_cycle": 256},
                       {"baseline_cycle": 256}, {"mode": "collect"},
                       {"target_kind": "owned-unit"}, {"allow_after": "A"},
                       {"mana_after": 99}, {"spell_executions_after": 1},
                       {"precondition_after": "actor:7:changed-health"},
                       {"precondition_same": False}):
        assert key in CURRICULUM.report([*events, unlock | alteration],
                                        "human", "evaluate", output)["uncovered"]


def test_long_build_and_train_require_original_native_job(tmp_path):
    output = tmp_path / "production.json"
    build = {"type": "war1gus-ai.publish", "published": True, "cycle": 128,
             "actor": 3, "player": 0, "verb": "build-at", "argument_type": "unit-human-farm",
             "argument_x": 17, "argument_y": 19}
    working = {"type": "order_effect", "cycle": 129, "actor": 3,
               "before_action": 1, "after_action": 17}
    start = {"type": "construction_start_effect", "cycle": 130, "actor": 3,
             "unit": 70, "ident": "unit-human-farm", "x": 17, "y": 19}
    built = {"type": "unit_spawn_effect", "cycle": 9000, "actor": 3,
             "unit": 70, "ident": "unit-human-farm", "owner": 0, "x": 17, "y": 19}
    key = "human:build-at:unit-human-farm"
    assert key in CURRICULUM.report([build, working, start, built],
                                    "human", "evaluate", output)["proved"]
    assert key in CURRICULUM.report([build, working, start | {"unit": 71}, built],
                                    "human", "evaluate", output)["uncovered"]
    reissued = build | {"cycle": 4096}
    assert key not in CURRICULUM.report([build, working, start, reissued, built],
                                         "human", "collect", None, publication_cycle=128)["proved"]

    train = {"type": "war1gus-ai.publish", "published": True, "cycle": 128,
             "actor": 9, "player": 0, "verb": "train", "argument_value": "unit-peasant",
             "actor_current_action": 1}
    entered = {"type": "order_effect", "cycle": 130, "actor": 9,
               "before_action": 1, "after_action": 10}
    newborn = {"type": "unit_spawn_effect", "cycle": 9000, "actor": 9,
               "unit": 80, "ident": "unit-peasant", "owner": 0}
    key = "human:train:unit-peasant"
    assert key in CURRICULUM.report([train, entered, newborn],
                                    "human", "evaluate", output)["proved"]
    interrupted = entered | {"cycle": 4000, "before_action": 10, "after_action": 1}
    assert key in CURRICULUM.report([train, entered, interrupted, newborn],
                                    "human", "evaluate", output)["uncovered"]


def test_procedural_openings_offer_distinct_resources_at_both_map_sizes(tmp_path):
    for size in (64, 128):
        for scenario in ("economy", "opening"):
            for seed in (4201, 4202):
                directory = tmp_path / f"{size}-{scenario}-{seed}"
                directory.mkdir()
                config = dict(CURRICULUM.MANIFEST["normal_races"]["human"], size=size,
                              race="human", scenario=scenario, player=0, enemy=2,
                              initialGold=2000, initialWood=1000, simulationSeed=seed)
                CURRICULUM.generated_map(directory, config, seed)
                map_script = (directory / "curriculum.sms").read_text()
                assert f'PresentMap("War1gus curriculum", 4, {size}, {size}, 1)' in (
                    directory / "curriculum.smp").read_text()
                assert 'SetPlayerData(p, "Resources", "gold", 2000)' in map_script
                assert 'SetPlayerData(p, "Resources", "wood", 1000)' in map_script
                assert '"native_mode":"InitSyncRand-fixed"' in map_script
                assert f'"native_init_seed":{CURRICULUM.NATIVE_INIT_SEED}' in map_script
                assert 'SavedGameInfo(' not in map_script
                mines = [tuple(map(int, match)) for match in re.findall(
                    r'(?:mine|farMine)=CreateUnit\("unit-gold-mine",15,\{(\d+),(\d+)\}\)',
                    map_script)]
                woods = [tuple(map(int, match)) for match in re.findall(
                    r'for x=(\d+),(\d+) do\s+for y=(\d+),(\d+) do', map_script)]
                assert len(mines) == len(woods) == 2
                assert max(abs(a - b) for a, b in zip(*mines)) >= 10
                assert all(0 <= coordinate < size for mine in mines for coordinate in mine)
                assert all(0 <= coordinate < size for patch in woods for coordinate in patch)


def test_diverse_economy_keeps_real_resource_choices_and_four_corner_context(tmp_path):
    mine_orders = set()
    mine_counts = set()
    for size in (64, 128):
        for race in ("human", "orc"):
            opposite = "orc" if race == "human" else "human"
            for seed in range(4260, 4276):
                seat = (seed - 4260) // 4
                directory = tmp_path / f"diverse-{size}-{race}-{seed}"
                directory.mkdir()
                config = dict(CURRICULUM.MANIFEST["normal_races"][race],
                              size=size, race=race, scenario="economy-diverse",
                              player=seat, enemy=(seat + 2) % 4,
                              initialGold=2000, initialWood=1000,
                              startingWorkers=5, simulationSeed=seed)
                CURRICULUM.generated_map(directory, config, seed)
                script = (directory / "curriculum.sms").read_text()
                halls = [(ident, int(owner), int(x), int(y)) for ident, owner, x, y in
                         re.findall(r'CreateUnit\("(unit-(?:human|orc)-town-hall)",(\d+),'
                                    r'\{(\d+),(\d+)\}\)', script)]
                assert len(halls) == 4
                assert {owner for _, owner, _, _ in halls} == set(range(4))
                assert all(ident == f"unit-{race if owner == seat else opposite}-town-hall"
                           for ident, owner, _, _ in halls)
                assert len({(x, y) for _, _, x, y in halls}) == 4
                _, _, bx, by = next(hall for hall in halls if hall[1] == seat)
                sx = 1 if bx < size // 2 else -1
                sy = 1 if by < size // 2 else -1
                mines = [(int(x), int(y)) for x, y in re.findall(
                    r'local mine\d+=CreateUnit\("unit-gold-mine",15,\{(\d+),(\d+)\}\)',
                    script)]
                woods = [(int(x0) + 1, int(y0) + 1) for x0, x1, y0, y1 in
                         re.findall(r'for x=(\d+),(\d+) do for y=(\d+),(\d+) do '
                                    r'SetTile\(112,x,y,255\)', script)
                         if int(x1) == int(x0) + 2 and int(y1) == int(y0) + 2]
                assert 12 <= len(mines) <= 16
                assert len(mines) == len(set(mines))
                assert len(woods) >= 3
                mine_counts.add(len(mines))
                near = (bx + sx * 5, by + sy * 5)
                assert near in mines
                assert (bx + sx * 8, by + sy * 12) in mines
                assert (bx + sx * 9, by + sy * 5) in woods
                assert (bx - sx * 5, by + sy * 12) in woods
                mine_orders.add(mines.index(near))
                assert any(abs(x - bx) + abs(y - by) >= size // 2
                           for x, y in mines)
                assert all(0 <= x < size - 2 and 0 <= y < size - 2
                           for x, y in mines)
                assert all(1 <= x < size - 1 and 1 <= y < size - 1
                           for x, y in woods)
                assert all(not (mx <= wx + 1 and wx - 1 <= mx + 2 and
                                my <= wy + 1 and wy - 1 <= my + 2)
                           for mx, my in mines for wx, wy in woods)
                forest_tiles = {(x + dx, y + dy) for x, y in woods
                                for dx in (-1, 0, 1) for dy in (-1, 0, 1)}
                assert all((hx + dx, hy + dy) not in forest_tiles
                           for _, _, hx, hy in halls
                           for dx in range(4) for dy in range(4))
                assert all((hx + (1 if hx < size // 2 else -1) * (i if i <= 3 else i - 3),
                            hy + (1 if hy < size // 2 else -1) * (5 if i <= 3 else 4))
                           not in forest_tiles
                           for _, owner, hx, hy in halls if owner != seat
                           for i in range(1, 6))
                assert all((bx + sx * (i if i <= 3 else i - 3),
                            by + sy * (5 if i <= 3 else 4)) not in forest_tiles
                           for i in range(1, 6))
                assert '"type":"curriculum_initial_context"' in script
                assert 'GetPlayerData(p,"Resources","gold")' in script
                assert 'GetUnits(\'any\')' in script
                assert f'if p ~= {seat} then' in script
    assert len(mine_orders) >= 3
    assert len(mine_counts) >= 3


def test_passive_opponents_rejected_before_launch_outside_collect_match(
        tmp_path, monkeypatch, capsys):
    for mode, scenario in (("evaluate", "match"), ("collect", "economy"),
                           ("repromote", "match"), ("combine", "match")):
        output = tmp_path / f"{mode}-{scenario}"
        monkeypatch.setattr(sys, "argv", ["curriculum.py", mode, "--scenario", scenario,
                                         "--opponent-ai", "passive", "--output", str(output)])
        with pytest.raises(SystemExit) as error:
            CURRICULUM.main()
        assert error.value.code == 2
        assert "passive requires collect --scenario match" in capsys.readouterr().err
        assert not output.exists()


def test_match_receipts_are_observed_not_inferred_from_publications(tmp_path):
    initial = {"scenario": "match", "units": [],
               "players": [{"player": 0}, {"player": 1}, {"player": 2}, {"player": 3}]}
    events = [{"type": "teacher_publication", "verb": "train", "accepted": True,
               "actor": 9, "cycle": 128},
              {"type": "curriculum_end", "cycle": 300, "outcome": "timeout"}]
    result = CURRICULUM.report(events, "human", "collect", tmp_path / "match.json",
                               expected_player=0, initial_context=initial)
    assert result["match_play"]["terminal_receipts"] == [
        {"cycle": 300, "outcome": "timeout"}]
    assert result["match_play"]["frontline_spawns"] == 0
    assert result["match_play"]["owned_combat_damage"] == 0
    assert result["match_play"]["end_stats"] == []
    events.extend(({"type": "unit_spawn_effect", "owner": 0, "unit": 12,
                    "ident": "unit-footman"},
                   {"type": "execution_damage", "actor": 12, "amount": 7}))
    result = CURRICULUM.report(events, "human", "collect", tmp_path / "match.json",
                               expected_player=0, initial_context=initial)
    assert result["match_play"]["frontline_spawns"] == 1
    assert result["match_play"]["owned_combat_damage"] == 7
    events.extend(({"type": "unit_spawn_effect", "owner": 1, "unit": 12,
                    "ident": "unit-grunt"},
                   {"type": "execution_damage", "actor": 12, "amount": 9}))
    result = CURRICULUM.report(events, "human", "collect", tmp_path / "match.json",
                               expected_player=0, initial_context=initial)
    assert result["match_play"]["owned_combat_damage"] == 7


def test_match_starting_roster_requires_native_four_force_workers_and_roads():
    players = [{"player": seat, "race": "human" if seat % 2 else "orc",
                "active_units": 6} for seat in range(4)]
    units = [
        {"owner": seat, "ident": "unit-" + player["race"] + "-town-hall",
         "active": True}
        for seat, player in enumerate(players)
    ]
    units.extend({"owner": seat,
                  "ident": "unit-peasant" if player["race"] == "human" else "unit-peon",
                  "active": True}
                 for seat, player in enumerate(players) for _ in range(5))
    units.append({"owner": 15, "ident": "unit-gold-mine", "active": True})
    context = {"scenario": "match", "players": players, "units": units}

    empty_roads = CURRICULUM.match_starting_roster(context, 5, 0)
    assert empty_roads["valid"] is True
    assert empty_roads["requested_workers_per_force"] == 5
    assert empty_roads["requested_neutral_roads_per_force"] == 0
    assert empty_roads["observed_neutral_roads"] == []
    assert all(force["observed_halls"] == 1 and force["observed_workers"] == 5
               and force["observed_other_units"] == 0 for force in empty_roads["forces"])
    assert CURRICULUM.match_starting_roster(context, 5, 1)["valid"] is False

    roads = [{"owner": 15, "ident": "unit-road", "active": True,
              "x": 12 + seat * 10, "y": 15 + seat * 10} for seat in range(4)]
    with_roads = {**context, "units": units + roads}
    assert CURRICULUM.match_starting_roster(with_roads, 5, 1)["valid"] is True
    assert len(CURRICULUM.match_starting_roster(with_roads, 5, 1)
               ["observed_neutral_roads"]) == 4
    assert CURRICULUM.match_starting_roster(with_roads, 5, 0)["valid"] is False
    assert CURRICULUM.match_starting_roster({**context, "units": units + roads[:-1]},
                                            5, 1)["valid"] is False
    assert CURRICULUM.match_starting_roster(
        {**context, "units": units + [{**roads[0], "owner": 1}]}, 5, 0)["valid"] is False
    assert CURRICULUM.match_starting_roster(
        {**context, "units": units[:-2]}, 5, 0)["valid"] is False
    assert CURRICULUM.match_starting_roster(
        {**context, "units": units + [{"owner": 0, "ident": "unit-grunt",
                                      "active": True}]}, 5, 0)["valid"] is False


def test_technology_starts_with_live_stat_witnesses_and_locked_upgrades(tmp_path):
    for race, seed in (("human", 4211), ("orc", 4212)):
        roster = CURRICULUM.MANIFEST["normal_races"][race]
        directory = tmp_path / race
        directory.mkdir()
        config = dict(roster, race=race, scenario="technology", size=64, player=0,
                      enemy=2, initialGold=50000, initialWood=50000,
                      simulationSeed=seed)
        CURRICULUM.generated_map(directory, config, seed)
        script = (directory / "curriculum.sms").read_text()
        assert 'SetPlayerData(0,"Allow",' not in script
        opposite = "orc" if race == "human" else "human"
        enemy_hall = re.search(r'CreateUnit\("unit-' + opposite +
                               r'-town-hall",2,\{(\d+),(\d+)\}\)', script)
        assert enemy_hall is not None
        enemy_x, enemy_y = map(int, enemy_hall.groups())
        for ident in roster["train"]:
            if ident == roster["worker"]:
                continue
            witness = re.search(r'CreateUnit\("' + re.escape(ident) +
                                r'",0,\{(\d+),(\d+)\}\)', script)
            assert witness is not None, ident
            x, y = map(int, witness.groups())
            assert 0 <= x < 64 and 0 <= y < 64
            assert max(abs(x - enemy_x), abs(y - enemy_y)) >= 12


def test_magic_fixture_has_genuine_corpses_and_adjacent_hail_targets(tmp_path):
    for race, seed in (("human", 4211), ("orc", 4212)):
        directory = tmp_path / race
        directory.mkdir()
        config = dict(CURRICULUM.MANIFEST["normal_races"][race], race=race,
                      scenario="magic", size=64, player=0, enemy=2,
                      initialGold=12000, initialWood=10000, simulationSeed=seed)
        CURRICULUM.generated_map(directory, config, seed)
        script = (directory / "curriculum.sms").read_text()
        frontliner = "unit-footman" if race == "human" else "unit-grunt"
        hostile = "unit-raider" if race == "human" else "unit-knight"
        front = [tuple(map(int, pair)) for pair in re.findall(
            r'CreateUnit\("' + frontliner + r'",0,\{(\d+),(\d+)\}\)', script)]
        enemy = [tuple(map(int, pair)) for pair in re.findall(
            r'CreateUnit\("' + hostile + r'",2,\{(\d+),(\d+)\}\)', script)]
        assert front and enemy
        assert any(max(abs(a - b) for a, b in zip(ally, hostile_unit)) == 1
                   for ally in front for hostile_unit in enemy)
        if race == "orc":
            assert 'local dying=CreateUnit("unit-footman",2,' in script
            assert 'DamageUnit(-1,dying,9999)' in script
            assert 'CreateUnit("unit-necrolyte",0,' in script
        else:
            assert 'DamageUnit(-1,dying,9999)' not in script


def test_follow_requires_native_order_and_both_units_moving(tmp_path):
    key = "human:order:follow"
    publication = {"type": "war1gus-ai.publish", "published": True,
                   "cycle": 100, "verb": "follow", "actor": 7, "argument_target": 8}
    order = {"type": "order_effect", "cycle": 101, "actor": 7,
             "before_action": 1, "after_action": 3}
    leader = {"type": "actor_effect", "cycle": 103, "actor": 8,
              "before_x": 20, "before_y": 20, "after_x": 21, "after_y": 20}
    follower = {"type": "actor_effect", "cycle": 104, "actor": 7,
                "before_x": 10, "before_y": 20, "after_x": 11, "after_y": 20,
                "after_action": 3}
    def proved(events):
        return key in CURRICULUM.report(events, "human", "evaluate",
                                        tmp_path / "follow.json")["proved"]

    assert not proved([publication, order])
    assert not proved([publication, order, follower])
    assert not proved([publication, order, leader])
    assert not proved([publication, order, leader | {"actor": 7}, follower])
    assert proved([publication, order, leader, follower])
    replacement = publication | {"cycle": 102, "verb": "stop"}
    assert not proved([publication, order, replacement, leader, follower])


def _hybrid_train_events():
    step = {"type": "war1gus-ai.prefix-step", "cycle": 2, "player": 0,
            "sequence": 0, "selection": 1, "stage": "actor", "origin": "model"}
    prefix_publication = {"type": "war1gus-ai.publish", "published": True, "cycle": 4,
                          "actor": 28, "player": 0, "verb": "train", "sequence": 0,
                          "argument_value": "unit-peasant", "actor_current_action": 1}
    prefix_spawn = {"type": "unit_spawn_effect", "cycle": 8, "actor": 28,
                    "unit": 70, "ident": "unit-peasant", "owner": 0}
    handoff = {"type": "war1gus-ai.prefix-handoff", "cycle": 10, "player": 0,
               "threshold": 10, "model_steps": 1, "last_sequence": 0,
               "stage": "actor", "root": True, "pending_free": True,
               "origin": "model-to-teacher"}
    attempt = {"type": "teacher_attempt", "accepted": True, "cycle": 10,
               "attempt_cycle": 10, "attempt_id": "teacher-1",
               "actor": 28, "verb": "train"}
    publication = {**prefix_publication, "cycle": 15, "sequence": 1}
    decision = {"type": "teacher_publication", "accepted": True, "cycle": 15,
                "attempt_cycle": 10, "attempt_id": "teacher-1",
                "demonstration_id": "teacher-1", "actor": 28, "verb": "train"}
    labels = [demonstration(10, "teacher-1", stage="actor", verb="train"),
              demonstration(15, "teacher-1", stage="action", verb="train")]
    start = {"type": "order_effect", "cycle": 16, "actor": 28,
             "before_action": 1, "after_action": 10}
    spawn = {**prefix_spawn, "cycle": 25, "unit": 71}
    effect = {"type": "command_effect", "key": "human:train:unit-peasant",
              "cycle": 25, "attempt_cycle": 10, "publication_cycle": 15,
              "attempt_id": "teacher-1", "actor": 28}
    terminal = {"type": "curriculum_end", "cycle": 40, "outcome": "timeout"}
    return [step, prefix_publication, prefix_spawn, handoff, attempt,
            publication, decision, *labels, start, spawn, effect, terminal]


def test_hybrid_promotes_complete_teacher_train_from_first_handoff_cycle(tmp_path):
    events = _hybrid_train_events()
    receipt = CURRICULUM.prefix_handoff_receipt(events, 0, 10)
    assert receipt["valid"] and receipt["handoff_index"] == 3
    path = tmp_path / "hybrid.jsonl"
    assert CURRICULUM.promote_corpus(events, path, "human",
                                     handoff_index=receipt["handoff_index"]) == 2
    assert [json.loads(line)["cycle"] for line in path.read_text().splitlines()] == [
        10, 15]
    assert all(json.loads(line)["demonstration_id"] == "teacher-1"
               for line in path.read_text().splitlines())


def test_hybrid_rejects_model_hail_missile_as_teacher_damage(tmp_path):
    handoff = _hybrid_train_events()[3]
    prefix_cast = {"type": "war1gus-ai.publish", "cycle": 1, "player": 0,
                   "actor": 28, "verb": "cast-position", "published": True,
                   "argument_spell": "spell-hail", "argument_x": 20, "argument_y": 20}
    prefix_hail = {"type": "execution_spell", "cycle": 2, "actor": 28,
                   "target": -1, "spell": "spell-hail", "x": 20, "y": 20,
                   "automatic": False}
    attempt = {"type": "teacher_attempt", "cycle": 10, "attempt_cycle": 10,
               "attempt_id": "spell-1", "actor": 28, "verb": "cast-position",
               "accepted": True}
    publication = {"type": "war1gus-ai.publish", "cycle": 25, "player": 0,
                   "actor": 28, "verb": "cast-position", "published": True,
                   "argument_spell": "spell-rain-of-fire", "argument_x": 20,
                   "argument_y": 20, "actor_current_action": 1}
    decision = {"type": "teacher_publication", "cycle": 25, "attempt_cycle": 10,
                "attempt_id": "spell-1", "demonstration_id": "spell-1",
                "actor": 28, "verb": "cast-position", "accepted": True}
    labels = [demonstration(cycle, "spell-1", stage=stage, verb="cast-position")
              for cycle, stage in ((10, "actor"), (15, "action"),
                                   (20, "x"), (25, "y"))]
    cast = {**prefix_hail, "cycle": 26, "spell": "spell-rain-of-fire"}
    hit = {"type": "execution_damage", "cycle": 30, "actor": 28,
           "target": 31, "amount": 5, "x": 21, "y": 20}
    damaged = {"type": "unit_effect", "cycle": 31, "target": 31,
               "owner": 2, "field": "HitPoints", "before": 20, "after": 15}
    events = [prefix_cast, prefix_hail, handoff, attempt, publication, decision,
              *labels, cast, hit, damaged]
    corpus = tmp_path / "spells.jsonl"
    assert CURRICULUM.promote_corpus(
        events, corpus, "human", handoff_index=2) == 0
    # Without the earlier *model* execution, the complete teacher chain has
    # native command/effect proof. The old Hail is exclusion evidence, never
    # a teacher label, even though its missile hit can arrive after takeover.
    assert CURRICULUM.promote_corpus(
        [events[0], *events[2:]], corpus, "human", handoff_index=1) == 4


def test_hybrid_requires_complete_post_handoff_actor_root_chain(tmp_path):
    events = _hybrid_train_events()
    path = tmp_path / "partial.jsonl"
    assert CURRICULUM.promote_corpus(
        [*events[:7], *events[8:]], path, "human", handoff_index=3) == 0
    assert CURRICULUM.promote_corpus(
        [*events[:8], *events[9:]], path, "human", handoff_index=3) == 0
    # This root has the very same cycle as handoff, but appears before the
    # handoff event: later action rows must not salvage the partial chain.
    pre_handoff_root = [*events[:3], events[7], *events[3:7], *events[8:]]
    assert CURRICULUM.promote_corpus(
        pre_handoff_root, path, "human", handoff_index=4) == 0
    assert path.read_text() == ""


def test_hybrid_rejects_prefix_only_and_mixed_teacher_chains(tmp_path):
    events = _hybrid_train_events()
    output = tmp_path / "filtered.jsonl"
    handoff_index = 3
    assert CURRICULUM.promote_corpus(events[:handoff_index + 1] +
                                     [events[-1]], output, "human",
                                     handoff_index=handoff_index) == 0
    # A native prefix spawn plus a teacher publication without its own new
    # producer job or matching teacher command effect is not a demonstration.
    assert CURRICULUM.promote_corpus(events[:10] + [events[-1]], output, "human",
                                     handoff_index=handoff_index) == 0
    assert CURRICULUM.promote_corpus(
        [*events[:4], events[4] | {"cycle": 9, "attempt_cycle": 9},
         *events[5:]], output, "human", handoff_index=handoff_index) == 0
    assert CURRICULUM.promote_corpus(
        [*events[:-2], events[-2] | {"attempt_id": "model-1"}, events[-1]],
        output, "human", handoff_index=handoff_index) == 0
    assert CURRICULUM.promote_corpus(
        [*events[:4], *events[4:9], events[2] | {"cycle": 25}, *events[-2:]],
        output, "human", handoff_index=handoff_index) == 0


def test_hybrid_receipts_fail_closed_for_duplicate_handoff_or_early_terminal():
    events = _hybrid_train_events()
    assert CURRICULUM.prefix_handoff_receipt(
        events[:4] + [events[3], *events[4:]], 0, 10)["reason"] == "duplicate-handoff"
    assert CURRICULUM.prefix_handoff_receipt(
        [*events[:3], events[-1]], 0, 10)["reason"] == "early-terminal"
    assert CURRICULUM.prefix_handoff_receipt(
        [events[3], events[-1]], 0, 10)["reason"] == "no-model-steps"
    assert CURRICULUM.prefix_handoff_receipt(
        [*events[:3], events[3] | {"pending_free": False}, *events[4:]],
        0, 10)["reason"] == "invalid-root-handoff-receipt"
    assert CURRICULUM.prefix_handoff_receipt(
        [{"type": "war1gus-ai.lifecycle", "event": "processor-unavailable"},
         events[-1]], 0, 10)["reason"] == "model-unavailable"


def test_hybrid_model_audit_requires_greedy_checkpoint_and_actual_terminal(tmp_path):
    events = _hybrid_train_events()
    checkpoint = tmp_path / "checkpoint.bin"
    model = [{"type": "league_configuration", "snapshot_override": str(checkpoint),
              "action_selection": "greedy", "read_only": True},
             {"type": "network_request", "request_kind": "step", "player": 0},
             {"type": "network_request", "request_kind": "end", "player": 0,
              "sequence": 1},
             {"type": "reward_decomposition", "session_id": 0, "sequence": 1,
              "terminal": True},
             {"type": "episode_finalized", "player": 0, "sequence": 1,
              "trained": False},
             {"type": "server_stop"}]
    receipt = CURRICULUM.prefix_handoff_receipt(events, 0, 10)
    assert CURRICULUM.prefix_model_audit(
        [*events[:-1], {"type": "war1gus-ai.lifecycle", "player": 0,
                        "event": "timeout"}, events[-1]], model,
        checkpoint, 0, receipt) is None
    assert CURRICULUM.prefix_model_audit(
        events, model, checkpoint, 0, receipt) == "native-terminal-not-delivered"
    assert CURRICULUM.prefix_model_audit(
        events, model[:1], checkpoint, 0, receipt) == "model-step-request-missing"


def test_prefix_rejects_invalid_modes_bounds_and_checkpoint_before_launch(
        tmp_path, monkeypatch, capsys):
    engine, binary, readable = (tmp_path / "engine", tmp_path / "model",
                                tmp_path / "checkpoint.bin")
    for path in (engine, binary, readable):
        path.write_text("private test input")
    for mode, scenario, threshold, reason in (
        ("evaluate", "match", "8", "positive values require collect --scenario match"),
        ("collect", "economy", "8", "positive values require collect --scenario match"),
        ("collect", "match", "-1", "--prefix-cycles must be >=0"),
        ("collect", "match", "256", "--prefix-cycles must be below --cycles"),
        ("combine", "match", "8", "positive values require collect --scenario match"),
        ("repromote", "match", "8", "positive values require collect --scenario match"),
    ):
        monkeypatch.setattr(sys, "argv", [
            "curriculum.py", mode, "--scenario", scenario, "--cycles", "256",
            "--prefix-cycles", threshold, "--race", "human", "--seat", "0",
            "--seed", "5301", "--runtime", str(tmp_path), "--checkpoint",
            str(readable), "--engine", str(engine), "--binary", str(binary),
            "--reports", str(readable), "--output", str(tmp_path / "unused")])
        try:
            CURRICULUM.main()
        except SystemExit as error:
            assert error.code == 2
        else:
            raise AssertionError("invalid prefix mode or bound accepted")
        assert reason in capsys.readouterr().err
        assert not (tmp_path / "unused").exists()
    for checkpoint, reason in ((tmp_path / "missing.bin", "required path missing"),
                               (tmp_path, "readable checkpoint file")):
        monkeypatch.setattr(sys, "argv", ["curriculum.py", "collect",
                            "--scenario", "match", "--race", "human", "--seat", "0",
                            "--seed", "5301", "--runtime", str(tmp_path),
                            "--checkpoint", str(checkpoint), "--engine", str(engine),
                            "--binary", str(binary), "--prefix-cycles", "8",
                            "--output", str(tmp_path / "not-launched")])
        try:
            CURRICULUM.main()
        except SystemExit as error:
            assert error.code == 2
        else:
            raise AssertionError("missing/unreadable checkpoint reached engine launch")
        assert reason in capsys.readouterr().err
        assert not (tmp_path / "not-launched").exists()


def test_model_prefix_handoff_normalizes_invalid_or_protected_actor(
        monkeypatch):
    lua = CURRICULUM.ROOT / "stratagus/build/lua/src/lua-build/lua51"
    if not lua.is_file():
        pytest.skip("repository-built Lua 5.1 is unavailable")
    monkeypatch.setenv("WAR1GUS_AI_COLLECT_DEMONSTRATIONS", "1")
    monkeypatch.setenv("WAR1GUS_AI_PREFIX_CYCLES", "10")
    script = """
        local protected = os.getenv("PREFIX_TEST_PROTECTED") == "1"
        GameCycle = 10
        Map = {Info = {MapWidth = 64, MapHeight = 64}}
        Players = {}
        stratagus = {gameData = {AIState = {
           war1gusPrefixReceipts = {[1] = {steps = 1, handedOff = false,
                                            lastSequence = 0}},
           war1gusSelectionStages = {[1] = {kind = "action",
               actor = {slot = protected and 1 or 99, ident = "unit-peon"}}},
           war1gusRewardBookkeeping = {}, war1gusAiEnded = {}
        }}}
        function AiExternalDecisionAuthority() return true end
        function AiPlayer() return 1 end
        function DefineAi() end
        function GetUnits(player)
           return protected and {1, 2} or {1}
        end
        function GetUnitBoolFlag() return false end
        function GetUnitVariable(slot, field, subfield)
           if field == "Ident" then
              return slot == 1 and "unit-peon" or "unit-orc-town-hall"
           end
           if field == "Player" then return 1 end
           if field == "HitPoints" then return 100 end
           if field == "Active" then return true end
           if field == "PosX" or field == "PosY" then return 10 end
           if field == "CurrentAction" then
              return protected and slot == 1 and 20 or 1
           end
           return 0
        end
        function GetUnitTypeData(ident, field, resource)
           local hall = ident == "unit-orc-town-hall"
           if field == "Building" then return hall end
           if field == "CanStore" then return hall and resource == "gold" end
           if field == "CanAttack" then return false end
           return 0
        end
        function GetPlayerData() return 0 end
        function AiUnitOnMap() return true end
        dofile(os.getenv("PREFIX_TEST_AI_LUA"))
        War1gusAI()
    """
    monkeypatch.setenv("PREFIX_TEST_AI_LUA",
                       str(CURRICULUM.ROOT / "scripts/ai/war1gus_ai.lua"))
    for protected in (False, True):
        monkeypatch.setenv("PREFIX_TEST_PROTECTED", "1" if protected else "0")
        run = subprocess.run([str(lua), "-"], input=script, text=True,
                             capture_output=True, check=True)
        events = CURRICULUM.parse_events(run.stdout.splitlines())
        handoffs = [event for event in events
                    if event.get("type") == "war1gus-ai.prefix-handoff"]
        assert len(handoffs) == 1
        assert handoffs[0]["cycle"] == 10
        assert handoffs[0]["stage"] == "actor"
        assert handoffs[0]["root"] is True
        assert handoffs[0]["pending_free"] is True
        assert handoffs[0]["model_steps"] == 1



def test_teacher_attack_waits_for_matching_native_damage(monkeypatch):
    lua = CURRICULUM.ROOT / "stratagus/build/lua/src/lua-build/lua51"
    if not lua.is_file():
        pytest.skip("repository-built Lua 5.1 is unavailable")
    monkeypatch.setenv("CURRICULUM_TEST_LUA",
                       str(CURRICULUM.ROOT / "scripts/ai/war1gus/curriculum.lua"))
    script = """
        GameCycle = 10
        Map = {Info = {MapWidth = 64, MapHeight = 64}}
        local slots = {
           [3] = {ident = 'unit-footman', owner = 0, x = 10, action = 6},
           [5] = {ident = 'unit-footman', owner = 0, x = 12, action = 6},
           [4] = {ident = 'unit-human-town-hall', owner = 0, x = 3, action = 1},
           [10] = {ident = 'unit-grunt', owner = 1, x = 11, action = 1},
           [11] = {ident = 'unit-grunt', owner = 1, x = 14, action = 1}
        }
        local triggers, diagnostics = {}, {}
        function GetUnits(player)
           if player == 0 then return {3, 5, 4} end
           if player == 1 then return {10, 11} end
           if player == 'any' then return {3, 5, 4, 10, 11} end
           return {}
        end
        function AiUnitOnMap(slot) return slots[slot] ~= nil end
        function GetUnitVariable(slot, field, subfield)
           local unit = assert(slots[slot], 'unknown unit slot')
           if field == 'Ident' then return unit.ident end
           if field == 'Player' then return unit.owner end
           if field == 'PosX' then return unit.x end
           if field == 'PosY' then return 10 end
           if field == 'CurrentAction' then return unit.action end
           if field == 'HitPoints' then return unit.hp or 100 end
           if field == 'AttackRange' then return 3 end
           if field == 'Active' then return true end
           if field == 'Idle' then return false end
           return 0
        end
        function GetUnitTypeData(ident, field, resource)
           if field == 'CanAttack' then return ident == 'unit-footman' end
           if field == 'Building' then return ident == 'unit-human-town-hall' end
           if field == 'TileWidth' or field == 'TileHeight' then return 1 end
           if field == 'MaxAttackRange' then return 3 end
           return 0
        end
        function GetPlayerData() return 0 end
        function AiActionCatalog() return {} end
        function AiCanPublishCommandBatch(player, batch)
           return player == 0 and #batch == 1 and
              batch[1].actor == 3 and batch[1].verb == 'stand-ground'
        end
        function AiSetExecutionDiagnostics(enabled) return enabled end
        function AiDrainExecutionDiagnostics()
           local result = diagnostics
           diagnostics = {}
           return result, 0
        end
        function AddTrigger(condition, action)
           triggers[#triggers + 1] = {condition = condition, action = action}
        end
        dofile(os.getenv('CURRICULUM_TEST_LUA'))
        War1gusCurriculumInstall({
           mode = 'collect', scenario = 'combat', player = 0, enemy = 1,
           race = 'human', worker = 'unit-peasant', first_hall = 'unit-human-town-hall',
           catapult_hold_fire = 'unit-ballista-noattack', train = {},
           research = {}, spells = {}, buildings = {}, capabilities = {},
           timeout = 512, map = 'attack-gate-test'
        })
        local function expect(label, expected)
           local proposal = War1gusAiTeacherProposal(0)
           assert((proposal and proposal.verb or nil) == expected,
              label .. ': unexpected proposal ' .. tostring(proposal and proposal.verb))
           print('attack-gate:' .. label)
        end
        local function drain(actor, target, amount, cycle)
           GameCycle = cycle
           diagnostics = {{kind = 'damage', cycle = cycle, actor = actor,
                           target = target, amount = amount, x = 11, y = 10}}
           assert(triggers[1].condition())
           triggers[1].action()
        end
        expect('baseline', 'stand-ground')
        local attack = {actor = 3, verb = 'attack', argument = 10}
        assert(War1gusAiTeacherEvent('publication', 0, attack, 10, 1, true, nil, 1))
        expect('accepted-attack', nil)
        assert(not War1gusAiTeacherEvent('publication', 0,
           {actor = 3, verb = 'attack', argument = 11}, 10, 2, false, 'rejected', 2))
        expect('rejected-replacement', nil)
        drain(3, 10, 5, 10)
        expect('same-cycle-damage', nil)
        drain(5, 10, 5, 11)
        expect('wrong-actor-damage', nil)
        drain(3, 11, 5, 12)
        expect('wrong-target-damage', nil)
        drain(3, 10, 0, 13)
        expect('zero-damage', nil)
        drain(3, 10, 5, 14)
        expect('matching-damage', 'stand-ground')
        GameCycle = 15
        assert(War1gusAiTeacherEvent('publication', 0, attack, 15, 3, true, nil, 3))
        expect('second-accepted-attack', nil)
        slots[3].action = 1
        expect('attack-order-ended', 'stand-ground')
        slots[3].action = 6
        expect('cleared-order-remains-clear', 'stand-ground')
    """
    run = subprocess.run([str(lua), "-"], input=script, text=True,
                         capture_output=True, check=True)
    assert [line for line in run.stdout.splitlines()
            if line.startswith("attack-gate:")] == [
        "attack-gate:baseline", "attack-gate:accepted-attack",
        "attack-gate:rejected-replacement", "attack-gate:same-cycle-damage",
        "attack-gate:wrong-actor-damage", "attack-gate:wrong-target-damage",
        "attack-gate:zero-damage", "attack-gate:matching-damage",
        "attack-gate:second-accepted-attack", "attack-gate:attack-order-ended",
        "attack-gate:cleared-order-remains-clear"]
    damage = [event for event in CURRICULUM.parse_events(run.stdout.splitlines())
              if event.get("type") == "execution_damage"]
    assert [(event["cycle"], event["actor"], event["target"], event["amount"])
            for event in damage] == [
        (10, 3, 10, 5), (11, 5, 10, 5), (12, 3, 11, 5),
        (13, 3, 10, 0), (14, 3, 10, 5)]

def test_hybrid_repromotion_preserves_handoff_boundary_and_source(tmp_path):
    source = tmp_path / "source" / "capabilities.result.json"
    source.parent.mkdir()
    events = _hybrid_train_events()
    original = {"schema": 1, "mode": "collect", "completed": True,
                "race": "human", "events": events,
                "model_identity": {"checkpoint_used_for_inference": True},
                "learning_contract": CURRICULUM.MANIFEST["learning_contract"],
                "collection": {"type": "model-prefix-then-teacher",
                               "prefix_cycles": 10, "handoff_player": 0,
                               "handoff_index": 3, "failure_reason": None,
                               "checkpoint_sha256_before": "same",
                               "checkpoint_sha256_after": "same"}}
    source.write_text(json.dumps(original))
    digest = CURRICULUM.checkpoint_digest(source)
    result = CURRICULUM.repromote([source], tmp_path / "repromoted")
    assert result[0]["promoted_records"] == 2
    assert CURRICULUM.checkpoint_digest(source) == digest
    corpus = tmp_path / "repromoted" / "source" / "demonstrations.jsonl"
    assert [json.loads(row)["cycle"] for row in corpus.read_text().splitlines()] == [
        10, 15]
    invalid = source.parent / "invalid" / "capabilities.result.json"
    invalid.parent.mkdir()
    original["events"] = [*events[:4], events[3], *events[4:]]
    invalid.write_text(json.dumps(original))
    destination = tmp_path / "rejected"
    try:
        CURRICULUM.repromote([invalid], destination)
    except ValueError:
        pass
    else:
        raise AssertionError("duplicate handoff was re-promoted")
    assert not destination.exists()


@pytest.mark.parametrize("newborn_dies", [False, True])
def test_teacher_releases_proven_train_after_replacement_death_and_retries_timeout(
        monkeypatch, newborn_dies):
    lua = CURRICULUM.ROOT / "stratagus/build/lua/src/lua-build/lua51"
    if not lua.is_file():
        pytest.skip("repository-built Lua 5.1 is unavailable")
    monkeypatch.setenv("CURRICULUM_TEST_LUA", str(HERE / "curriculum.lua"))
    monkeypatch.setenv("CURRICULUM_TEST_NEWBORN_DIES", "1" if newborn_dies else "0")
    script = """
        GameCycle = 10
        Map = {Info = {MapWidth = 64, MapHeight = 64}}
        Players = {}
        for player = 0, 3 do
           Players[player] = {IsEnemy = function() return false end}
        end
        local slots = {
           [4] = {ident = 'unit-orc-town-hall', owner = 1, action = 1},
           [331] = {ident = 'unit-orc-barracks', owner = 1, action = 1},
           [637] = {ident = 'unit-grunt', owner = 1, action = 1}
        }
        local diagnostics, triggers = {}, {}
        local legal = true
        function GetUnits(player)
           local result = {}
           for _, slot in ipairs({4, 331, 637, 662}) do
              if slots[slot] and (player == 'any' or slots[slot].owner == player) then
                 result[#result + 1] = slot
              end
           end
           return result
        end
        function AiUnitOnMap(slot) return slots[slot] ~= nil end
        function GetUnitVariable(slot, field, subfield)
           local unit = assert(slots[slot], 'unknown slot')
           if field == 'Ident' then return unit.ident end
           if field == 'Player' then return unit.owner end
           if field == 'CurrentAction' then return unit.action end
           if field == 'CurrentOrderArgument' then
              return unit.action == 10 and 'unit-grunt' or ''
           end
           if field == 'HitPoints' then return 70 end
           if field == 'PosX' or field == 'PosY' then return 12 end
           if field == 'Active' then return true end
           if field == 'Idle' then return unit.action == 1 end
           return 0
        end
        function GetUnitTypeData(ident, field, resource)
           if field == 'Building' then
              return ident == 'unit-orc-town-hall' or ident == 'unit-orc-barracks'
           end
           if field == 'Costs' then return ident == 'unit-grunt' and resource == 'gold' and 400 or 0 end
           return 0
        end
        function GetPlayerData(player, name, resource)
           if name == 'Resources' then return resource == 'gold' and 1000 or 1000 end
           if name == 'Supply' then return 10 end
           if name == 'Demand' then return 1 end
           return 0
        end
        function AiActionCatalog()
           return {{actor = 'unit-orc-barracks', verb = 'train', argument = 'unit-grunt'}}
        end
        function AiCanPublishCommandBatch(player, batch)
           return legal and player == 1 and #batch == 1 and
              batch[1].actor == 331 and batch[1].verb == 'train' and
              batch[1].argument == 'unit-grunt'
        end
        function AiSetExecutionDiagnostics(enabled) return enabled end
        function AiDrainExecutionDiagnostics()
           local result = diagnostics
           diagnostics = {}
           return result, 0
        end
        function AddTrigger(condition, action)
           triggers[#triggers + 1] = {condition = condition, action = action}
        end
        function GetThisPlayer() return 1 end
        dofile(os.getenv('CURRICULUM_TEST_LUA'))
        War1gusCurriculumInstall({
           mode = 'collect', scenario = 'match', player = 1, enemy = 2,
           race = 'orc', worker = 'unit-peon', first_hall = 'unit-orc-first-town-hall',
           train = {}, research = {}, spells = {}, buildings = {},
           capabilities = {{key = 'orc:train:unit-grunt', kind = 'unit',
                            id = 'unit-grunt', verb = 'train'}},
           effectTimeout = 8, timeout = 512, map = 'linked-train-test'
        })
        local function propose(verb)
           local order = War1gusAiTeacherProposal(1)
           assert((order and order.verb or nil) == verb,
              'unexpected proposal ' .. tostring(order and order.verb))
           return order
        end
        local function drain(cycle, events)
           GameCycle = cycle
           diagnostics = events or {}
           -- Match adds three terminal triggers before the shared diagnostic
           -- drain; the final three callbacks are speed, observer and timeout.
           local trigger = triggers[#triggers - 3]
           assert(trigger.condition())
           trigger.action()
        end
        local first = propose('train')
        assert(War1gusAiTeacherEvent('publication', 1, first, 10, 'first',
                                    true, 'published', 'first'))
        slots[331].action = 10
        drain(11)
        local function spawn(cycle, actor, owner, ident, unit)
           return {kind = 'spawn', cycle = cycle, actor = actor,
                   owner = owner, ident = ident, unit = unit, x = 12, y = 12}
        end
        drain(12, {spawn(10, 331, 1, 'unit-grunt', 660)})
        drain(13, {spawn(13, 99, 1, 'unit-grunt', 661)})
        drain(14, {spawn(14, 331, 2, 'unit-grunt', 663)})
        drain(15, {spawn(15, 331, 1, 'unit-ogre', 664)})
        slots[331].action = 1
        assert(propose(nil) == nil, 'unrelated native birth released producer')
        -- A prior own grunt dies while the barracks trains a replacement.
        slots[637] = nil
        slots[662] = {ident = 'unit-grunt', owner = 1, action = 1}
        drain(20, {spawn(20, 331, 1, 'unit-grunt', 662)})
        if os.getenv('CURRICULUM_TEST_NEWBORN_DIES') == '1' then
           slots[662] = nil
        end
        GameCycle = 21
        local second = propose('train')
        assert(War1gusAiTeacherEvent('publication', 1, second, 21, 'second',
                                    true, 'published', 'second'))
        slots[331].action = 10
        drain(22)
        slots[331].action = 1
        drain(23)
        legal = false
        GameCycle = 33
        assert(propose(nil) == nil, 'native preflight must still gate timed-out offer')
        legal = true
        assert(propose('train'), 'effect timeout permanently blacklisted valid producer')
    """
    run = subprocess.run([str(lua), "-"], input=script, text=True,
                         capture_output=True, check=True)
    events = CURRICULUM.parse_events(run.stdout.splitlines())
    effects = [event for event in events
               if event.get("type") == "command_effect"
               and event.get("key") == "orc:train:unit-grunt"]
    assert len(effects) == 1
    assert effects[0]["attempt_id"] == "first"
    assert effects[0]["unit"] == 662
    assert effects[0]["evidence"] == "native-unit-ready"
    assert effects[0]["before"] == 1
    assert effects[0]["after"] == (0 if newborn_dies else 1)
    assert any(event.get("type") == "command_no_effect"
               and event.get("attempt_id") == "second"
               and event.get("reason") == "effect-timeout" for event in events)


def test_teacher_summon_requires_matching_spell_and_caster_native_birth(monkeypatch):
    lua = CURRICULUM.ROOT / "stratagus/build/lua/src/lua-build/lua51"
    if not lua.is_file():
        pytest.skip("repository-built Lua 5.1 is unavailable")
    monkeypatch.setenv("CURRICULUM_TEST_LUA", str(HERE / "curriculum.lua"))
    script = """
        GameCycle = 10
        Map = {Info = {MapWidth = 64, MapHeight = 64}}
        local slots = {
           [42] = {ident = 'unit-warlock', owner = 1, action = 1}
        }
        local diagnostics, triggers = {}, {}
        function GetUnits(player)
           local result = {}
           for _, slot in ipairs({42, 100, 101}) do
              if slots[slot] and (player == 'any' or slots[slot].owner == player) then
                 result[#result + 1] = slot
              end
           end
           return result
        end
        function AiUnitOnMap(slot) return slots[slot] ~= nil end
        function GetUnitVariable(slot, field, subfield)
           local unit = assert(slots[slot], 'unknown unit slot')
           if field == 'Ident' then return unit.ident end
           if field == 'Player' then return unit.owner end
           if field == 'CurrentAction' then return unit.action end
           if field == 'HitPoints' then return 70 end
           if field == 'PosX' or field == 'PosY' then return 10 end
           if field == 'Active' or field == 'Idle' then return true end
           return 0
        end
        function GetUnitTypeData() return 0 end
        function GetPlayerData() return 0 end
        function AiActionCatalog() return {} end
        function AiCanPublishCommandBatch() return false end
        function AiSetExecutionDiagnostics(enabled) return enabled end
        function AiDrainExecutionDiagnostics()
           local result = diagnostics
           diagnostics = {}
           return result, 0
        end
        function AddTrigger(condition, action)
           triggers[#triggers + 1] = {condition = condition, action = action}
        end
        dofile(os.getenv('CURRICULUM_TEST_LUA'))
        War1gusCurriculumInstall({
           mode = 'collect', scenario = 'combat', player = 1, enemy = 2,
           race = 'orc', worker = 'unit-peon', first_hall = 'unit-orc-first-town-hall',
           train = {}, research = {}, spells = {}, buildings = {},
           capabilities = {
              {key = 'orc:summon:unit-scorpion', kind = 'unit',
               id = 'unit-scorpion', verb = 'cast-position',
               argument = 'spell-summon-scorpions'},
              {key = 'orc:cast-auto:spell-summon-daemon', kind = 'autocast',
               id = 'spell-summon-daemon', effect_kind = 'unit',
               effect_id = 'unit-daemon', verb = 'cast-auto'}
           },
           effectTimeout = 100, timeout = 512, map = 'linked-spell-test'
        })
        local function drain(cycle, events)
           GameCycle, diagnostics = cycle, events
           assert(triggers[1].condition())
           triggers[1].action()
        end
        local function spawn(cycle, actor, owner, ident, unit)
           return {kind = 'spawn', cycle = cycle, actor = actor, owner = owner,
                   ident = ident, unit = unit, x = 10, y = 10}
        end
        local function spell(cycle, actor, ident, automatic)
           return {kind = 'spell', cycle = cycle, actor = actor,
                   spell = ident, automatic = automatic, x = 10, y = 10}
        end
        local manual = {actor = 42, verb = 'cast-position',
                        argument = {spell = 'spell-summon-scorpions', x = 10, y = 10}}
        assert(War1gusAiTeacherEvent('publication', 1, manual, 10, 'manual',
                                    true, 'published', 'manual'))
        drain(11, {spawn(10, 42, 1, 'unit-scorpion', 90)})
        drain(12, {spawn(12, 43, 1, 'unit-scorpion', 91)})
        drain(13, {spawn(13, 42, 2, 'unit-scorpion', 92)})
        drain(14, {spawn(14, 42, 1, 'unit-daemon', 93)})
        drain(15, {spell(15, 43, 'spell-summon-scorpions', false)})
        drain(16, {spell(16, 42, 'spell-summon-scorpions', true)})
        GameCycle = 17
        War1gusAiTeacherProposal(1)
        -- The spawn occurs *before* the native spell receipt in the same
        -- diagnostic drain. The new summon dies before Lua polls the trial.
        slots[100] = {ident = 'unit-scorpion', owner = 1, action = 1}
        drain(20, {spawn(20, 42, 1, 'unit-scorpion', 100),
                   spell(20, 42, 'spell-summon-scorpions', false)})
        slots[100] = nil
        GameCycle = 21
        War1gusAiTeacherProposal(1)
        local automatic = {actor = 42, verb = 'cast-auto',
                           argument = 'spell-summon-daemon'}
        assert(War1gusAiTeacherEvent('publication', 1, automatic, 21, 'auto',
                                    true, 'published', 'auto'))
        drain(22, {spawn(22, 42, 1, 'unit-daemon', 101),
                   spell(22, 42, 'spell-summon-daemon', false)})
        GameCycle = 23
        War1gusAiTeacherProposal(1)
        slots[101] = {ident = 'unit-daemon', owner = 1, action = 1}
        drain(24, {spawn(24, 42, 1, 'unit-daemon', 101),
                   spell(24, 42, 'spell-summon-daemon', true)})
        GameCycle = 25
        War1gusAiTeacherProposal(1)
    """
    run = subprocess.run([str(lua), "-"], input=script, text=True,
                         capture_output=True, check=True)
    effects = [event for event in CURRICULUM.parse_events(run.stdout.splitlines())
               if event.get("type") == "command_effect"]
    assert [(event["attempt_id"], event["key"], event["unit"],
             event["before"], event["after"], event["evidence"]) for event in effects] == [
        ("manual", "orc:summon:unit-scorpion", 100, 0, 0, "native-unit-ready"),
        ("auto", "orc:cast-auto:spell-summon-daemon", 101, 0, 1, "native-unit-ready"),
    ]
