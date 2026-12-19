#!/usr/bin/env python3
"""Isolated real-Stratagus demonstrations and model-only capability evaluation.

No extracted runtime or input checkpoint is written. Corpus promotion requires a
matching real effect; raw mixed engine logs remain available for audit.
"""
from __future__ import annotations

import argparse
import hashlib
import gzip
import json
import os
import random
import signal
import socket
import shutil
import subprocess
import sys
import tempfile
import re
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
PACKAGE = Path(__file__).resolve().parent
MANIFEST = json.loads((PACKAGE / "capabilities.json").read_text())
FORBIDDEN_TRAINING_NAMES = ("4-middle-ground-ai-observer", "goldrush", "heldout")
NATIVE_INIT_SEED = 0x87654321  # stratagus/src/stratagus/util.cpp:72-75
RESEARCH_SNAPSHOT_CADENCE = 128  # curriculum.lua:2141-2144 observes every 128 cycles


def lua(value: object) -> str:
    if isinstance(value, dict):
        return "{" + ",".join(f"[{lua(key)}]={lua(item)}" for key, item in value.items()) + "}"
    if isinstance(value, (tuple, list)):
        return "{" + ",".join(map(lua, value)) + "}"
    if isinstance(value, str):
        return '"' + value.replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n") + '"'
    if isinstance(value, bool):
        return "true" if value else "false"
    if value is None:
        return "nil"
    return str(value)


def capabilities(race: str) -> list[dict]:
    roster = MANIFEST["normal_races"][race]
    entries = []
    for ident in roster["buildings"] + MANIFEST["shared"]["construction"]:
        entries.append(dict(key=f"{race}:build-at:{ident}", kind="road" if ident == "unit-road" else "unit",
                            id=ident, verb="build-at"))
    entries.append(dict(key=f"{race}:build-at:{roster['first_hall']}", kind="unit",
                        id=f"unit-{race}-town-hall", argument=roster["first_hall"], verb="build-at"))
    for ident in roster["train"]:
        entries.append(dict(key=f"{race}:train:{ident}", kind="unit", id=ident, verb="train"))
    summoned_by = {"unit-scorpion": "spell-summon-scorpions", "unit-water-elemental": "spell-summon-elemental",
                   "unit-spider": "spell-summon-spiders", "unit-daemon": "spell-summon-daemon",
                   "unit-the-dead": "spell-raise-dead"}
    for ident in roster["summons"]:
        entries.append(dict(key=f"{race}:summon:{ident}", kind="unit", id=ident,
                            argument=summoned_by[ident], verb="cast-position"))
    if race == "human":
        for ident in ("unit-spider", "unit-daemon"):
            entries.append(dict(key=f"human:hero-summon:{ident}", kind="unit", id=ident,
                                argument=summoned_by[ident], verb="cast-position"))
        entries.append(dict(key="human:hero-spider:spell-slow", kind="enemy_status",
                            id="Slow", argument="spell-slow", verb="cast-unit"))
    for ident in roster["research"] + MANIFEST["shared"]["dynamic_research"][race]:
        spec = dict(key=f"{race}:research:{ident}", kind="research", id=ident, verb="research")
        stat = MANIFEST["shared"]["stat_research"][race].get(ident)
        if stat:
            spec["stat_unit"], spec["stat_field"] = stat
        else:
            spec["unlocks_spell"] = MANIFEST["shared"]["spell_research"][race][ident]["spell"]
        entries.append(spec)
    for spell in roster["spells"]:
        evidence = {"spell-healing": ("own_hp", "HitPoints"), "spell-invisibility": ("own_status", "Invisible"),
                    "spell-unholy-armor": ("own_status", "UnholyArmor"), "spell-rain-of-fire": ("enemy_hp", None),
                    "spell-poison-cloud": ("enemy_hp", None), "spell-far-seeing": ("unit", "unit-revealer"),
                    "spell-dark-vision": ("unit", "unit-revealer"), "spell-freeze": ("enemy_status", "Slow"),
                    "spell-hail": ("enemy_hp", "HitPoints")}
        if spell in evidence:
            kind, target = evidence[spell]
            entries.append(dict(key=f"{race}:cast:{spell}", kind=kind, id=target or spell,
                                argument=spell, verb="cast-unit" if kind.endswith("status") or kind == "own_hp"
                                or spell == "spell-hail" else "cast-position"))
    entries += [dict(key=f"{race}:deposited:{name}", kind="resource", id=name,
                     argument=name, verb="resource" if name == "gold" else "resource-location")
                for name in ("gold", "wood")]
    mode = roster["catapult_hold_fire"]
    entries.append(dict(key=f"{race}:unit-mode:{mode}", kind="mode", id=mode,
                        verb="unit-mode"))
    entries.append(dict(key=f"{race}:unit-mode:restore", kind="mode", id=mode.replace("-noattack", ""),
                        verb="unit-mode"))
    entries.append(dict(key=f"{race}:summoned-status", kind="enemy_status",
                        id="Poison" if race == "human" else "Slow",
                        argument="spell-poison" if race == "human" else "spell-slow", verb="cast-unit"))
    for verb in MANIFEST["shared"]["orders"]:
        if verb not in ("build-at", "train", "research", "cast-position", "cast-unit", "unit-mode",
                        "cast-auto", "resource", "resource-location"):
            entries.append(dict(key=f"{race}:order:{verb}", kind="actor_order", id=verb, verb=verb))
    auto_evidence = {
        "spell-healing": ("own_hp", "HitPoints"),
        "spell-invisibility": ("own_status", "Invisible"),
        "spell-unholy-armor": ("own_status", "UnholyArmor"),
        "spell-freeze": ("enemy_status", "Slow"),
        "spell-summon-elemental": ("unit", "unit-water-elemental"),
        "spell-summon-daemon": ("unit", "unit-daemon"),
        "spell-summon-scorpions": ("unit", "unit-scorpion"),
        "spell-summon-spiders": ("unit", "unit-spider"),
        "spell-raise-dead": ("unit", "unit-the-dead"),
        "spell-rain-of-fire": ("enemy_hp", "HitPoints"),
        "spell-poison-cloud": ("enemy_hp", "HitPoints"),
        "spell-hail": ("enemy_hp", "HitPoints"),
    }
    for spell in roster["spells"]:
        if spell in auto_evidence:
            kind, target = auto_evidence[spell]
            entries.append(dict(key=f"{race}:cast-auto:{spell}", kind="autocast", id=spell,
                                effect_kind=kind, effect_id=target, verb="cast-auto"))
    if race == "human":
        for spell in ("spell-summon-spiders", "spell-summon-daemon"):
            entries.append(dict(key=f"human:hero-cast-auto:{spell}", kind="autocast", id=spell,
                                effect_kind="unit", effect_id=auto_evidence[spell][1], verb="cast-auto"))
    for summoned in roster["summons"] + (["unit-spider"] if race == "human" else []):
        spell = MANIFEST["shared"]["summoned_abilities"].get(summoned)
        if spell:
            entries.append(dict(key=f"{race}:cast-auto:{spell}", kind="autocast", id=spell,
                                effect_kind="enemy_status", effect_id="Slow" if spell == "spell-slow" else "Poison",
                                verb="cast-auto"))
    categories = [("trained", roster["train"]), ("hero", roster["heroes"]),
                  ("summon", roster["summons"])]
    if race == "human":
        categories.append(("hero-summon", ("unit-spider", "unit-daemon")))
    for category, identities in categories:
        for ident in identities:
            for verb in ("move", "attack", "stop", "stand-ground"):
                if verb == "attack" and ident in (roster["worker"], "unit-grizelda",
                                                  "unit-garona", "unit-wounded-lothar"):
                    continue
                if verb == "move" and ident == "unit-wounded-lothar":
                    continue
                entries.append(dict(key=f"{race}:owned-{category}:{ident}:{verb}",
                                    kind="owned_actor", id=ident, verb=verb))
    return entries


def audit_catalog(events: list[dict], race: str, specs: list[dict], player: int | None = None) -> dict:
    # The engine's catalog covers only currently owned actor types. Lua emits
    # every newly observed triple and closes the union when the match ends.
    catalog = {(event.get("actor"), event.get("verb"), event.get("argument"))
               for event in events if event.get("type") == "curriculum_catalog"}
    ends = [event for event in events if event.get("type") == "curriculum_catalog_end"]
    required = {(spec["verb"], spec.get("argument", spec["id"])) for spec in specs
                if spec["kind"] not in ("actor_order", "owned_actor", "resource")}
    unclassified = [dict(actor=actor, verb=verb, argument=argument)
                    for actor, verb, argument in sorted(catalog)
                    if (verb, argument) not in required]
    valid = (len(ends) == 1 and bool(catalog) and ends[0].get("count") == len(catalog)
             and ends[0].get("rebalanced_stats") is True and
             (player is None or ends[0].get("player") == player) and not unclassified)
    return {"ok": valid, "entries": len(catalog), "unclassified": unclassified,
            "player": ends[0].get("player") if len(ends) == 1 else None}


def diverse_economy_layout(size: int, base_x: int, base_y: int, sx: int, sy: int,
                           randomizer: random.Random) -> tuple[list[tuple[int, int]], list[tuple[int, int]]]:
    """Resource anchors on an open map, excluding hall/worker lanes and other resources."""
    corners = [(x, y) for x in (base_x, size - 1 - base_x)
               for y in (base_y, size - 1 - base_y)]
    occupied = [(x, y, 5) for x, y in corners]
    # The road and every player's five-worker start must remain open. The
    # primary mine retains the standard economy anchor; the second is a
    # genuinely different local alternative, not another name for that mine.
    occupied.extend((x + (1 if x < size // 2 else -1) * i,
                     y + (1 if y < size // 2 else -1) * offset, 2)
                    for x, y in corners for offset in (4, 5) for i in range(1, 6))
    occupied.append((base_x + sx * 4, base_y, 2))
    mines = [(base_x + sx * 5, base_y + sy * 5),
             (base_x + sx * 8, base_y + sy * 12)]
    mines.extend((x + (1 if x < size // 2 else -1) * 5,
                  y + (1 if y < size // 2 else -1) * 5)
                 for x, y in corners if (x, y) != (base_x, base_y))
    woods = [(base_x + sx * 9, base_y + sy * 5),
             (base_x - sx * 5, base_y + sy * 12)]
    # The edge strips and centre supply forests unrelated to the starting
    # corner. Neither neutral terrain nor mines are owned by a player.
    for x, y in woods:
        occupied.append((x, y, 3))
    for x, y in mines:
        occupied.append((x, y, 5))

    def clear(x: int, y: int, margin: int) -> bool:
        return (4 <= x < size - 5 and 4 <= y < size - 5 and
                all(max(abs(x - ox), abs(y - oy)) >= max(margin, radius)
                    for ox, oy, radius in occupied))

    for x, y in ((size // 2, 5), (size // 2, size - 6)):
        if clear(x, y, 5):
            woods.append((x, y))
            occupied.append((x, y, 5))
    middle = size // 2
    center_options = [(middle, middle), (middle + 6, middle),
                      (middle - 6, middle), (middle, middle + 6),
                      (middle, middle - 6)]
    randomizer.shuffle(center_options)
    for x, y in center_options:
        if clear(x, y, 5):
            woods.append((x, y))
            occupied.append((x, y, 5))
            break
    else:
        raise ValueError("diverse economy cannot place a central forest")
    # Grid includes edges, both midfield flanks and the centre. Jitter and
    # shuffle use only --seed; reject overlapping or access-blocking anchors.
    axes = sorted({6, size - 7, *range(8, size - 8, max(8, size // 8))})
    grid = [(x, y) for x in axes for y in axes]
    randomizer.shuffle(grid)
    target = 7 + randomizer.randrange(5)
    for x, y in grid:
        x += randomizer.randint(-2, 2)
        y += randomizer.randint(-2, 2)
        if clear(x, y, 5):
            mines.append((x, y))
            occupied.append((x, y, 5))
            if len(mines) == target + 5:
                break
    if len(mines) < target + 5:
        raise ValueError("diverse economy resource layout cannot fit this seed")
    randomizer.shuffle(mines)
    return mines, woods


def generated_map(directory: Path, config: dict, seed: int) -> Path:
    randomizer = random.Random(seed)
    seat = config["player"]
    size = config["size"]
    starting_workers = config.get("startingWorkers", 3)
    starting_roads = config.get("startingRoads", 1)
    # Translation/reflection of every anchor prevents a fixed-coordinate teacher
    # corpus; all four seat indices are supported.
    mirrored = bool(seed & 1)
    base_x = randomizer.randint(8, 17) if not mirrored else randomizer.randint(size - 23, size - 14)
    base_y = randomizer.randint(8, 17) if (seed & 2) == 0 else randomizer.randint(size - 23, size - 14)
    ex, ey = size - 1 - base_x, size - 1 - base_y
    sx, sy = (1 if base_x < size // 2 else -1), (1 if base_y < size // 2 else -1)
    mine_x, mine_y = base_x + sx * 5, base_y + sy * 5
    enemy = config["enemy"]
    race = config["race"]
    opposite = "orc" if race == "human" else "human"
    config["map"] = f"synthetic-{config['scenario']}-{race}-seat{seat}-seed{seed}" + (
        f"-size{size}" if size != 64 else "")
    map_path = directory / "curriculum.smp"
    player_types = (["computer"] * 4 if config["scenario"] == "match" else
                    ["computer" if index != enemy else "person" for index in range(4)])
    map_path.write_text("DefinePlayerTypes(" + ", ".join(map(lua, player_types)) + ")\n"
                        f'PresentMap("War1gus curriculum", 4, {size}, {size}, 1)\n')
    hall = "unit-" + race + "-town-hall"
    worker = config["worker"]
    scenario = config["scenario"]
    focused_early_auto = (scenario == "magic" and
                          config.get("magicPreference") == "auto" and
                          config.get("magicSpell") in (
                              "spell-summon-scorpions", "spell-summon-spiders",
                              "spell-poison-cloud", "spell-raise-dead",
                              "spell-invisibility"))
    far_resources = scenario in ("economy", "opening")
    far_mine_x = base_x + sx * (size // 2 - randomizer.randint(6, 14))
    far_mine_y = base_y + sy * (size // 3 - randomizer.randint(4, 10))
    wood_x, wood_y = base_x + sx * 14, base_y + sy * 5
    far_wood_x, far_wood_y = far_mine_x + sx * 8, far_mine_y + sy * 5
    if scenario == "match":
        corners = [(x, y) for x in (base_x, ex) for y in (base_y, ey)]
        wood_script = "\n".join(
            f"for x={x-1},{x+1} do for y={y-1},{y+1} do SetTile(112,x,y,255) end end"
            for cx, cy in corners for ox, oy in ((12, 2), (10, 12), (3, 12))
            for x, y in ((cx + (1 if cx < size // 2 else -1) * ox,
                          cy + (1 if cy < size // 2 else -1) * oy),))
        mine_script = "\n".join(
            f'local mine{index}=CreateUnit("unit-gold-mine",15,{{{x},{y}}})\n'
            f"SetResourcesHeld(mine{index},50000)"
            for index, (cx, cy) in enumerate(corners)
            for x, y in ((cx + (1 if cx < size // 2 else -1) * 5,
                          cy + (1 if cy < size // 2 else -1) * 5),))
    elif scenario == "economy-diverse":
        diverse_mines, diverse_woods = diverse_economy_layout(
            size, base_x, base_y, sx, sy, randomizer)
        wood_script = "\n".join(
            f"for x={x-1},{x+1} do for y={y-1},{y+1} do SetTile(112,x,y,255) end end"
            for x, y in diverse_woods)
        mine_script = "\n".join(
            f'local mine{index}=CreateUnit("unit-gold-mine",15,{{{x},{y}}})\n'
            f"SetResourcesHeld(mine{index},50000)"
            for index, (x, y) in enumerate(diverse_mines))
    else:
        wood_script = f'''for x={wood_x - 1},{wood_x + 1} do
   for y={wood_y - 1},{wood_y + 1} do
      if x >= 0 and x < {size} and y >= 0 and y < {size} then SetTile(112,x,y,255) end
   end
end
if {lua(far_resources)} then
   for x={far_wood_x - 1},{far_wood_x + 1} do
      for y={far_wood_y - 1},{far_wood_y + 1} do
         if x >= 0 and x < {size} and y >= 0 and y < {size} then SetTile(112,x,y,255) end
      end
   end
end'''
        mine_script = f'''local mine=CreateUnit("unit-gold-mine",15,{{{mine_x},{mine_y}}})
SetResourcesHeld(mine,50000)
if {lua(far_resources)} then
   local farMine=CreateUnit("unit-gold-mine",15,{{{far_mine_x},{far_mine_y}}})
   SetResourcesHeld(farMine,50000)
end'''
    setup = [] if scenario == "opening" else [f'CreateUnit({lua(hall)},{seat},{{{base_x},{base_y}}})']
    if scenario == "control":
        # This is an initial roster, not evidence of training or summoning.
        # Summons instead require the paid native spell in the preparation run.
        control = config["control"]
        if control["category"] not in ("owned-summon", "owned-hero-summon"):
            setup.append(f'local controlActor=CreateUnit({lua(control["unit"])},{seat},'
                         f'{{{base_x + sx * 24},{base_y + sy * 8}}})')
        else:
            setup.append(f'local controlCaster=CreateUnit({lua(control["caster"])},{seat},'
                         f'{{{base_x + sx * 24},{base_y + sy * 8}}})')
            setup.append('SetUnitVariable(controlCaster,"Mana",'
                         'GetUnitVariable(controlCaster,"Mana","Max"))')
            setup.append(f'SetPlayerData({seat},"Allow",{lua(control["upgrade"])},"R")')
            if (control["category"] == "owned-summon" and
                    control["unit"] == "unit-the-dead" and
                    control["spell"] == "spell-raise-dead" and
                    control["verb"] in ("move", "stop")):
                # Preparation casts two tiles to the caster's right. Leave a
                # genuine enemy corpse there for the native require-corpse
                # summon; never seed the owned summon itself in the map.
                setup.append(f'local controlRaiseDeadCorpse=CreateUnit("unit-footman",{enemy},'
                             f'{{{base_x + sx * 24 + 2},{base_y + sy * 8}}})')
                setup.append('DamageUnit(-1,controlRaiseDeadCorpse,9999)')
        if control["verb"] == "attack":
            # An allied observer reveals the legal enemy across an approach
            # lane. The focused actor starts outside its own sight, so only
            # its later policy attack can establish the required new order.
            opponent = "unit-raider" if race == "human" else "unit-knight"
            artillery = control["unit"] == config["catapult_hold_fire"].removesuffix("-noattack")
            if artillery:
                # Native catapult sight four, attack range three to eight.
                # At six tiles the prior scout could not establish real
                # visibility: Attack6 immediately reverted to Still1 without
                # damage. A ranged ally four tiles from the live opponent
                # keeps it visible and draws it TOWARD the catapult, while
                # the catapult begins seven tiles away, outside auto-sight.
                scout = "unit-archer" if race == "human" else "unit-spearman"
                scout_x, enemy_x = 27, 31
            else:
                scout, scout_x, enemy_x = worker, 30, 34
            setup.append(f'CreateUnit({lua(scout)},{seat},'
                         f'{{{base_x + sx * scout_x},{base_y + sy * 8}}})')
            setup.append(f'CreateUnit({lua(opponent)},{enemy},'
                         f'{{{base_x + sx * enemy_x},{base_y + sy * 8}}})')
    if scenario == "cancellation":
        setup.append(f'CreateUnit({lua(config["prepared"]["researcher"])},{seat},'
                     f'{{{base_x + sx * 7},{base_y + sy * 9}}})')
        # Independent completed farms supply the real worker training job;
        # none is the distinct unfinished cancellation foundation.
        for index in range(max(1, (starting_workers + 1) // 4)):
            setup.append(f'CreateUnit({lua(config["prepared"]["building"])},{seat},'
                         f'{{{base_x - sx * 7},{base_y + sy * (8 + index * 6)}}})')
        setup.append(f'SetPlayerData({seat},"Allow",{lua(config["prepared"]["upgrade"])},"A")')
    if scenario in ("magic", "modes", "combat", "technology"):
        for index, ident in enumerate(config["buildings"]):
            if ident != hall:
                setup.append(f'CreateUnit({lua(ident)},{seat},{{{base_x + sx * ((index % 3) * 6)},{base_y + sy * (8 + (index // 3) * 6)}}})')
        for upgrade in config["research"]:
            if scenario != "technology" and upgrade in (
                "upgrade-healing", "upgrade-far-seeing", "upgrade-invisibility",
                "upgrade-scorpion", "upgrade-rain-of-fire", "upgrade-water-elemental",
                "upgrade-raise-dead", "upgrade-dark-vision", "upgrade-unholy-armor",
                "upgrade-spider", "upgrade-poison-cloud", "upgrade-daemon",
                "upgrade-hail", "upgrade-freeze"):
                setup.append(f'SetPlayerData({seat},"Allow",{lua(upgrade)},"R")')
        casters = {"unit-cleric", "unit-conjurer", "unit-sorceress",
                   "unit-necrolyte", "unit-warlock"}
        for index, ident in enumerate(config["train"]):
            if ident != worker:
                if (ident == config.get("magicActor") and
                    (focused_early_auto or scenario == "magic" and race == "orc" and
                     config.get("magicPreference") == "auto" and
                     config.get("magicSpell") == "spell-summon-daemon")):
                    # Give native position-autocast a sparse enemy-priority
                    # lane, or invisibility a quiet allied-target lane.
                    # Keep the ordinary caster there until its opportunity.
                    x, y = base_x + sx * 26, base_y + sy * 4
                elif scenario == "magic" and race == "human" and ident == "unit-sorceress":
                    # Keep the hail caster outside her ordinary attack/sight
                    # range until a direct shield order reaches the nearby ally.
                    x, y = base_x + sx * 20, base_y + sy * 35
                elif scenario == "magic" and ident in casters:
                    x, y = base_x + sx * (16 + index % 3), base_y + sy * (11 + index // 3)
                elif scenario == "technology":
                    x = base_x - sx * (2 + (index % 3) * 3)
                    y = base_y + sy * (8 + (index // 3) * 3)
                else:
                    x, y = base_x + sx * (index + 1), base_y + sy * 22
                if scenario == "technology" and ident in casters:
                    # A native full-mana initial condition lets read-only
                    # spell unlock probes retain one unchanged caster.
                    caster = f"researchCaster{index}"
                    setup.append(f'local {caster}=CreateUnit({lua(ident)},{seat},{{{x},{y}}})')
                    setup.append(f'SetUnitVariable({caster},"Mana",'
                                 f'GetUnitVariable({caster},"Mana","Max"))')
                else:
                    name = ("local autoCaster=" if scenario == "magic" and race == "orc"
                            and ident == "unit-warlock" and
                            config.get("magicPreference") == "auto" and
                            config.get("magicSpell") == "spell-summon-daemon" and
                            config["magicActor"] == ident else "")
                    setup.append(f'{name}CreateUnit({lua(ident)},{seat},{{{x},{y}}})')
                    if (scenario == "magic" and race == "human"
                        and ident == "unit-cleric" and
                        config.get("magicPreference") == "auto" and
                        config.get("magicSpell") == "spell-invisibility"
                        and config.get("magicActor") == ident):
                        # Native AI autocast accepts an ordinary allied land
                        # footman; keep him beside the cleric in the quiet lane.
                        setup.append(f'CreateUnit("unit-footman",{seat},'
                                     f'{{{x + sx},{y}}})')
        if scenario == "magic":
            # A ranged escort starts separated from the primary soldier and
            # the enemy. It can follow that soldier's actual movement instead
            # of publishing a stationary adjacent-unit follow no-op.
            escort = "unit-archer" if race == "human" else "unit-spearman"
            for x, y in ((1, 32), (3, 31)):
                setup.append(f'CreateUnit({lua(escort)},{seat},'
                             f'{{{base_x + sx * x},{base_y + sy * y}}})')
            setup.append(f'CreateUnit({lua(config["train"][1])},{seat},'
                         f'{{{base_x + sx * 7},{base_y + sy * 32}}})')
            if config.get("magicSpell") and config["magicPreference"] == "auto":
                # Native combat-only auto targeting needs a live engagement.
                # Real frontliners hold two mobile opponents near the extra
                # caster lane; spell costs, HP and autoattack stay unchanged.
                frontliner = "unit-footman" if race == "human" else "unit-grunt"
                opponent = "unit-raider" if race == "human" else "unit-knight"
                for x, y in ((23, 14), (24, 15)):
                    setup.append(f'CreateUnit({lua(frontliner)},{seat},'
                                 f'{{{base_x + sx * x},{base_y + sy * y}}})')
                for x, y in ((24, 14), (25, 15)):
                    setup.append(f'CreateUnit({lua(opponent)},{enemy},'
                                 f'{{{base_x + sx * x},{base_y + sy * y}}})')
                if focused_early_auto and config["magicSpell"] != "spell-invisibility":
                    # The native cloud casts 13 single-tile missile fields
                    # randomly over a five-by-five square. A three-unit line
                    # can receive no attributed hit despite a real cast; a
                    # clustered enemy front exposes actual impact targets.
                    # Keep them outside the caster's initial attack sight so
                    # ordinary fire cannot be mistaken for spell damage.
                    positions = (
                        [(x, y) for x in range(33, 36) for y in range(6, 9)]
                        if config["magicSpell"] == "spell-poison-cloud"
                        else ((29, 6), (29, 7), (30, 6)))
                    for index, (x, y) in enumerate(positions):
                        if config["magicSpell"] == "spell-raise-dead":
                            setup.append(f'local focusedCorpse{index}=CreateUnit('
                                         f'"unit-footman",{enemy},'
                                         f'{{{base_x + sx * x},{base_y + sy * y}}})')
                            setup.append(f'DamageUnit(-1,focusedCorpse{index},9999)')
                        else:
                            setup.append(f'CreateUnit({lua(opponent)},{enemy},'
                                         f'{{{base_x + sx * x},{base_y + sy * y}}})')
                    if config["magicSpell"] == "spell-raise-dead":
                        # Corpse types have Priority=0; the native position
                        # selector needs live enemy priorities close to an
                        # actual corpse before it will return that location.
                        for x, y in ((33, 6), (33, 7)):
                            setup.append(f'CreateUnit("unit-knight",{enemy},'
                                         f'{{{base_x + sx * x},{base_y + sy * y}}})')
                if race == "human" and config["magicActor"] == "unit-medivh":
                    # His separate western lane has only one raider normally;
                    # the native AI position selector requires a worthwhile
                    # multi-unit fight for automatic spiders/daemons.
                    setup.append(f'CreateUnit("unit-footman",{seat},'
                                 f'{{{base_x - sx * 4},{base_y + sy * 18}}})')
                    setup.append(f'CreateUnit("unit-raider",{enemy},'
                                 f'{{{base_x - sx * 2},{base_y + sy * 18}}})')
        if scenario == "technology" and race == "human":
            # A separate injured ally within cleric range makes the native
            # healing-availability probe legal without moving stat witnesses.
            setup.append(f'local researchPatient=CreateUnit("unit-footman",{seat},'
                         f'{{{base_x - sx * 7},{base_y + sy * 13}}})')
            setup.append('DamageUnit(-1,researchPatient,15)')
        if scenario == "magic":
            ally = "unit-archer" if race == "human" else "unit-grunt"
            setup.append(f'local wounded=CreateUnit({lua(ally)},{seat},'
                         f'{{{base_x + sx * 20},{base_y + sy * 12}}})')
            setup.append('DamageUnit(-1,wounded,15)')
            summoner = "unit-conjurer" if race == "human" else "unit-warlock"
            for offset in range(2):
                name = ("local autoCaster=" if race == "human" and
                        config.get("magicPreference") == "auto" and
                        config.get("magicSpell") in (
                            "spell-summon-elemental", "spell-summon-daemon")
                        and config["magicActor"] == summoner and offset == 1 else "")
                setup.append(f'{name}CreateUnit({lua(summoner)},{seat},'
                             f'{{{base_x + sx * (21 + offset)},{base_y + sy * (10 + offset * 2)}}})')
            frontliner = "unit-footman" if race == "human" else "unit-grunt"
            durable_enemy = "unit-raider" if race == "human" else "unit-knight"
            setup.append(f'CreateUnit({lua(frontliner)},{seat},'
                         f'{{{base_x + sx * 13},{base_y + sy * 21}}})')
            for x, y in ((14, 22), (17, 25)):
                setup.append(f'CreateUnit({lua(durable_enemy)},{enemy},'
                             f'{{{base_x + sx * x},{base_y + sy * y}}})')
            if race == "human":
                # Independent live encounters: an untouched first sorceress
                # shields a footman beside a raider, while Medivh's real
                # summoned spiders can slow a healthy mobile opponent away
                # from the conjurers' rain of fire and the artillery lane.
                for ally_x, enemy_x, lane_y in ((25, 26, 35), (-4, -3, 17)):
                    setup.append(f'CreateUnit("unit-footman",{seat},'
                                 f'{{{base_x + sx * ally_x},{base_y + sy * lane_y}}})')
                    setup.append(f'CreateUnit("unit-raider",{enemy},'
                                 f'{{{base_x + sx * enemy_x},{base_y + sy * lane_y}}})')
            if race == "orc":
                # Raise-dead requires an actual Die action, not a synthetic
                # corpse-looking unit; keep separate fresh casters for direct/auto.
                for x, y in ((24, 8), (26, 9)):
                    setup.append(f'CreateUnit("unit-necrolyte",{seat},'
                                 f'{{{base_x + sx * x},{base_y + sy * y}}})')
                    setup.append(f'local dying=CreateUnit("unit-footman",{enemy},'
                                 f'{{{base_x + sx * x},{base_y + sy * (y + 2)}}})')
                    setup.append('DamageUnit(-1,dying,9999)')
        if scenario == "magic" and race == "human":
            name = ("local autoCaster=" if config.get("magicPreference") == "auto"
                    and config.get("magicSpell") == "spell-summon-daemon"
                    and config["magicActor"] == "unit-medivh" else "")
            hero_x, hero_y = (
                (base_x + sx * 26, base_y + sy * 4)
                if focused_early_auto and config["magicActor"] == "unit-medivh"
                else (base_x - sx * 6, base_y + sy * 17))
            setup.append(f'{name}CreateUnit("unit-medivh",{seat},'
                         f'{{{hero_x},{hero_y}}})')
            setup.append(f'CreateUnit("unit-medivh",{seat},'
                         f'{{{base_x + sx * 19},{base_y + sy * 14}}})')
            setup.append(f'SetPlayerData({seat},"Allow","upgrade-spider","R")')
            setup.append(f'SetPlayerData({seat},"Allow","upgrade-daemon","R")')
        if (scenario == "magic" and config.get("magicPreference") == "auto"
            and config.get("magicSpell") in ("spell-summon-elemental", "spell-summon-daemon")
            and config["magicActor"] in ("unit-conjurer", "unit-warlock", "unit-medivh")):
            # Rebalanced summon cost is 100 mana (base spells.lua says 60).
            # Native casters begin at 64 and regenerate to 100 after ~2100
            # cycles. An opening skirmish is already gone by then. Bring
            # clustered, normally-stat'd opponents beside the real full-mana
            # caster. SpellBlizzard (the native AI position selector) scores
            # enemy priority minus allied priority within five tiles; adding
            # friendly frontliners here would cancel the opportunity.
            opponent = "unit-raider" if race == "human" else "unit-knight"
            setup.append(f'''AddTrigger(function()
   if GameCycle < 1920 then return false end
   if not AiUnitOnMap(autoCaster) then return true end
   return GetUnitVariable(autoCaster,"Mana") >= 100
end, function()
   if not AiUnitOnMap(autoCaster) then return false end
   local x = math.max(6, math.min(Map.Info.MapWidth - 7, GetUnitVariable(autoCaster,"PosX")))
   local y = math.max(6, math.min(Map.Info.MapHeight - 7, GetUnitVariable(autoCaster,"PosY")))
   for _, pos in ipairs({{{{3,2}},{{3,3}},{{4,2}}}}) do
      CreateUnit({lua(opponent)},{enemy},{{x+{sx}*pos[1],y+{sy}*pos[2]}})
   end
   return false
end)''')
        if scenario == "combat" and race == "human":
            setup.append(f'CreateUnit("unit-lothar",{seat},{{{base_x + sx * 3},{base_y + sy * 24}}})')
            setup.append(f'CreateUnit("unit-wounded-lothar",{seat},{{{base_x + sx * 4},{base_y + sy * 26}}})')
        if scenario == "combat" and race == "orc":
            setup.append(f'CreateUnit("unit-grizelda",{seat},{{{base_x + sx * 3},{base_y + sy * 24}}})')
            setup.append(f'CreateUnit("unit-garona",{seat},{{{base_x + sx * 4},{base_y + sy * 26}}})')
    if scenario == "cargo":
        # The native saved-unit loader sets both cargo amount and resource kind
        # before any AI callback; SetResourcesHeld alone leaves CurrentResource unset.
        for offset, resource_name in enumerate(("gold", "wood"), start=1):
            name = f"cargo_{resource_name}"
            setup.append(f'local {name}=CreateUnit({lua(worker)},{seat},'
                         f'{{{base_x + sx * offset},{base_y + sy * 9}}})')
            setup.append(f'Unit({name},{{"resources-held",100,'
                         f'"current-resource",{lua(resource_name)}}})')
    setup_script = "\n".join(setup)
    other_corners = ""
    initial_context = "\n"
    if scenario in ("economy-diverse", "match"):
        rivals = [(ex, base_y), (base_x, ey)]
        rival_players = [index for index in range(4) if index not in (seat, enemy)]
        if scenario == "economy-diverse":
            other_corners = "\n" + "\n".join(
                f'CreateUnit({lua("unit-" + opposite + "-town-hall")},{player},{{{x},{y}}})'
                for player, (x, y) in zip(rival_players, rivals))
        else:
            other_corners = "\n"
        if scenario == "match":
            other_corners += f'''
for p=0,3 do
   if p ~= {seat} then
      local x = (p == {enemy} or p == {rival_players[0]}) and {ex} or {base_x}
      local y = (p == {enemy} or p == {rival_players[1]}) and {ey} or {base_y}
      local dx, dy = x < {size // 2} and 1 or -1, y < {size // 2} and 1 or -1
      CreateUnit((p - {seat}) % 2 == 0 and {lua(hall)} or
         {lua("unit-" + opposite + "-town-hall")},p,{{x,y}})
      if {starting_roads} == 1 then CreateUnit("unit-road",15,{{x + dx * 4,y}}) end
      for i=1,{starting_workers} do
         local wx = i <= 3 and i or i <= 13 and i - 3 or i - 9
         local wy = i <= 3 and 5 or i <= 13 and 4 or 3
         CreateUnit((p - {seat}) % 2 == 0 and {lua(worker)} or
            {lua("unit-peon" if race == "human" else "unit-peasant")},p,
            {{x + dx * wx,y + dy * wy}})
      end
   end
end'''
        else:
            other_corners += f'''
for p=0,3 do
   if p ~= {seat} then
      local x = (p == {enemy} or p == {rival_players[0]}) and {ex} or {base_x}
      local y = (p == {enemy} or p == {rival_players[1]}) and {ey} or {base_y}
      for i=1,5 do
         local dx = i <= 3 and i or i - 3
         local dy = i <= 3 and 5 or 4
         CreateUnit({lua("unit-peon" if opposite == "orc" else "unit-peasant")},p,
            {{x + (x < {size // 2} and 1 or -1) * dx,
              y + (y < {size // 2} and 1 or -1) * dy}})
      end
      SetDiplomacy({seat},"enemy",p)
      SetDiplomacy(p,"enemy",{seat})
   end
end'''
        initial_context = '''
local initialUnits, initialPlayers = {}, {}
for _,slot in ipairs(GetUnits('any')) do
   initialUnits[#initialUnits + 1] = '{"owner":' .. GetUnitVariable(slot,"Player")
      .. ',"ident":' .. string.format("%q",GetUnitVariable(slot,"Ident"))
      .. ',"x":' .. GetUnitVariable(slot,"PosX")
      .. ',"y":' .. GetUnitVariable(slot,"PosY")
      .. ',"active":' .. (GetUnitVariable(slot,"Active") and 'true' or 'false')
      .. ',"held":' .. (tonumber(GetUnitVariable(slot,"ResourcesHeld")) or 0) .. '}'
end
for p=0,3 do
   local owned=0
   for _,slot in ipairs(GetUnits(p)) do
      if GetUnitVariable(slot,"Active") then owned=owned+1 end
   end
   initialPlayers[#initialPlayers + 1] = '{"player":' .. p
      .. ',"race":' .. string.format("%q",GetPlayerData(p,"RaceName"))
      .. ',"gold":' .. GetPlayerData(p,"Resources","gold")
      .. ',"wood":' .. GetPlayerData(p,"Resources","wood")
      .. ',"active_units":' .. owned .. '}'
end
local forestTiles=0
for y=0,Map.Info.MapHeight-1 do for x=0,Map.Info.MapWidth-1 do
   if GetTileTerrainHasFlag(x,y,'forest') then forestTiles=forestTiles+1 end
end end
print('{"type":"curriculum_initial_context","scenario":' .. string.format("%q",__SCENARIO_LUA__) .. ',"size":' .. Map.Info.MapWidth
   .. ',"forest_tiles":' .. forestTiles
   .. ',"players":[' .. table.concat(initialPlayers,',')
   .. '],"units":[' .. table.concat(initialUnits,',') .. ']}')
'''.replace("__SCENARIO_LUA__", lua(scenario))
    start_views = f"SetStartView(p, {base_x}, {base_y})"
    enemy_guards = (f'for i=1,3 do CreateUnit({lua("unit-grunt" if opposite == "orc" else "unit-footman")},'
                    f'{enemy},{{{ex} - {sx} * i,{ey - sy * 5}}}) end')
    if scenario in ("economy-diverse", "match"):
        # Full matches begin with workers only, and native opponents produce
        # their own forces. Diverse-economy fixtures retain their distant guards.
        enemy_guards = ("" if scenario == "match" else
                        f'for i=1,3 do CreateUnit({lua("unit-grunt" if opposite == "orc" else "unit-footman")},'
                        f'{enemy},{{{ex} - {sx} * i,{ey + sy * 3}}}) end')
        start_views = (f'SetStartView(p, (p == {seat} or p == {rival_players[1]}) and {base_x} or {ex}, '
                       f'(p == {seat} or p == {rival_players[0]}) and {base_y} or {ey})')
    # SaveGame replays the map BEFORE restoring saved GameCycle. The fresh
    # process alone sets this marker before RunMap; the loader never does.
    fresh_open = ('LoadTileModels("scripts/tilesets/forest.lua")\n'
                  'if War1gusCurriculumPrepareFreshMap == true then\n'
                  if scenario in ("cancellation", "control") else "")
    fresh_close = "end\n" if scenario in ("cancellation", "control") else ""
    tile_models = "" if fresh_close else 'LoadTileModels("scripts/tilesets/forest.lua")'
    # The map's queued Lua SetDiplomacy does not establish hostility during
    # map loading. The engine applies its native free-for-all diplomacy after
    # loading the SMS, when all four active players and units already exist.
    match_game_type = ("GameSettings.GameType=SettingsGameTypeFreeForAll"
                       if scenario == "match" else "")
    opponent_ai = {"classic": "wc1-land-attack", "passive": "wc1-passive"}[
        config.get("opponentAiType", "classic")]
    diplomacy_script = ("" if scenario == "match" else
                        f'SetDiplomacy({seat},"enemy",{enemy})\n'
                        f'SetDiplomacy({enemy},"enemy",{seat})\n')
    script = fresh_open + f'''for p=0,3 do
   {start_views}
   SetPlayerData(p, "RaceName", (p == {seat} or {lua(scenario == "match")} and (p - {seat}) % 2 == 0) and {lua(race)} or {lua(opposite)})
   SetPlayerData(p, "Resources", "gold", {config["initialGold"]})
   SetPlayerData(p, "Resources", "wood", {config["initialWood"]})
   if {lua(scenario == "match")} then
      SetAiType(p, p == {seat} and "war1gus-ai" or {lua(opponent_ai)})
   elseif p ~= {enemy} then SetAiType(p, p == {seat} and "war1gus-ai" or "ai-passive") end
end
{f'SetThisPlayer({seat})' if scenario == "match" else ''}
{tile_models}
for y=0,{size - 1} do for x=0,{size - 1} do SetTile(80,x,y,0) end end
{wood_script}
if MapUnitsInit ~= nil then MapUnitsInit() end
{mine_script}
{f'CreateUnit("unit-road",15,{{{base_x + sx * 4},{base_y}}})' if scenario != "match" or starting_roads == 1 else ""}
{setup_script}
local actualPrimaryWorkers=0
for i=1,{min(starting_workers, 3)} do
   local worker=CreateUnit({lua(worker)},{seat},{{{base_x} + {sx} * i,{base_y + sy * 5}}})
   if worker and GetUnitVariable(worker,"Active") then actualPrimaryWorkers=actualPrimaryWorkers+1 end
end
for i=4,{min(starting_workers, 13)} do
   local worker=CreateUnit({lua(worker)},{seat},{{{base_x} + {sx} * (i-3),{base_y + sy * 4}}})
   if worker and GetUnitVariable(worker,"Active") then actualPrimaryWorkers=actualPrimaryWorkers+1 end
end
for i=14,{starting_workers} do
   local worker=CreateUnit({lua(worker)},{seat},{{{base_x} + {sx} * (i-9),{base_y + sy * 3}}})
   if worker and GetUnitVariable(worker,"Active") then actualPrimaryWorkers=actualPrimaryWorkers+1 end
end
local actualOwnedWorkers=0
for _,slot in ipairs(GetUnits({seat})) do
   if GetUnitVariable(slot,"Active") and GetUnitVariable(slot,"Ident")=={lua(worker)} then
      actualOwnedWorkers=actualOwnedWorkers+1
   end
end
print('{{"type":"curriculum_workers","player":{seat},'
   .. '"requested_primary":{starting_workers},'
   .. '"actual_primary":' .. actualPrimaryWorkers
   .. ',"actual_owned":' .. actualOwnedWorkers .. '}}')
{"" if scenario == "match" else f'CreateUnit({lua("unit-" + opposite + "-town-hall")},{enemy},{{{ex},{ey}}})'}
{enemy_guards}{other_corners}
if {lua(scenario in ('magic', 'combat'))} then
   CreateUnit({lua('unit-grunt' if opposite == 'orc' else 'unit-footman')},{enemy},
      {{{base_x + sx * 9},{base_y + sy * 25}}})
end
if {lua(scenario == 'combat')} then
   CreateUnit({lua('unit-grunt' if opposite == 'orc' else 'unit-footman')},{enemy},
      {{{base_x + sx * 10},{base_y + sy * 9}}})
end
{diplomacy_script}{initial_context}assert(preferences.RebalancedStats, "curriculum requires rebalanced game rules")
print('{{"type":"curriculum_rules","rebalanced_stats":true}}')
print('{{"type":"curriculum_rng_config","layout_seed":{seed},'
   .. '"lua_seed":{config["simulationSeed"]},'
   .. '"native_init_seed":{NATIVE_INIT_SEED},"native_mode":"InitSyncRand-fixed"}}')
{match_game_type}
dofile({lua(str(PACKAGE / 'curriculum.lua'))})
War1gusCurriculumInstall({lua(config)})
''' + fresh_close
    (directory / "curriculum.sms").write_text(script)
    return map_path


def checkpoint_digest(path: Path) -> str:
    with path.open("rb") as checkpoint:
        return hashlib.file_digest(checkpoint, "sha256").hexdigest()


def curriculum_identity(mode: str, checkpoint_sha256: str) -> dict:
    identity = {"checkpoint_sha256": checkpoint_sha256,
                "selection": "greedy" if mode == "evaluate" else "teacher",
                "mode": "league-evaluate" if mode == "evaluate" else "demonstration-collection",
                "read_only": True, "eval_training_mixture": False,
                "rebalanced_stats": True,
                "required_checkpoint_version": MANIFEST["learning_contract"]["checkpoint_version"]}
    if mode == "collect":
        identity["checkpoint_used_for_inference"] = False
    return identity

def prefix_handoff_receipt(events: list[dict], player: int, threshold: int) -> dict:
    """Validate ordered native Lua model-step receipts before trusting teacher labels."""
    steps = [(index, event) for index, event in enumerate(events)
             if event.get("type") == "war1gus-ai.prefix-step"]
    handoffs = [(index, event) for index, event in enumerate(events)
                if event.get("type") == "war1gus-ai.prefix-handoff"]
    terminal = [(index, event) for index, event in enumerate(events)
                if event.get("type") == "curriculum_end"]
    reason = None
    if len(handoffs) > 1:
        reason = "duplicate-handoff"
    elif not steps:
        reason = ("model-unavailable" if any(
            event.get("type") == "war1gus-ai.lifecycle" and
            event.get("event") == "processor-unavailable" for event in events)
            else "no-model-steps")
    elif not handoffs:
        reason = "early-terminal" if terminal else "missing-handoff"
    elif any(index >= handoffs[0][0] for index, _ in steps):
        reason = "model-step-after-handoff"
    elif not terminal or terminal[0][0] <= handoffs[0][0]:
        reason = "early-terminal"
    else:
        handoff = handoffs[0][1]
        valid_steps = all(
            event.get("player") == player and event.get("origin") == "model" and
            type(event.get("cycle")) is int and type(event.get("sequence")) is int and
            0 <= event["sequence"] < 2**32 and
            event.get("stage") in ("actor", "action", "entity", "x", "y") and
            type(event.get("selection")) is int and event["selection"] >= 0
            for _, event in steps)
        if not valid_steps:
            reason = "invalid-model-step-receipt"
        elif (handoff.get("player") != player or
              handoff.get("origin") != "model-to-teacher" or
              handoff.get("stage") != "actor" or handoff.get("root") is not True or
              handoff.get("pending_free") is not True or
              handoff.get("threshold") != threshold or
              type(handoff.get("cycle")) is not int or handoff["cycle"] < threshold or
              handoff["cycle"] < steps[-1][1]["cycle"] or
              handoff.get("model_steps") != len(steps) or
              handoff.get("last_sequence") != steps[-1][1]["sequence"]):
            reason = "invalid-root-handoff-receipt"

    return {"valid": reason is None, "reason": reason, "model_step_count": len(steps),
            "handoff_index": handoffs[0][0] if reason is None else None,
            "handoff_cycle": handoffs[0][1].get("cycle") if reason is None else None,
            "handoff_player": player if reason is None else None,
            "handoff_origin": "model-to-teacher" if reason is None else None}

def prefix_model_audit(events: list[dict], model_events: list[dict],
                       checkpoint: Path, player: int, receipt: dict) -> str | None:
    """Demand genuine greedy requests and the native outcome's drained end."""
    if not receipt["valid"]:
        return receipt["reason"]
    if not any(event.get("type") == "league_configuration" and
               event.get("snapshot_override") == str(checkpoint) and
               event.get("action_selection") == "greedy" and
               event.get("read_only") is True for event in model_events):
        return "greedy-checkpoint-not-loaded"
    if sum(event.get("type") == "network_request" and
           event.get("request_kind") == "step" and
           event.get("player") == player for event in model_events) < receipt["model_step_count"]:
        return "model-step-request-missing"
    handoff = events[receipt["handoff_index"]]
    expected_sequence = (handoff["last_sequence"] + 1) % 2**32
    outcomes = [event.get("outcome") for event in events
                if event.get("type") == "curriculum_end"]
    if (len(outcomes) != 1 or
        not any(event.get("type") == "war1gus-ai.lifecycle" and
                event.get("player") == player and event.get("event") == outcomes[0]
                for event in events)):
        return "native-terminal-not-delivered"
    if (not any(event.get("type") == "network_request" and
                event.get("request_kind") == "end" and event.get("player") == player and
                event.get("sequence") == expected_sequence for event in model_events) or
        not any(event.get("type") == "reward_decomposition" and
                event.get("session_id") == player and event.get("sequence") == expected_sequence and
                event.get("terminal") is True for event in model_events) or
        not any(event.get("type") == "episode_finalized" and
                event.get("player") == player and event.get("sequence") == expected_sequence and
                event.get("trained") is False for event in model_events) or
        not model_events or model_events[-1].get("type") != "server_stop"):
        return "model-terminal-not-drained"
    return None


def overlay_runtime(source: Path, directory: Path) -> Path:
    target = directory / "data.War1gus"
    # The selected policy binary lives outside this overlay. Match sync-runtime's
    # package boundary rather than duplicating installed Julia bundles/checkpoints.
    package_parent = source / "scripts" / "ai"
    shutil.copytree(
        source, target, copy_function=shutil.copy2, symlinks=True,
        ignore=lambda path, names: ("war1gus",) if Path(path) == package_parent else (),
    )
    subprocess.run(
        ["cmake", f"-DWAR1GUS_SOURCE_DIR={ROOT}", f"-DWAR1GUS_DATA_DIR={target}",
         "-P", str(ROOT / "cmake/sync-runtime.cmake")],
        check=True, env={key: value for key, value in os.environ.items() if key != "LD_LIBRARY_PATH"},
    )
    return target


def parse_events(lines) -> list[dict]:
    result = []
    for line in lines:
        try:
            event = json.loads(line)
            if isinstance(event, dict) and isinstance(event.get("type"), str):
                result.append(event)
        except json.JSONDecodeError:
            pass
    return result


ORDER_ACTIONS = {"stop": 1, "stand-ground": 2, "follow": 3, "move": 5,
                 "attack": 6, "attack-ground": 7, "patrol": 16,
                 "repair": 19, "return-goods": 20}
DAMAGING_SPELLS = {"spell-rain-of-fire", "spell-poison-cloud", "spell-hail",
                   "spell-poison"}


def order_observed(verb: str, publication: dict, effect: dict) -> bool:
    if verb in ("move", "explore"):
        return (effect.get("type") == "actor_effect"
                and all(field in effect for field in ("before_x", "before_y", "after_x", "after_y"))
                and (effect["before_x"], effect["before_y"]) !=
                (effect["after_x"], effect["after_y"]))
    if verb == "repair":
        return (effect.get("type") == "actor_effect"
                and all(field in effect for field in ("before_hp", "after_hp"))
                and effect["after_hp"] > effect["before_hp"])
    if effect.get("type") != "order_effect":
        return False
    if verb == "stop":
        return (isinstance(effect.get("before_action"), int)
                and effect["before_action"] != 1 and effect.get("after_action") == 1)
    return effect.get("after_action") == ORDER_ACTIONS.get(verb, -1)


def match_starting_roster(context: dict, workers: int, roads: int) -> dict:
    """Check the actual native opening, not just the generator's requested units."""
    players = context.get("players", [])
    units = context.get("units", [])
    active = [unit for unit in units if unit.get("active") is True]
    road_units = [unit for unit in units if unit.get("ident") == "unit-road"]
    forces = []
    for player in players:
        seat, race = player.get("player"), player.get("race")
        hall = f"unit-{race}-town-hall"
        worker = "unit-peon" if race == "orc" else "unit-peasant"
        owned = [unit for unit in active if unit.get("owner") == seat]
        forces.append({
            "player": seat, "race": race,
            "observed_halls": sum(unit.get("ident") == hall for unit in owned),
            "observed_workers": sum(unit.get("ident") == worker for unit in owned),
            "observed_other_units": sum(unit.get("ident") not in (hall, worker)
                                        for unit in owned),
        })
    valid = (len(forces) == 4 and {force["player"] for force in forces} == set(range(4))
             and all(force["observed_halls"] == 1 and
                     force["observed_workers"] == workers and
                     force["observed_other_units"] == 0 and
                     players[index].get("active_units") == workers + 1
                     for index, force in enumerate(forces))
             and len(road_units) == 4 * roads
             and all(unit.get("owner") == 15 and unit.get("active") is True and
                     isinstance(unit.get("x"), int) and isinstance(unit.get("y"), int)
                     for unit in road_units))
    return {
        "requested_workers_per_force": workers,
        "requested_neutral_roads_per_force": roads,
        "forces": forces,
        "observed_neutral_roads": [{"x": unit["x"], "y": unit["y"]}
                                   for unit in road_units
                                   if unit.get("owner") == 15 and unit.get("active") is True],
        "valid": valid,
    }


def report(events: list[dict], race: str, mode: str, output: Path | None,
           model_identity: dict | None = None, completed: bool = False,
           publication_cycle: int | None = None, proof_verb: str | None = None,
           expected_player: int | None = None, initial_resources: dict | None = None,
           map_size: int | None = None, seeds: dict | None = None,
           initial_workers: dict | None = None, publication_event: dict | None = None,
           learning_contract: dict | None = None, prepared: dict | None = None,
           executed_batches: list[dict] | None = None,
           initial_context: dict | None = None,
           collection_metadata: dict | None = None,
           opponent_ai_type: str = "classic") -> dict:
    specs = capabilities(race)
    roster = MANIFEST["normal_races"][race]
    by_type = defaultdict(list)
    event_positions = {}
    for position, event in enumerate(events):
        by_type[event.get("type")].append(event)
        event_positions[id(event)] = position
    effects = {event["key"] for event in by_type["capability_effect"] + by_type["terrain_effect"]
               if "key" in event}
    publications = [event for event in by_type["war1gus-ai.publish"] if event.get("published") is True]
    actor_changes = by_type["actor_effect"] + by_type["order_effect"]
    restored = by_type["curriculum_restore_ready"]
    prepared_valid = (prepared is not None and len(restored) == 1 and
                      restored[0].get("teacher_hooks") is False and
                      all(restored[0].get(field) == prepared.get(field) for field in
                          ("player", "builder", "foundation", "trainer", "researcher",
                           "building_ident", "trainee", "upgrade", "x", "y",
                           "cycle", "gold", "wood", "slots", "builder_contained")))

    def within(start: int, event: dict, duration: int = 3000) -> bool:
        return isinstance(event.get("cycle"), int) and 0 <= event["cycle"] - start <= duration

    def executed_cancellation(publication: dict, receipt: dict) -> bool:
        if prepared is None or not executed_batches:
            return False
        matching = [batch for batch in executed_batches
                    if (type(publication.get("sequence")) is int
                        and batch["sequence"] == publication["sequence"]
                        and batch["player"] == publication.get("player")
                        and batch["actor"] == publication.get("actor")
                        and batch["verb"] == publication.get("verb")
                        and prepared["cycle"] < publication["cycle"] <=
                            batch["cycle"] <= receipt["cycle"])]
        if len(matching) != 1:
            return False
        execution = matching[0]
        # A queued duplicate may be published yet fail validation when the
        # earlier batch executes. Demand one exact executed decision identity.
        if (sum(other.get("type") == "war1gus-ai.publish"
                and other.get("published") is True
                and other.get("sequence") == execution["sequence"]
                and other.get("player") == execution["player"]
                and other.get("actor") == execution["actor"]
                and other.get("verb") == execution["verb"]
                and prepared["cycle"] < other.get("cycle", -1) <= execution["cycle"]
                for other in events) != 1):
            return False
        return not any(batch["actor"] == execution["actor"]
                       and batch["player"] == execution["player"]
                       and batch is not execution
                       and execution["cycle"] <= batch["cycle"] <= receipt["cycle"]
                       for batch in executed_batches)

    def spent(start: int, end: int) -> bool:
        return any(start <= event["cycle"] <= end for event in by_type["resource_spend"])

    def active_job(publication: dict, action: int, completed: dict) -> bool:
        # The command must start a new producer job; queued jobs on an already
        # active producer cannot be assigned to a particular training order.
        actor, cycle = publication.get("actor"), publication["cycle"]
        completed_cycle = completed["cycle"]
        start_position, end_position = event_positions[id(publication)], event_positions[id(completed)]
        if end_position <= start_position:
            return False
        if publication.get("actor_current_action") == action:
            return False
        transitions = [event for event in by_type["order_effect"]
                       if event.get("actor") == actor and
                       start_position < event_positions[id(event)] <= end_position]
        starts = [event for event in transitions
                  if event.get("after_action") == action and
                  event.get("before_action") != action and within(cycle, event, 128)]
        if len(starts) != 1:
            return False
        start = starts[0]
        if any(other.get("actor") == actor and
               start_position < event_positions[id(other)] <= end_position
               for other in publications):
            return False
        if any(effect.get("target") == actor and
               start_position < event_positions[id(effect)] <= end_position
               and (effect.get("field") == "Ident" and effect.get("before") != effect.get("after")
                    or effect.get("field") == "HitPoints" and effect.get("after", 1) <= 0)
               for effect in by_type["unit_effect"]):
            return False
        exits = [event for event in transitions
                 if event_positions[id(event)] > event_positions[id(start)]]
        return (len(exits) <= 1 and
                (not exits or exits[0].get("before_action") == action
                 and exits[0].get("after_action") == 1
                 and completed_cycle - exits[0]["cycle"] <= 128))

    def ambiguous_research_publication(publication: dict, completed: dict) -> bool:
        """Do not assign a shared upgrade effect to overlapping model jobs."""
        position = event_positions[id(publication)]
        end_position = event_positions[id(completed)]
        for other in publications:
            if (other is publication or other.get("verb") != "research" or
                other.get("argument_value") != publication.get("argument_value") or
                other.get("player") != publication.get("player")):
                continue
            other_position = event_positions[id(other)]
            if other_position >= end_position:
                continue
            if other_position > position:
                return True
            # A receipt has no publication/sequence ID. A prior idle producer
            # must have entered research before its matching native cancellation
            # receipt can disambiguate a later attempt at the same upgrade.
            if not any(
                receipt.get("actor") == other.get("actor") and
                other.get("actor_current_action") != 12 and
                receipt.get("owner") == publication.get("player") and
                receipt.get("ident") == publication.get("argument_value") and
                other_position < event_positions[id(receipt)] < position and
                any(entry.get("actor") == other.get("actor") and
                    entry.get("before_action") != 12 and
                    entry.get("after_action") == 12 and
                    other_position < event_positions[id(entry)] <
                    event_positions[id(receipt)] and
                    within(other["cycle"], entry, 128)
                    for entry in by_type["order_effect"]) and
                not any(birth.get("slot") == other.get("actor") and
                        other_position < event_positions[id(birth)] <=
                        event_positions[id(receipt)]
                        for birth in by_type["unit_birth"]) and
                not any(change.get("target") == other.get("actor") and
                        other_position < event_positions[id(change)] <=
                        event_positions[id(receipt)] and
                        (change.get("field") == "Ident" and
                         change.get("before") != change.get("after") or
                         change.get("field") == "HitPoints" and
                         change.get("after", 1) <= 0)
                        for change in by_type["unit_effect"])
                for receipt in by_type["research-cancelled"]
            ):
                return True
        return False

    def completed_research_job(publication: dict, completed: dict) -> bool:
        """Link a later Allow snapshot to an already completed native research job."""
        actor = publication.get("actor")
        start_position = event_positions[id(publication)]
        end_position = event_positions[id(completed)]
        if (publication.get("actor_current_action") == 12 or
            completed.get("before") != "A" or completed.get("after") != "R" or
            end_position <= start_position):
            return False
        for exit_event in by_type["order_effect"]:
            exit_position = event_positions[id(exit_event)]
            if (exit_event.get("actor") != actor or
                exit_event.get("before_action") != 12 or
                exit_event.get("after_action") != 1 or
                not start_position < exit_position < end_position or
                not within(exit_event["cycle"], completed, RESEARCH_SNAPSHOT_CADENCE) or
                not active_job(publication, 12, exit_event)):
                continue
            # Completion belongs to this producer only while the original
            # research job is active. Later jobs (including cancellations of
            # those jobs) cannot undo a completed research upgrade.
            if any(other.get("actor") == actor and
                   other.get("published") is True and
                   other.get("verb") == "cancel-research" and
                   start_position < event_positions[id(other)] <= exit_position
                   for other in by_type["war1gus-ai.publish"]):
                continue
            if any(event.get("slot") == actor and
                   start_position < event_positions[id(event)] <= exit_position
                   for event in by_type["unit_birth"]):
                continue
            if any(event.get("unit") == actor and
                   start_position < event_positions[id(event)] <= exit_position
                   for event in by_type["unit_spawn_effect"]):
                continue
            if any(event.get("target") == actor and
                   start_position < event_positions[id(event)] <= exit_position and
                   (event.get("field") == "Ident" and event.get("before") != event.get("after")
                    or event.get("field") == "HitPoints" and event.get("after", 1) <= 0)
                   for event in by_type["unit_effect"]):
                continue
            if publication.get("actor_ident") is not None and any(
                event.get("actor") == actor and
                event.get("actor_ident") != publication["actor_ident"] and
                start_position < event_positions[id(event)] <= exit_position
                for event in by_type["war1gus-ai.construction"]
            ):
                continue
            return True
        return False


    def spell_executions(publication: dict, spell: str, automatic: bool) -> list[dict]:
        cycle = publication["cycle"]
        return [event for event in by_type["execution_spell"]
                if within(cycle, event) and event.get("actor") == publication.get("actor")
                and event.get("spell") == spell and event.get("automatic") is automatic
                and (publication.get("argument_target") is None or
                     event.get("target") == publication["argument_target"])
                and (publication.get("argument_x") is None or
                     (event.get("x"), event.get("y")) ==
                     (publication["argument_x"], publication.get("argument_y")))]

    def spell_result(spec: dict, publication: dict, execution: dict) -> bool:
        kind = spec.get("effect_kind", spec["kind"])
        ident = spec.get("effect_id", spec["id"])
        target = execution.get("target")
        if kind == "enemy_hp":
            return any(hit.get("actor") == publication.get("actor")
                       and hit.get("amount", 0) > 0 and within(execution["cycle"], hit)
                       and (target is not None and target >= 0 and
                            execution.get("spell") != "spell-hail" and hit.get("target") == target
                            or (target in (None, -1) or execution.get("spell") == "spell-hail")
                            and isinstance(hit.get("x"), int) and isinstance(hit.get("y"), int)
                            and isinstance(execution.get("x"), int) and isinstance(execution.get("y"), int)
                            and max(abs(hit["x"] - execution["x"]), abs(hit["y"] - execution["y"])) <=
                            (2 if execution.get("spell") == "spell-hail" else 4))
                       and publication.get("actor_current_action") not in (6, 7)
                       and not any(order.get("actor") == publication.get("actor")
                                   and order.get("after_action") in (6, 7)
                                   and order.get("cycle", -1) <= hit["cycle"]
                                   for order in actor_changes)
                       and not any(other.get("actor") == publication.get("actor")
                                   and other.get("verb") in ("attack", "attack-ground")
                                   and other.get("cycle", -1) <= hit["cycle"] for other in publications)
                       and [other_spell for other_spell in by_type["execution_spell"]
                            if other_spell.get("actor") == publication.get("actor")
                            and other_spell.get("spell") in DAMAGING_SPELLS
                            # Hail missiles persist up to 628 cycles after cast.
                            and publication["cycle"] - 628 <= other_spell.get("cycle", -1) <=
                            hit["cycle"]] == [execution]
                       and any(effect.get("type") == "unit_effect"
                               and effect.get("target") == hit.get("target")
                               and effect.get("owner") != publication.get("player")
                               and effect.get("field") == "HitPoints"
                               and effect.get("after", 0) < effect.get("before", 0)
                               and within(hit["cycle"], effect, 128) for effect in by_type["unit_effect"])
                       for hit in by_type["execution_damage"])
        if kind in ("own_hp", "enemy_status", "own_status"):
            field = "HitPoints" if kind == "own_hp" else ident
            return any(effect.get("type") == "unit_effect" and effect.get("target") == target
                       and effect.get("field") == field and within(execution["cycle"], effect)
                       and effect["after"] > effect["before"]
                       and (kind.startswith("enemy_") and effect.get("owner") != publication.get("player")
                            or kind.startswith("own_") and effect.get("owner") == publication.get("player"))
                       for effect in by_type["unit_effect"])
        if kind == "unit":
            return any(event.get("type") == "unit_spawn_effect" and event.get("actor") == publication.get("actor")
                       and event.get("ident") == ident and event.get("owner") == publication.get("player")
                       and within(execution["cycle"], event) for event in by_type["unit_spawn_effect"])
        return False

    def created(spec: dict, publication: dict) -> bool:
        cycle = publication["cycle"]
        first_hall = spec["verb"] == "build-at" and spec.get("argument") == roster["first_hall"]
        produced = spec.get("argument", spec["id"]) if first_hall else spec["id"]
        for birth in by_type["unit_spawn_effect"]:
            if (birth.get("ident") != produced or birth.get("owner") != publication.get("player")
                or birth.get("cycle", -1) < cycle):
                continue
            if spec["verb"] == "train":
                if birth.get("actor") == publication.get("actor") and active_job(
                    publication, 10, birth
                ):
                    return True
                continue
            if spec["verb"] == "build-at":
                if (birth.get("x"), birth.get("y")) != (
                    publication.get("argument_x"), publication.get("argument_y")):
                    continue
                if not active_job(publication, 17, birth):
                    continue
                if not any(start.get("actor") == publication.get("actor")
                           and start.get("unit") == birth.get("unit")
                           and start.get("ident") == produced
                           and (start.get("x"), start.get("y")) ==
                           (publication.get("argument_x"), publication.get("argument_y"))
                           and cycle <= start.get("cycle", -1) <= birth["cycle"]
                           for start in by_type["construction_start_effect"]):
                    continue
                if first_hall and (
                    not spent(cycle, birth["cycle"]) or
                    not any(change.get("field") == "Ident"
                            and change.get("target") == birth.get("unit")
                            and change.get("before") == produced and change.get("after") == spec["id"]
                            and within(birth["cycle"], change) for change in by_type["unit_effect"])
                ):
                    continue
                return True
        return False

    def linked(spec: dict, not_before: int = 0, focus: int | None = publication_cycle) -> bool:
        for publication in publications:
            if (publication.get("verb") != spec["verb"] or publication.get("cycle", -1) < not_before
                or focus is not None and publication.get("cycle") != focus
                or publication_event is not None and publication is not publication_event):
                continue
            cycle = publication["cycle"]
            requested = spec.get("argument", spec["id"])
            if spec["kind"] in ("actor_order", "owned_actor"):
                if spec["kind"] == "owned_actor" and publication.get("actor_ident") != spec["id"]:
                    continue
                if spec["verb"] in ("cancel-training", "cancel-research"):
                    role, action, kind, argument = (
                        ("trainer", 10, "training-cancelled", "trainee")
                        if spec["verb"] == "cancel-training" else
                        ("researcher", 12, "research-cancelled", "upgrade"))
                    if (not prepared_valid or publication.get("actor") != prepared[role]
                        or publication.get("player") != prepared["player"]
                        or publication.get("actor_current_action") != action
                        or publication.get("actor_ident") !=
                           ("unit-" + race + "-town-hall" if role == "trainer"
                            else "unit-" + race + "-blacksmith")):
                        continue
                    for receipt in by_type[kind]:
                        if (receipt.get("actor") != publication["actor"]
                            or receipt.get("owner") != publication["player"]
                            or receipt.get("ident") != prepared[argument]
                            or type(receipt.get("progress")) is not int
                            or receipt["progress"] <= 0
                            or not all(type(receipt.get(field)) is int and
                                       receipt[field] >= 0 for field in
                                       ("refund_gold", "refund_wood"))
                            or not receipt["refund_gold"] + receipt["refund_wood"] > 0
                            or not within(cycle, receipt, 128)
                            or event_positions[id(receipt)] <= event_positions[id(publication)]
                            or not executed_cancellation(publication, receipt)):
                            continue
                        return True
                    continue
                if spec["verb"] == "cancel-build":
                    if publication.get("actor_current_action") != 13:
                        continue
                    for cancellation in by_type["construction-cancelled"]:
                        if (cancellation.get("actor") != publication.get("actor")
                            or cancellation.get("unit") != publication.get("actor")
                            or cancellation.get("owner") != publication.get("player")
                            or not within(cycle, cancellation)
                            or event_positions[id(cancellation)] <= event_positions[id(publication)]):
                            continue
                        if prepared is not None and (
                            not prepared_valid or publication.get("actor") != prepared["foundation"]
                            or cancellation.get("ident") != prepared["building_ident"]
                            or cancellation.get("x") != prepared["x"]
                            or cancellation.get("y") != prepared["y"]
                            or not all(type(cancellation.get(field)) is int and
                                       cancellation[field] >= 0 for field in
                                       ("refund_gold", "refund_wood"))
                            or cancellation["refund_gold"] + cancellation["refund_wood"] <= 0):
                            continue
                        if prepared_valid:
                            if (not executed_cancellation(publication, cancellation)
                                or any(spawn.get("unit") == cancellation["unit"]
                                       and event_positions[id(publication)] <
                                       event_positions[id(spawn)] <
                                       event_positions[id(cancellation)]
                                       for spawn in by_type["unit_spawn_effect"])):
                                continue
                            return True
                        starts = [start for start in by_type["construction_start_effect"]
                                  if start.get("unit") == cancellation["unit"] and
                                  event_positions[id(start)] < event_positions[id(publication)]]
                        if not starts:
                            continue
                        origin = starts[-1]
                        if (origin.get("ident") != cancellation.get("ident") or
                            origin.get("owner") != cancellation.get("owner") or
                            (origin.get("x"), origin.get("y")) !=
                            (cancellation.get("x"), cancellation.get("y"))):
                            continue
                        if any(spawn.get("unit") == cancellation["unit"] and
                               event_positions[id(origin)] < event_positions[id(spawn)] <=
                               event_positions[id(cancellation)]
                               for spawn in by_type["unit_spawn_effect"]):
                            continue
                        # The native event is emitted only after Remove+UnitLost.
                        return True
                    continue
                if spec["verb"] == "return-goods":
                    if publication.get("actor_resources_held", 0) > 0 and any(
                        deposit.get("actor") == publication.get("actor")
                        and deposit.get("player") == publication.get("player")
                        and deposit.get("amount", 0) > 0 and within(cycle, deposit)
                        for deposit in by_type["resource_deposit_effect"]
                    ):
                        return True
                    continue
                for effect in actor_changes:
                    if (not within(cycle, effect) or
                        event_positions[id(effect)] <= event_positions[id(publication)]):
                        continue
                    if spec["verb"] == "repair":
                        if effect.get("actor") != publication.get("argument_target") or not order_observed(
                            "repair", publication, effect):
                            continue
                        if not any(order.get("actor") == publication.get("actor") and
                                   order.get("after_action") == 19 and within(cycle, order)
                                   for order in by_type["order_effect"]):
                            continue
                    elif effect.get("actor") != publication.get("actor") or not order_observed(
                        spec["verb"], publication, effect
                    ):
                        continue
                    if spec["verb"] == "follow":
                        # Order acceptance alone is not a formation example.
                        # The distinct leader and this escort must both move
                        # after the native Follow transition, with no later
                        # publication replacing the escort's order.
                        order_position = event_positions[id(effect)]
                        leader = publication.get("argument_target")
                        movement = [change for change in by_type["actor_effect"]
                                    if change.get("actor") == publication.get("actor")
                                    and change.get("after_action") == ORDER_ACTIONS["follow"]
                                    and order_position < event_positions[id(change)]
                                    and within(cycle, change, 512)
                                    and (change.get("before_x"), change.get("before_y")) !=
                                        (change.get("after_x"), change.get("after_y"))]
                        if leader == publication.get("actor") or not any(
                            not any(other.get("actor") == publication.get("actor")
                                    and event_positions[id(publication)] <
                                    event_positions[id(other)] <= event_positions[id(step)]
                                    for other in publications)
                            and any(order_position < event_positions[id(change)] <=
                                    event_positions[id(step)]
                                    and change.get("actor") == leader
                                    and (change.get("before_x"), change.get("before_y")) !=
                                        (change.get("after_x"), change.get("after_y"))
                                    for change in by_type["actor_effect"])
                            for step in movement
                        ):
                            continue
                    if spec["verb"] in ("move", "explore"):
                        movement_position = event_positions[id(effect)]
                        if any(other.get("actor") == publication.get("actor")
                               and event_positions[id(publication)] <
                               event_positions[id(other)] <= movement_position
                               for other in publications):
                            continue
                    if spec["verb"] == "explore":
                        # Exposed Explore dispatches point-targeted CommandMove,
                        # not native autonomous exploration (action 18).
                        entered_move = any(order.get("actor") == publication.get("actor")
                                           and order.get("after_action") == 5
                                           and event_positions[id(publication)] <
                                           event_positions[id(order)] <= movement_position
                                           for order in by_type["order_effect"])
                        arrived = (isinstance(publication.get("argument_x"), int)
                                   and isinstance(publication.get("argument_y"), int)
                                   and (effect["after_x"], effect["after_y"]) ==
                                   (publication["argument_x"], publication["argument_y"]))
                        if not (entered_move or arrived):
                            continue
                    if spec["verb"] in ("attack", "attack-ground"):
                        # A later accepted native order (including the same
                        # attack reissued against the same target) owns its
                        # own hits. Rejected publications do not supersede
                        # the current attack. Keep the full prefix history.
                        if not any(hit.get("amount", 0) > 0
                                   and hit.get("actor") == publication.get("actor")
                                   and within(cycle, hit)
                                   and event_positions[id(hit)] > event_positions[id(effect)]
                                   and not any(
                                       other.get("actor") == publication.get("actor")
                                       and other.get("player") == publication.get("player")
                                       and event_positions[id(publication)] <
                                       event_positions[id(other)] <= event_positions[id(hit)]
                                       for other in publications)
                                   and (spec["verb"] != "attack" or
                                        hit.get("target") == publication.get("argument_target"))
                                   and (spec["verb"] != "attack-ground" or
                                        (isinstance(hit.get("x"), int) and
                                         isinstance(hit.get("y"), int) and
                                         isinstance(publication.get("argument_x"), int) and
                                         isinstance(publication.get("argument_y"), int) and
                                         max(abs(hit["x"] - publication["argument_x"]),
                                             abs(hit["y"] - publication["argument_y"])) <= 2))
                                   for hit in by_type["execution_damage"]):
                            continue
                    return True
                continue
            if spec["kind"] == "autocast":
                if publication.get("argument_value") == requested and any(
                    spell_result(spec, publication, execution) for execution in
                    spell_executions(publication, requested, True)
                ):
                    return True
                continue
            if spec["kind"] != "resource" and requested not in (
                publication.get("argument_value"), publication.get("argument_type"),
                publication.get("argument_spell")
            ):
                continue
            if spec["kind"] == "road":
                if any(start.get("actor") == publication.get("actor") and
                       start.get("ident") == "unit-road" and start.get("cycle", -1) >= cycle
                       and (start.get("x"), start.get("y")) ==
                       (publication.get("argument_x"), publication.get("argument_y"))
                       and any(spawn.get("unit") == start.get("unit") and
                               spawn.get("ident") == "unit-road" and spawn.get("owner") == 15
                               and (spawn.get("x"), spawn.get("y")) ==
                               (publication.get("argument_x"), publication.get("argument_y"))
                               and start["cycle"] <= spawn.get("cycle", -1)
                               and active_job(publication, 17, spawn)
                               and spent(cycle, spawn["cycle"]) for spawn in by_type["unit_spawn_effect"])
                       for start in by_type["construction_start_effect"]):
                    return True
            elif spec["kind"] == "mode":
                if any(change.get("field") == "Ident"
                       and change.get("target") == publication.get("actor")
                       and change.get("before") == publication.get("actor_ident")
                       and change.get("after") == spec["id"] and within(cycle, change)
                       for change in by_type["unit_effect"]):
                    return True
            elif spec["kind"] == "unit" and spec["verb"] in ("train", "build-at"):
                if created(spec, publication):
                    return True
            elif spec["kind"] == "research":
                for done in by_type["capability_effect"]:
                    if (done.get("key") != spec["key"] or done.get("cycle", -1) < cycle
                        or done.get("after") != "R" or done.get("before") == "R"):
                        continue
                    # Unresolved same-upgrade jobs make the completion
                    # ambiguous in evaluation. Collection instead has its
                    # own exact teacher completion receipt.
                    if mode == "evaluate" and ambiguous_research_publication(publication, done):
                        continue
                    # Teacher command_effect records the exact completion before
                    # the periodic Allow snapshot. Evaluation has no teacher
                    # trial: link a completed native job through its 12 -> 1
                    # exit, even if the actor starts a different job meanwhile.
                    early = [change for change in by_type["command_effect"]
                             if change.get("key") == spec["key"]
                             and change.get("actor") == publication.get("actor")
                             and change.get("publication_cycle") == cycle
                             and change.get("before") != "R"
                             and change.get("after") == "R"
                             and cycle <= change.get("cycle", -1) <= done["cycle"]
                             and event_positions[id(publication)] <
                             event_positions[id(change)] <
                             event_positions[id(done)]
                             and active_job(publication, 12, change)]
                    if not early and not (active_job(publication, 12, done) or
                                          mode == "evaluate" and
                                          completed_research_job(publication, done)):
                        continue
                    completion_cycle = early[0]["cycle"] if early else done["cycle"]
                    if "stat_field" in spec and any(
                        change.get("key") == spec["key"]
                        and change.get("field") == spec["stat_field"]
                        and change.get("before") != change.get("after")
                        and within(completion_cycle, change, 128)
                        and any(observed.get("target") == change.get("actor")
                                and observed.get("owner") == publication.get("player")
                                and observed.get("field") == spec["stat_field"]
                                and observed.get("before") == change.get("before")
                                and observed.get("after") == change.get("after")
                                and observed.get("cycle") == change.get("cycle")
                                for observed in by_type["unit_effect"])
                        for change in by_type["research_stat_effect"]
                    ):
                        return True
                    spell_probe = MANIFEST["shared"]["spell_research"][race].get(spec["id"])
                    if "unlocks_spell" in spec and spell_probe and any(
                        effect.get("key") == spec["key"]
                        and effect.get("upgrade") == spec["id"]
                        and effect.get("spell") == spell_probe["spell"]
                        and effect.get("player") == publication.get("player")
                        and effect.get("mode") == mode
                        and effect.get("attempt_cycle") is None
                        and isinstance(effect.get("baseline_cycle"), int)
                        and 0 <= effect["baseline_cycle"] <= cycle
                        and effect.get("actor_ident") == spell_probe["actor"]
                        and isinstance(effect.get("actor"), int)
                        and effect.get("verb") == spell_probe["verb"]
                        and effect.get("before") is False and effect.get("after") is True
                        and effect.get("target_kind") == spell_probe["target_kind"]
                        and isinstance(effect.get("allow_before"), str)
                        and effect.get("allow_before") != "R"
                        and effect.get("allow_after") == "R"
                        and isinstance(effect.get("mana_before"), int)
                        and isinstance(effect.get("hp_before"), int)
                        and isinstance(effect.get("spell_executions_before"), int)
                        and isinstance(effect.get("diagnostic_drops_before"), int)
                        and effect.get("mana_before") == effect.get("mana_after")
                        and effect.get("hp_before") == effect.get("hp_after")
                        and effect.get("target_hp_before") == effect.get("target_hp_after")
                        and effect.get("spell_executions_before") == effect.get("spell_executions_after")
                        and effect.get("diagnostic_drops_before") == effect.get("diagnostic_drops_after")
                        and effect.get("precondition_same") is True
                        and isinstance(effect.get("precondition_before"), str)
                        and bool(effect["precondition_before"])
                        and effect["precondition_before"] == effect.get("precondition_after")
                        and (isinstance(effect.get("target"), int)
                             if spell_probe["verb"] == "cast-unit"
                             else isinstance(effect.get("x"), int)
                             and isinstance(effect.get("y"), int))
                        and within(done["cycle"], effect, 128)
                        for effect in by_type["research_spell_availability_effect"]
                    ):
                        return True
            elif spec["kind"] == "resource":
                if any(event.get("actor") == publication.get("actor")
                       and event.get("player") == publication.get("player")
                       and event.get("resource") == spec["id"] and event.get("amount", 0) > 0
                       and within(cycle, event) for event in by_type["resource_deposit_effect"]):
                    return True
            elif spec["verb"] in ("cast-position", "cast-unit"):
                if any(spell_result(spec, publication, execution) for execution in
                       spell_executions(publication, requested, False)):
                    return True
        return False
    proof = ([] if any(event.get("count", 0) > 0 for event in by_type["execution_dropped"])
             else sorted(spec["key"] for spec in specs
                         if (proof_verb is None or spec["verb"] == proof_verb) and linked(spec)))
    if publication_cycle is not None or publication_event is not None:
        return {"proved": proof}
    catalog_audit = audit_catalog(events, race, specs, expected_player)
    preconditions = [event for event in events if event.get("type") in
                     ("curriculum_precondition_ready", "curriculum_precondition_failed")]
    if mode == "evaluate" and any(event.get("type") == "curriculum_precondition_failed"
                                  or event.get("source") != "saved-unit-cargo"
                                  for event in preconditions):
        completed = False
    completed = completed and catalog_audit["ok"]
    expected = {spec["key"] for spec in specs}
    summary = {"schema": 1, "race": race, "mode": mode, "completed": completed,
               "full_coverage": completed and not (expected - set(proof)),
               "offline_preconditions": preconditions,
               "initial_resources": initial_resources,
               "initial_workers": initial_workers,
               "map_size": map_size,
               "seeds": seeds,
               "learning_contract": learning_contract,
               "catalog_audit": catalog_audit, "model_identity": model_identity,
               "capabilities": {spec["key"]: {"status": "proved" if spec["key"] in proof else "uncovered",
                                               "evidence": "engine_effect_and_command" if spec["key"] in proof else None}
                                for spec in specs},
               "proved": proof, "effect_without_command_link": sorted(effects - set(proof)),
               "uncovered": sorted(expected - set(proof)),
               "not_available": MANIFEST["shared"]["unavailable_by_game_definition"],
               "events": events}
    if initial_context is not None:
        summary["initial_context"] = initial_context
    if initial_context is not None and initial_context.get("scenario") == "match":
        summary["initial_context"] = {
            **initial_context,
            "players": [
                {**player, "configured_ai_type":
                 "war1gus-ai" if player.get("player") == expected_player
                 else "wc1-passive" if opponent_ai_type == "passive" else "wc1-land-attack"}
                for player in initial_context.get("players", [])
            ],
        }
        # Native slots can be reused after deaths. Attribute damage using the
        # owner of the latest observed spawn at the time of the hit.
        spawned_owners = {}
        owned_damage = 0
        for event in events:
            if event.get("type") == "unit_spawn_effect":
                spawned_owners[event["unit"]] = event.get("owner")
            elif event.get("type") == "execution_damage" and (
                spawned_owners.get(event.get("actor")) == expected_player
            ):
                owned_damage += event.get("amount", 0)
        front = "unit-footman" if race == "human" else "unit-grunt"
        summary["match_play"] = {
            "opponents_ready_receipts": by_type["curriculum_match_opponents_ready"],
            "terminal_receipts": [
                {"cycle": event.get("cycle"), "outcome": event.get("outcome")}
                for event in by_type["curriculum_end"]],
            "frontline_spawns": sum(event.get("owner") == expected_player and
                                    event.get("ident") == front
                                    for event in by_type["unit_spawn_effect"]),
            "end_stats": by_type["curriculum_match_end_stats"],
            "opponent_effects": {
                str(player): {
                    "deposits": sum(event.get("player") == player for event in
                                    by_type["resource_deposit_effect"]),
                    "construction_starts": sum(event.get("owner") == player for event in
                                               by_type["construction_start_effect"]),
                    "spawns": sum(event.get("owner") == player for event in
                                  by_type["unit_spawn_effect"]),
                    "position_changes": sum(event.get("owner") == player and
                                            event.get("field") in ("PosX", "PosY")
                                            for event in by_type["unit_effect"]),
                }
                for player in range(4) if player != expected_player
            },
            "owned_combat_damage": owned_damage,
        }
    if collection_metadata is not None:
        summary["collection"] = collection_metadata
    if output is not None:
        output.write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def validate_demonstration(event: dict) -> None:
    contract = MANIFEST["learning_contract"]
    state = event.get("state")
    if (not isinstance(state, list) or len(state) < contract["header_words"]
        or any(type(word) is not int or not 0 <= word <= 0xffffffff for word in state)
        or state[0] != contract["state_protocol"]):
        raise ValueError(f"demonstration requires an observed protocol-{contract['state_protocol']} packed UInt32 state")
    entity_count, candidate_count = state[10:12]
    expected = (contract["header_words"] + entity_count * contract["entity_words"]
                + candidate_count * contract["candidate_words"])
    if (not 1 <= candidate_count <= 512 or expected != len(state) or expected > 1_048_576
        or state[contract["header_words"] + entity_count * contract["entity_words"]] != 0
        or type(event.get("selected")) is not int
        or not 0 <= event["selected"] < candidate_count):
        raise ValueError(f"demonstration has an invalid protocol-{contract['state_protocol']} state shape or catalog selection")
    start = contract["header_words"]
    for offset in range(start, start + entity_count * contract["entity_words"],
                        contract["entity_words"]):
        x, y = state[offset + 17:offset + 19]
        if (state[offset + 14] > 2 or state[offset + 16] > entity_count or
            not ((x == 0 and y == 0) or
                 (1 <= x <= state[8] and 1 <= y <= state[9]))):
            raise ValueError("demonstration has invalid observed current-order intent")
    # Verb IDs 1..27 are the positive semantic actions offered by the same
    # preflight menu that makes a root actor eligible. Bit (ID - 1) is set only
    # for root actor choices; Wait, paging and all deeper stages carry zero.
    max_verb_mask = (1 << 27) - 1
    for offset in range(start + entity_count * contract["entity_words"], expected,
                        contract["candidate_words"]):
        kind, actor, target, verb = (state[offset + index] for index in (0, 1, 2, 7))
        offered_mask = state[offset + 12]
        if (kind >= 19 or actor > entity_count or target > entity_count or verb > 27
            or (kind == 13 and (actor == 0 or not 0 < offered_mask <= max_verb_mask))
            or (kind != 13 and offered_mask != 0)):
            raise ValueError("demonstration has invalid authoritative catalog fields or offered verb mask")


def complete_hybrid_teacher_chain(labels: list[dict], decision: dict, attempt: dict,
                                  publication: dict, positions: dict[int, int]) -> bool:
    """Require every selected teacher stage, starting with a post-handoff root."""
    verb = decision["verb"]
    position_verbs = {"build-at", "cast-position", "explore", "move", "patrol",
                      "attack-ground", "resource-location", "unload"}
    entity_verbs = {"cast-unit", "attack", "follow", "resource", "repair",
                    "board", "return-goods"}
    stages = ["actor", "action"]
    if verb in position_verbs:
        stages.extend(("x", "y"))
    elif verb in entity_verbs:
        stages.append("entity")
    kind = {"actor": 13, "action": 14, "entity": 15, "x": 16, "y": 17}
    if not labels:
        return False
    stage_index = 0
    for label in labels:
        state = label["state"]
        selected = label["selected"]
        if (stage_index >= len(stages) or label.get("stage") != stages[stage_index] or
            selected <= 0 or
            not attempt["cycle"] <= label.get("cycle", -1) <= publication["cycle"] or
            positions[id(label)] <= positions[id(decision)] or
            not isinstance(label.get("command"), dict) or
            label["command"].get("verb") != verb or
            label["command"].get("actor") != publication.get("actor")):
            return False
        offset = (MANIFEST["learning_contract"]["header_words"] +
                  state[10] * MANIFEST["learning_contract"]["entity_words"] +
                  selected * MANIFEST["learning_contract"]["candidate_words"])
        choice = state[offset]
        if choice == 18:  # A page selection stays at the same stage.
            continue
        if choice != kind[stages[stage_index]]:
            return False
        stage_index += 1
    return stage_index == len(stages)


def promote_corpus(events: list[dict], destination: Path, race: str | None = None,
                   prepared: dict | None = None,
                   executed_batches: list[dict] | None = None,
                   handoff_index: int | None = None) -> int:
    # A decision spans several model ticks. Join stage labels to the accepted
    # teacher attempt, actual native publication and eventual engine effect by
    # their identities, never by coincident observation/publication cycles.
    positions = {id(event): index for index, event in enumerate(events)}
    # Keep model observations and executions for causal exclusion (e.g. live
    # Hail missiles), but allow only post-handoff teacher origins as labels.
    def teacher_side(event: dict) -> bool:
        return handoff_index is None or positions[id(event)] > handoff_index

    demonstrations = [event for event in events
                      if event.get("type") == "war1gus-ai.demonstration"
                      and teacher_side(event)]
    for demonstration in demonstrations:
        validate_demonstration(demonstration)
    races = (race,) if race else tuple({
        event["key"].split(":", 1)[0] for event in events
        if isinstance(event.get("key"), str) and ":" in event["key"]
        and event["key"].split(":", 1)[0] in MANIFEST["normal_races"]
    })
    # Unit-ready effects can replace units lost before the next Lua snapshot:
    # the exact trial's native birth, not a rising net roster count, completes
    # train, construction, manual summons and summoned autocast trials.
    production_keys = ({spec["key"] for candidate in races
                        for spec in capabilities(candidate)
                        if spec["kind"] in ("unit", "road", "research")
                        or spec["kind"] == "autocast" and spec.get("effect_kind") == "unit"}
                       if handoff_index is not None else set())
    accepted_ids = {}
    proven_attempts = {}
    if not any(event.get("type") == "execution_dropped" and event.get("count", 0) > 0
               for event in events):
        attempts = defaultdict(list)
        published = defaultdict(list)
        for event in events:
            if (teacher_side(event) and event.get("type") == "teacher_attempt" and
                isinstance(event.get("attempt_id"), str) and event["attempt_id"]):
                attempts[event["attempt_id"]].append(event)
            elif (teacher_side(event) and event.get("type") == "war1gus-ai.publish"
                  and event.get("published") is True):
                published[(event.get("cycle"), event.get("actor"),
                           event.get("verb"))].append(event)
        for decision in events:
            if (not teacher_side(decision) or
                decision.get("type") != "teacher_publication" or
                decision.get("accepted") is not True or
                not isinstance(decision.get("attempt_id"), str) or
                not isinstance(decision.get("demonstration_id"), str) or
                not decision["demonstration_id"]):
                continue
            originals = attempts.get(decision["attempt_id"], [])
            if len(originals) != 1:
                continue
            attempt = originals[0]
            if (attempt.get("accepted") is not True or
                attempt.get("cycle") != decision.get("attempt_cycle") or
                positions[id(attempt)] >= positions[id(decision)] or
                attempt.get("actor") != decision.get("actor") or
                attempt.get("verb") != decision.get("verb") or
                not isinstance(decision.get("cycle"), int) or
                decision["cycle"] < attempt["cycle"]):
                continue
            publications = [event for event in published[
                            (decision["cycle"], decision["actor"], decision["verb"])]
                            if positions[id(attempt)] < positions[id(event)] <
                            positions[id(decision)]]
            if len(publications) != 1:
                continue
            publication = publications[0]
            proof = set().union(*(report(events, candidate, "collect", None,
                                          publication_event=publication,
                                          proof_verb=publication["verb"],
                                          prepared=prepared,
                                          executed_batches=executed_batches)["proved"]
                                  for candidate in races))
            if production_keys:
                teacher_effects = {
                    event.get("key") for event in events
                    if event.get("type") == "command_effect" and
                    event.get("attempt_id") == decision["attempt_id"] and
                    event.get("publication_cycle") == publication["cycle"] and
                    event.get("actor") == publication["actor"] and
                    type(event.get("cycle")) is int and
                    event["cycle"] > publication["cycle"] and
                    positions[id(event)] > positions[id(decision)]
                }
                proof = (proof - production_keys) | (proof & production_keys & teacher_effects)
            if not proof:
                continue
            attempt_id = decision["attempt_id"]
            demo_id = decision["demonstration_id"]
            if attempt_id in proven_attempts or demo_id in accepted_ids:
                continue
            if handoff_index is not None and not complete_hybrid_teacher_chain(
                [label for label in demonstrations
                 if label.get("demonstration_id") == demo_id],
                decision, attempt, publication, positions
            ):
                continue
            proven_attempts[attempt_id] = (publication, proof, decision)
            accepted_ids[demo_id] = (attempt["cycle"], publication["cycle"],
                                     decision.get("focused") is True)
        for waiting in events:
            # A spell-focused oracle deliberately withholds unrelated legal
            # commands while its designated caster is busy. Its silence is
            # not evidence that Wait is the best action for the full policy.
            if (not teacher_side(waiting) or
                waiting.get("type") != "teacher_wait" or
                waiting.get("focused") is True
                or waiting.get("accepted") is not True
                or not isinstance(waiting.get("demonstration_id"), str)
                or not waiting["demonstration_id"]
                or waiting["demonstration_id"] in accepted_ids):
                continue
            original = proven_attempts.get(waiting.get("attempt_id"))
            if original is None:
                continue
            publication, proof, decision = original
            if (waiting.get("attempt_cycle") != decision["attempt_cycle"]
                or waiting.get("publication_cycle") != publication["cycle"]
                or waiting.get("actor") != publication["actor"]
                or waiting.get("cycle", -1) <= publication["cycle"]
                or positions[id(waiting)] <= positions[id(decision)]):
                continue
            # Only the original pending job's *later* changed snapshot can
            # promote a wait; native proof must not have completed beforehand.
            subsequent = [event for event in events[positions[id(waiting)] + 1:]
                          if event.get("type") == "command_effect"
                          and event.get("attempt_id") == waiting["attempt_id"]
                          and event.get("publication_cycle") == publication["cycle"]
                          and event.get("key") in proof
                          and event.get("actor") == publication["actor"]
                          and event.get("cycle", -1) > waiting["cycle"]]
            if (subsequent and
                not any(proof.intersection(report(
                    events[:positions[id(waiting)] + 1], candidate, "collect",
                    None, publication_event=publication,
                    proof_verb=publication["verb"], prepared=prepared,
                    executed_batches=executed_batches)["proved"])
                    for candidate in races)):
                accepted_ids[waiting["demonstration_id"]] = (
                    waiting["cycle"], waiting["cycle"], False)
    promoted = [event for event in demonstrations
                if event.get("demonstration_id") in accepted_ids
                and accepted_ids[event["demonstration_id"]][0] <= event.get("cycle", -1)
                <= accepted_ids[event["demonstration_id"]][1]
                and (not accepted_ids[event["demonstration_id"]][2]
                     or event["selected"] != 0)]
    with destination.open("w") as out:
        for event in promoted:
            out.write(json.dumps(event, separators=(",", ":")) + "\n")
    return len(promoted)


def repromote(reports: list[Path], output: Path) -> list[dict]:
    """Re-score completed original engine observations without altering them."""
    if output.exists() or not reports or len({path.parent.name for path in reports}) != len(reports):
        raise ValueError("re-promotion requires original distinct run directories and a new output directory")
    sources = []
    for path in reports:
        data = json.loads(path.read_text())
        events = data.get("events")
        if (data.get("schema") != 1 or data.get("mode") != "collect"
            or data.get("completed") is not True or
            data.get("learning_contract") != MANIFEST["learning_contract"]
            or data.get("race") not in MANIFEST["normal_races"]
            or not isinstance(events, list) or
            any(event.get("type") == "execution_dropped" and event.get("count", 0) > 0
                for event in events)):
            raise ValueError(f"source is not a complete real-engine collection: {path}")
        collection = data.get("collection")
        if ((isinstance(collection, dict) and
             collection.get("type") == "model-prefix-then-teacher") or
            any(event.get("type", "").startswith("war1gus-ai.prefix-") for event in events)):
            if (not isinstance(collection, dict) or
                collection.get("type") != "model-prefix-then-teacher" or
                type(collection.get("prefix_cycles")) is not int or
                collection["prefix_cycles"] <= 0 or
                collection.get("failure_reason") is not None or
                collection.get("checkpoint_sha256_before") !=
                collection.get("checkpoint_sha256_after") or
                data.get("model_identity", {}).get("checkpoint_used_for_inference") is not True):
                raise ValueError(f"invalid model-prefix collection: {path}")
            receipt = prefix_handoff_receipt(
                events, collection.get("handoff_player"), collection["prefix_cycles"])
            if not receipt["valid"] or receipt["handoff_index"] != collection.get("handoff_index"):
                raise ValueError(f"invalid model-prefix handoff receipts: {path}")
        preparation = data.get("native_preparation")
        execution = data.get("native_execution")
        restored = [event for event in events
                    if event.get("type") == "curriculum_restore_ready"]
        control_restored = any(event.get("type") == "curriculum_control_restore_ready"
                               for event in events)
        cancellation = any(
            event.get("type") == "war1gus-ai.publish" and
            event.get("verb") in ("cancel-build", "cancel-training", "cancel-research")
            or event.get("type") in ("construction-cancelled", "training-cancelled",
                                     "research-cancelled")
            for event in events)
        if restored or execution is not None or preparation is not None and not control_restored:
            ready = preparation.get("ready") if isinstance(preparation, dict) else None
            batches = execution.get("batches") if isinstance(execution, dict) else None
            replay_sources = execution.get("sources") if isinstance(execution, dict) else None
            required = ("player", "builder", "foundation", "trainer", "researcher",
                        "building_ident", "trainee", "upgrade", "x", "y",
                        "cycle", "gold", "wood", "slots", "builder_contained")
            if (not isinstance(ready, dict) or
                any(field not in ready for field in required) or
                any(type(ready.get(field)) is not int for field in
                    ("player", "builder", "foundation", "trainer", "researcher",
                     "x", "y", "cycle", "gold", "wood")) or
                any(not isinstance(ready.get(field), str) or not ready[field]
                    for field in ("building_ident", "trainee", "upgrade", "slots")) or
                type(ready.get("builder_contained")) is not bool or
                len(restored) != 1 or restored[0].get("teacher_hooks") is not False or
                any(restored[0].get(field) != ready[field] for field in required) or
                not isinstance(replay_sources, list) or
                not all(isinstance(source, dict) and
                        isinstance(source.get("path"), str) and source["path"] and
                        isinstance(source.get("sha256"), str) and
                        len(source["sha256"]) == 64 for source in replay_sources) or
                not isinstance(batches, list) or
                any(not isinstance(batch, dict) or
                    any(type(batch.get(field)) is not int for field in
                        ("cycle", "player", "sequence", "actor", "line")) or
                    not isinstance(batch.get("verb"), str) or
                    not isinstance(batch.get("source"), str) or
                    batch["source"] not in {source["path"] for source in replay_sources}
                    for batch in batches)):
                raise ValueError(f"invalid native cancellation context: {path}")
            if cancellation and not batches:
                raise ValueError(f"missing native cancellation execution: {path}")
        sources.append((path, data, bool(restored)))
    output.mkdir(parents=True)
    results = []
    for path, data, cancellation_restore in sources:
        target = output / path.parent.name
        target.mkdir()
        collection = data.get("collection") or {}
        count = promote_corpus(
            data["events"], target / "demonstrations.jsonl", data["race"],
            prepared=(data["native_preparation"]["ready"] if cancellation_restore else None),
            executed_batches=(data["native_execution"]["batches"]
                              if cancellation_restore else None),
            handoff_index=collection.get("handoff_index"))
        record = {"source": str(path.resolve()), "source_sha256": checkpoint_digest(path),
                  "race": data["race"], "promoted_records": count,
                  "learning_contract": MANIFEST["learning_contract"]}
        (target / "promotion.json").write_text(json.dumps(record, indent=2) + "\n")
        results.append(record)
    return results


def combine(reports: list[Path], output: Path) -> dict:
    proven = set()
    sources = {}
    model_identity = None
    learning_contract = None
    for path in reports:
        data = json.loads(path.read_text())
        if data.get("schema") != 1 or data.get("mode") != "evaluate":
            raise ValueError(f"not a model-only engine capability result: {path}")
        contract = data.get("learning_contract")
        if contract is not None and contract != MANIFEST["learning_contract"]:
            raise ValueError(f"result has incompatible learning contract: {path}")
        if learning_contract is None:
            learning_contract = contract
        identity = data.get("model_identity")
        if (not isinstance(identity, dict) or
            not isinstance(identity.get("checkpoint_sha256"), str) or
            len(identity["checkpoint_sha256"]) != 64 or
            identity.get("selection") != "greedy" or
            identity.get("mode") != "league-evaluate" or
            identity.get("read_only") is not True or
            identity.get("eval_training_mixture") is not False or
            identity.get("rebalanced_stats") is not True or data.get("completed") is not True or
            data.get("catalog_audit", {}).get("ok") is not True):
            raise ValueError(f"result lacks a completed greedy checkpoint identity: {path}")
        if model_identity is None:
            model_identity = identity
        elif identity != model_identity:
            raise ValueError(f"results evaluate different checkpoint or inference settings: {path}")
        for key in data.get("proved", []):
            proven.add(key)
            sources.setdefault(key, []).append(str(path))
    required = {spec["key"] for race in ("human", "orc") for spec in capabilities(race)}
    combined = {"schema": 1, "mode": "model-only-combined",
                "full_coverage": bool(model_identity) and not (required - proven),
                "model_identity": model_identity,
                "learning_contract": learning_contract,
                "capabilities": {key: {"status": "proved" if key in proven else "uncovered",
                                       "evidence_reports": sources.get(key, [])} for key in sorted(required)},
                "proved": sorted(required & proven), "uncovered": sorted(required - proven),
                "not_available": MANIFEST["shared"]["unavailable_by_game_definition"],
                "sources": [str(path) for path in reports]}
    output.write_text(json.dumps(combined, indent=2) + "\n")
    return combined


def saved_call(text: str, name: str, identifier: int) -> str:
    """Extract one native Lua save call without confusing nested order tables."""
    match = re.search(r"(?m)^" + re.escape(name) + r"\(" + str(identifier) + r"\s*,", text)
    if match is None:
        raise ValueError(f"native save has no {name}({identifier})")
    depth = 1
    quoted = escaped = False
    for offset in range(match.end(), len(text)):
        char = text[offset]
        if quoted:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                quoted = False
        elif char == '"':
            quoted = True
        elif char == "(":
            depth += 1
        elif char == ")":
            depth -= 1
            if depth == 0:
                return text[match.start():offset + 1]
    raise ValueError(f"native save has truncated {name}({identifier})")


def saved_job_audit(path: Path, ready: dict, prepared: dict) -> dict:
    """Inspect native, private job counters; visible unit variables omit these."""
    with gzip.open(path, "rt") if path.suffix == ".gz" else path.open() as source:
        text = source.read()
    cycle = re.search(r"(?m)^GameCycle = (\d+)$", text)
    if not cycle or int(cycle[1]) != ready.get("cycle") or int(cycle[1]) <= 0:
        raise ValueError("native save cycle differs from simultaneous readiness")
    if not re.search(r'(?m)^local oldCreateUnit = CreateUnit$', text):
        raise ValueError("save lacks native map replay header")
    player = saved_call(text, "Player", ready["player"])
    resources = re.search(r'"resources",\s*\{([^}]*)\}', player)
    if not resources:
        raise ValueError("native save lacks player resources")
    balances = {name: int(amount) for name, amount in
                re.findall(r'"([^"]+)",\s*(-?\d+)', resources[1])}
    if any(balances.get(name) != ready.get(name) for name in ("gold", "wood")):
        raise ValueError("saved paid resources differ from native readiness")
    if not re.search(r'"ai-name",\s*"war1gus-ai"', player):
        raise ValueError("preparation did not retain registered war1gus-ai")
    names = [match.group(1) for match in re.finditer(r'(?m)^DefineAllow\("(upgrade-[^"]+)"', text)]
    timers = re.search(r'"timers",\s*\{([^}]*)\}', player)
    if not timers or ready["upgrade"] not in names:
        raise ValueError("native save lacks research timer or upgrade identifier")
    timer_values = [int(value) for value in re.findall(r"-?\d+", timers[1])]
    index = names.index(ready["upgrade"])
    if index >= len(timer_values) or timer_values[index] <= 0:
        raise ValueError("research was accepted but has no serialized progress")
    units = {int(match[1]): saved_call(text, "Unit", int(match[1]))
             for match in re.finditer(r"(?m)^Unit\((\d+),", text)}
    if len(units) != len(re.findall(r"(?m)^Unit\(\d+,", text)):
        raise ValueError("native save contains duplicate unit slots")
    jobs = {}
    for role, ident, order in (("foundation", ready["building_ident"], "action-built"),
                               ("trainer", prepared["trainer"], "action-train"),
                               ("researcher", prepared["researcher"], "action-research")):
        slot = ready[role]
        unit = units.get(slot, "")
        if (not re.search(r'"type",\s*"' + re.escape(ident) + '"', unit)
            or not re.search(r'"player",\s*' + str(ready["player"]) + r'\b', unit)):
            raise ValueError(f"saved {role} slot, owner, or type differs from readiness")
        found = re.search(r'"orders",\s*\{\s*\{"' + order + r'"([^}]*)\}', unit)
        if not found or '"finished"' in found[1]:
            raise ValueError(f"saved {role} has no active native {order}")
        jobs[role] = found[1]
    built = re.search(r'"progress",\s*(\d+)', jobs["foundation"])
    ticks = re.search(r'"ticks",\s*(\d+)', jobs["trainer"])
    worker = re.search(r'"worker",\s*"U([0-9A-F]+)"', jobs["foundation"])
    contained = re.search(r'"units-contained",\s*\{([^}]*)\}', units[ready["foundation"]])
    inside = [int(ref, 16) for ref in re.findall(r'"U([0-9A-F]+)"', contained[1])] if contained else []
    if (not built or int(built[1]) <= 0 or not ticks or int(ticks[1]) <= 0
        or not re.search(r'"type",\s*"' + re.escape(ready["trainee"]) + '"', jobs["trainer"])
        or not re.search(r'"upgrade",\s*"' + re.escape(ready["upgrade"]) + '"',
                         jobs["researcher"])
        or worker is None or int(worker[1], 16) != ready["builder"]
        or contained is None or ready["builder"] not in inside):
        raise ValueError("native jobs lack progress, producer, worker containment, or arguments")
    builder = units.get(ready["builder"], "")
    site = re.search(r'"tile",\s*\{\s*(-?\d+)\s*,\s*(-?\d+)\s*\}', units[ready["foundation"]])
    if (len({ready["foundation"], ready["trainer"], ready["researcher"],
             ready["builder"]}) != 4
        or not re.search(r'"type",\s*"' + re.escape(prepared["trainee"]) + '"', builder)
        or not re.search(r'"player",\s*' + str(ready["player"]) + r'\b', builder)
        or '"removed"' not in builder or site is None
        or (int(site[1]), int(site[2])) != (ready["x"], ready["y"])):
        raise ValueError("native save has duplicate, misplaced, or uncontained actors")
    if (ready.get("live_server") is not False
        or re.search(r'(?m)^\s*stratagus\.gameData\.War1gusAiServer\s*=', text)):
        raise ValueError("preparation serialized a live model server")
    return {"save_sha256": checkpoint_digest(path), "cycle": int(cycle[1]),
            "resources": {name: balances[name] for name in ("gold", "wood")},
            "slots": {role: ready[role] for role in
                      ("builder", "foundation", "trainer", "researcher")},
            "foundation_progress": int(built[1]), "foundation_worker":
            int(worker[1], 16) if worker else None, "contained_slots": inside,
            "training_ticks": int(ticks[1]), "research_timer": timer_values[index]}


AI_REPLAY_LINE = re.compile(
    r'^Log\( \{ GameCycle = (\d+), AiBatch = \{ Player = (\d+), Sequence = (\d+), '
    r'Commands = \{(.*?)\} \}, Action = "ai-command-batch",')
AI_REPLAY_COMMAND = re.compile(
    r'\{ Verb = "([^"]+)", Actor = (\d+), X = \d+, Y = \d+, Target = \d+ \},')


def native_executed_batches(user: Path, ready: dict) -> tuple[list[dict], list[dict]]:
    """Read actual validated AI dispatch, not merely accepted queued batches."""
    logs = sorted(user.rglob("log_of_stratagus_*.log"))
    if not logs:
        raise ValueError("private native AI replay command log is missing")
    actors = {ready[role] for role in ("foundation", "trainer", "researcher")}
    executed, sources = [], []
    for log in logs:
        sources.append({"path": str(log), "sha256": checkpoint_digest(log)})
        with log.open() as stream:
            for number, line in enumerate(stream, 1):
                if 'Action = "ai-command-batch"' not in line:
                    continue
                match = AI_REPLAY_LINE.match(line)
                if match is None:
                    raise ValueError(f"unparseable native AI batch in {log}:{number}")
                cycle, player, sequence = map(int, match.group(1, 2, 3))
                if cycle <= ready["cycle"]:
                    continue
                commands = AI_REPLAY_COMMAND.findall(match[4])
                if len(commands) != match[4].count('Verb = "'):
                    raise ValueError(f"unparseable native AI command in {log}:{number}")
                for verb, actor in commands:
                    if int(actor) in actors:
                        executed.append({"cycle": cycle, "player": player,
                                         "sequence": sequence, "verb": verb,
                                         "actor": int(actor), "source": str(log),
                                         "line": number})
    return executed, sources


def free_tcp_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def run_cancellation(args, config: dict, checkpoint_path: Path,
                     checkpoint_before: str) -> int:
    """Keep the real save, map, private runtime and both process logs together."""
    runtime = overlay_runtime(args.runtime.resolve(), args.output)
    config["prepared"] = {
        "building": f"unit-{args.race}-farm",
        "trainer": f"unit-{args.race}-town-hall",
        "trainee": config["worker"],
        "researcher": f"unit-{args.race}-blacksmith",
        "upgrade": "upgrade-sword1" if args.race == "human" else "upgrade-axe1",
    }
    config["mode"] = "collect"  # Setup always uses the bounded ordinary teacher.
    config["phase"] = "prepare"
    config["saveName"] = "cancel-ready.sav"
    config["timeout"] = 12000
    map_path = generated_map(args.output, config, args.seed)
    user = (args.output / "private-user").resolve()
    user.mkdir()
    prepare_start = args.output / "prepare.lua"
    prepare_start.write_text(
        'preferences=preferences or {}\npreferences.RebalancedStats=true\n'
        'Load("scripts/stratagus.lua")\nSetTitleScreens({})\n'
        'preferences.War1gusAiHost="127.0.0.1"\n'
        'CustomStartup=function()\nInitGameSettings()\n'
        f'math.randomseed({config["simulationSeed"]})\n'
        'GameSettings.GameType=-1\nWar1gusCurriculumPrepareFreshMap=true\n'
        f'RunMap({lua(str(map_path))},false)\nExit(0)\nend\n')
    env = os.environ.copy()
    env.update(SDL_VIDEODRIVER="dummy", SDL_AUDIODRIVER="dummy",
               STRATAGUS_UNBUFFERED_STDIO="1", WAR1GUS_AI_MODE="league-evaluate",
               WAR1GUS_AI_READ_ONLY="1", WAR1GUS_AI_EVAL_TRAINING_MIXTURE="0",
               WAR1GUS_AI_TRAIN_PLAYER=str(args.seat), WAR1GUS_AI_SEED=str(args.seed),
               WAR1GUS_AI_SNAPSHOT=str(checkpoint_path),
               WAR1GUS_AI_LEAGUE_DIR=str((args.output / "league").resolve()),
               WAR1GUS_AI_BINARY=str(args.binary.resolve()),
               WAR1GUS_AI_CHECKPOINT=str(checkpoint_path),
               XDG_STATE_HOME=str(args.output / "state"),
               WAR1GUS_AI_EXECUTION_DIAGNOSTICS="1", WAR1GUS_AI_VERBOSE_LOG="1")

    def execute(stage: str, startup: Path, collect: bool, save: Path | None = None) -> int:
        stage_env = env | {"WAR1GUS_AI_PORT": str(free_tcp_port()),
                           "WAR1GUS_AI_LOG_PATH": str(args.output / f"{stage}.model.jsonl"),
                           "WAR1GUS_AI_COLLECT_DEMONSTRATIONS": "1" if collect else "0"}
        command = [str(args.engine.resolve()), "-b", "-r", "-d", str(runtime),
                   "-u", str(user), "-c", str(startup)]
        if save is not None:
            command.extend(("-G", f"~save/{save.name}"))
        with ((args.output / f"{stage}.stdout").open("wb") as stdout,
              (args.output / f"{stage}.stderr").open("wb") as stderr):
            process = subprocess.Popen(command, cwd=ROOT, env=stage_env, stdout=stdout,
                                       stderr=stderr, start_new_session=True)
            try:
                process.wait(timeout=1200)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait()
                stderr.write(b"\nCurriculum engine exceeded wall-clock deadline\n")
            return process.returncode

    try:
        prepare_return = execute("prepare", prepare_start, True)
        with (args.output / "prepare.stdout").open() as stream:
            preparation_events = parse_events(stream)
        if (args.output / "prepare.model.jsonl").exists():
            with (args.output / "prepare.model.jsonl").open() as stream:
                if parse_events(stream):
                    raise ValueError("preparation unexpectedly started a model server")
        starts = [event for event in preparation_events
                  if event.get("type") == "curriculum_preparation_start"]
        ready_events = [event for event in preparation_events
                        if event.get("type") == "curriculum_preparation_ready"]
        if (prepare_return != 0 or len(starts) != 1 or len(ready_events) != 1
            or any(event.get("type") in ("curriculum_precondition_failed", "execution_dropped")
                   for event in preparation_events)):
            raise ValueError("native preparation did not reach one complete, diagnostics-clean save")
        start, ready = starts[0], ready_events[0]
        if (ready.get("player") != args.seat or start.get("player") != args.seat
            or ready.get("building_ident") != config["prepared"]["building"]
            or ready.get("trainee") != config["prepared"]["trainee"]
            or ready.get("upgrade") != config["prepared"]["upgrade"]
            or ready.get("builder_contained") is not True
            or ready.get("live_server") is not False
            or not isinstance(ready.get("slots"), (str, list))
            or start.get("gold", 0) <= ready.get("gold", 0)
            or start.get("wood", 0) <= ready.get("wood", 0)
            or start.get("slots") == ready["slots"]
            or not any(event.get("type") == "construction_start_effect"
                       and event.get("unit") == ready["foundation"]
                       and event.get("actor") == ready["builder"]
                       and event.get("owner") == args.seat
                       and event.get("ident") == ready["building_ident"]
                       and (event.get("x"), event.get("y")) ==
                           (ready.get("x"), ready.get("y"))
                       for event in preparation_events)
            or any(event.get("type") == "war1gus-ai.server" for event in preparation_events)):
            raise ValueError("preparation has no paid linked native three-job state")
        saves = list(user.rglob("cancel-ready.sav")) + list(user.rglob("cancel-ready.sav.gz"))
        if len(saves) != 1:
            raise ValueError("expected exactly one native save in private user directory")
        save = saves[0]
        audit = saved_job_audit(save, ready, config["prepared"])
        (args.output / "preparation.json").write_text(
            json.dumps({"start": start, "ready": ready, "native_save": audit,
                        "save_path": str(save)}, indent=2) + "\n")
        resume = dict(config, mode=args.mode, phase="resume", timeout=args.cycles,
                      expectedPreparation=ready)
        resume_start = args.output / "resume.lua"
        resume_start.write_text(
            'local resumeConfig=' + lua(resume) + '\n'
            'local savePath=' + lua(f"~save/{save.name}") + '\n'
            'War1gusCurriculumPrepareFreshMap=false\n'
            'preferences=preferences or {}\npreferences.RebalancedStats=true\n'
            'Load("scripts/stratagus.lua")\nSetTitleScreens({})\n'
            'CustomStartup=function()\n'
            'War1gusCurriculumPrepareFreshMap=false\n'
            'GameStarting=function()\n'
            '  preferences=preferences or {}\npreferences.RebalancedStats=true\n'
            '  preferences.War1gusAiHost="127.0.0.1"\n'
            '  assert(stratagus.gameData.War1gusAiServer==nil,'
            '"preparation restored a live model server")\n'
            '  ReInitAiGameData()\n'
            '  War1gusAiTeacherProposal=nil\nWar1gusAiTeacherEvent=nil\n'
            f'  dofile({lua(str(PACKAGE / "curriculum.lua"))})\n'
            '  War1gusCurriculumInstall(resumeConfig)\n'
            'end\n'
            'StartSavedGame(savePath)\nExit(0)\nend\n')
        resume_return = execute("engine", resume_start, args.mode == "collect", save)
        if checkpoint_digest(checkpoint_path) != checkpoint_before:
            raise ValueError("input checkpoint changed during cancellation roundtrip")
        if checkpoint_digest(save) != audit["save_sha256"]:
            raise ValueError("native save changed during model-only resume")
        with (args.output / "engine.stdout").open() as stream:
            events = parse_events(stream)
        if args.mode == "evaluate":
            with (args.output / "engine.model.jsonl").open() as stream:
                model_events = parse_events(stream)
            if (not any(event.get("type") == "league_configuration"
                        and event.get("snapshot_override") == str(checkpoint_path)
                        and event.get("action_selection") == "greedy"
                        and event.get("read_only") is True for event in model_events)
                or not any(event.get("type") == "network_request"
                           and event.get("request_kind") == "step"
                           and event.get("player") == args.seat for event in model_events)):
                raise ValueError("fresh evaluation never queried the intended greedy checkpoint")
        restored = [event for event in events if event.get("type") == "curriculum_restore_ready"]
        if (resume_return != 0 or len(restored) != 1
            or restored[0].get("teacher_hooks") is not False
            or any(restored[0].get(field) != ready.get(field) for field in
                   ("cycle", "player", "builder", "builder_contained", "foundation",
                    "trainer", "researcher", "building_ident", "trainee", "upgrade",
                    "x", "y", "gold", "wood", "slots"))
            or any(event.get("type") in ("curriculum_preparation_ready",
                                        "curriculum_preparation_start",
                                        "curriculum_precondition_failed")
                   for event in events)
            or args.mode == "evaluate" and any(event.get("type", "").startswith("teacher_")
                                               or event.get("type") == "war1gus-ai.demonstration"
                                               for event in events)):
            raise ValueError("native restore or teacher-free model run failed")
        executed, replay_sources = native_executed_batches(user, ready)
        result = report(events, args.race, args.mode, args.output / "capabilities.result.json",
                        prepared=ready, executed_batches=executed,
                        completed=any(event.get("type") == "curriculum_end"
                                                      for event in events)
                        and not any(event.get("type") == "execution_dropped"
                                    and event.get("count", 0) > 0 for event in events),
                        expected_player=args.seat, learning_contract=MANIFEST["learning_contract"],
                        model_identity=curriculum_identity(args.mode, checkpoint_before),
                        initial_resources={"gold": args.gold, "wood": args.wood},
                        initial_workers={"requested_primary": args.starting_workers},
                        map_size=args.size,
                        seeds={"layout": args.seed, "lua": config["simulationSeed"],
                               "native_initialization": "InitSyncRand-fixed",
                               "native_init_seed": NATIVE_INIT_SEED})
        result["native_preparation"] = {"ready": ready, "save": audit}
        result["native_execution"] = {"sources": replay_sources, "batches": executed}
        (args.output / "capabilities.result.json").write_text(json.dumps(result, indent=2) + "\n")
        if args.mode == "collect":
            result["promoted_records"] = promote_corpus(
                events, args.output / "demonstrations.jsonl", args.race,
                prepared=ready, executed_batches=executed)
        if not result["completed"] or args.mode == "collect" and not result["promoted_records"]:
            raise ValueError("resumed gameplay incomplete or no native-linked demonstration")
        print(json.dumps({key: value for key, value in result.items() if key != "events"}, indent=2))
        return 0
    except (ValueError, OSError) as error:
        print(f"Cancellation roundtrip failed: {error}; inspect retained preparation/engine logs",
              file=sys.stderr)
        return 2


def run_control(args, config: dict, checkpoint_path: Path, checkpoint_before: str) -> int:
    # The save and logs are retained; the extracted-data overlay is not.
    with tempfile.TemporaryDirectory(prefix="war1gus-control-runtime-") as scratch:
        runtime = overlay_runtime(args.runtime.resolve(), Path(scratch))
        return _run_control_with_overlay(args, config, checkpoint_path, checkpoint_before, runtime)


def _run_control_with_overlay(args, config: dict, checkpoint_path: Path,
                              checkpoint_before: str, runtime: Path) -> int:
    """Prepare one paid native spell/order without a policy, then resume the same save."""
    user = (runtime.parent / "private-user").resolve()
    user.mkdir()
    config.update(mode="collect", phase="prepare", saveName="control-ready.sav", timeout=400)
    map_path = generated_map(args.output, config, args.seed)
    prepare = args.output / "prepare.lua"
    prepare.write_text(
        'preferences=preferences or {}\npreferences.RebalancedStats=true\n'
        'Load("scripts/stratagus.lua")\nSetTitleScreens({})\n'
        'preferences.War1gusAiHost="127.0.0.1"\n'
        'CustomStartup=function()\nInitGameSettings()\n'
        f'math.randomseed({config["simulationSeed"]})\n'
        'GameSettings.GameType=-1\nWar1gusCurriculumPrepareFreshMap=true\n'
        f'RunMap({lua(str(map_path))},false)\nExit(0)\nend\n')
    env = os.environ.copy()
    env.update(SDL_VIDEODRIVER="dummy", SDL_AUDIODRIVER="dummy",
               STRATAGUS_UNBUFFERED_STDIO="1", WAR1GUS_AI_MODE="league-evaluate",
               WAR1GUS_AI_READ_ONLY="1", WAR1GUS_AI_EVAL_TRAINING_MIXTURE="0",
               WAR1GUS_AI_TRAIN_PLAYER=str(args.seat), WAR1GUS_AI_SEED=str(args.seed),
               WAR1GUS_AI_SNAPSHOT=str(checkpoint_path),
               WAR1GUS_AI_LEAGUE_DIR=str((args.output / "league").resolve()),
               WAR1GUS_AI_BINARY=str(args.binary.resolve()),
               WAR1GUS_AI_CHECKPOINT=str(checkpoint_path),
               XDG_STATE_HOME=str(args.output / "state"),
               WAR1GUS_AI_EXECUTION_DIAGNOSTICS="1", WAR1GUS_AI_VERBOSE_LOG="1")

    def execute(stage: str, startup: Path, collect: bool, save: Path | None = None) -> int:
        stage_env = env | {"WAR1GUS_AI_PORT": str(free_tcp_port()),
                           "WAR1GUS_AI_LOG_PATH": str(args.output / f"{stage}.model.jsonl"),
                           "WAR1GUS_AI_COLLECT_DEMONSTRATIONS": "1" if collect else "0"}
        command = [str(args.engine.resolve()), "-b", "-r", "-d", str(runtime),
                   "-u", str(user), "-c", str(startup)]
        if save:
            command.extend(("-G", f"~save/{save.name}"))
        with ((args.output / f"{stage}.stdout").open("wb") as stdout,
              (args.output / f"{stage}.stderr").open("wb") as stderr):
            process = subprocess.Popen(command, cwd=ROOT, env=stage_env, stdout=stdout,
                                       stderr=stderr, start_new_session=True)
            try:
                process.wait(timeout=1200)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait()
                stderr.write(b"\nCurriculum engine exceeded wall-clock deadline\n")
            return process.returncode

    try:
        preparation_return = execute("prepare", prepare, True)
        with (args.output / "prepare.stdout").open() as stream:
            preparation_events = parse_events(stream)
        starts = [event for event in preparation_events
                  if event.get("type") == "curriculum_control_preparation_start"]
        ready = [event for event in preparation_events
                 if event.get("type") == "curriculum_control_preparation_ready"]
        focus = config["control"]
        if (preparation_return or len(starts) != 1 or len(ready) != 1
            or any(event.get("type") in ("curriculum_precondition_failed", "execution_dropped",
                                        "war1gus-ai.server") for event in preparation_events)
            or ready[0].get("key") != focus["key"] or ready[0].get("player") != args.seat
            or ready[0].get("live_server") is not False
            or ready[0].get("actor", -1) < 0
            or focus["verb"] == "stop" and ready[0].get("pre_order") not in ("move", "stand-ground")
            or "spell" in focus and
               (ready[0].get("spell_cycle", -1) < starts[0]["cycle"]
                or ready[0].get("spawn_cycle", -1) < ready[0]["spell_cycle"]
                or ready[0].get("caster") != starts[0].get("caster")
                or not isinstance(starts[0].get("caster_mana"), int)
                or starts[0]["caster_mana"] <= 0
                or starts[0]["caster_mana"] != starts[0].get("caster_mana_max")
                or starts[0].get("spell_allow") != "R"
                or ready[0].get("caster_mana_before") != starts[0]["caster_mana"]
                or ready[0].get("caster_mana_max_before") != starts[0]["caster_mana_max"]
                or ready[0].get("spell_allow") != "R"
                or not isinstance(ready[0].get("caster_mana_after"), int)
                or ready[0]["caster_mana_after"] >= starts[0]["caster_mana"])):
            raise ValueError("native control spell/order preparation failed")
        saves = list(user.rglob("control-ready.sav")) + list(user.rglob("control-ready.sav.gz"))
        if len(saves) != 1:
            raise ValueError("expected one native control save")
        save = saves[0]
        save_hash = checkpoint_digest(save)
        retained_save = args.output / save.name
        shutil.copy2(save, retained_save)
        (args.output / "preparation.json").write_text(json.dumps(
            {"start": starts[0], "ready": ready[0], "save_sha256": save_hash,
             "save_path": str(retained_save)}, indent=2) + "\n")
        resume = dict(config, mode=args.mode, phase="resume", timeout=args.cycles,
                      expectedControl=ready[0])
        startup = args.output / "resume.lua"
        startup.write_text(
            'local resumeConfig=' + lua(resume) + '\n'
            'local savePath=' + lua(f"~save/{save.name}") + '\n'
            'War1gusCurriculumPrepareFreshMap=false\n'
            'preferences=preferences or {}\npreferences.RebalancedStats=true\n'
            'Load("scripts/stratagus.lua")\nSetTitleScreens({})\n'
            'CustomStartup=function()\n'
            'War1gusCurriculumPrepareFreshMap=false\n'
            'GameStarting=function()\n'
            '  preferences=preferences or {}\npreferences.RebalancedStats=true\n'
            '  preferences.War1gusAiHost="127.0.0.1"\n'
            '  assert(stratagus.gameData.War1gusAiServer==nil,'
            '"preparation restored a live model server")\n'
            '  ReInitAiGameData()\n'
            '  War1gusAiTeacherProposal=nil\nWar1gusAiTeacherEvent=nil\n'
            f'  dofile({lua(str(PACKAGE / "curriculum.lua"))})\n'
            '  War1gusCurriculumInstall(resumeConfig)\n'
            'end\n'
            'StartSavedGame(savePath)\nExit(0)\nend\n')
        resume_return = execute("engine", startup, args.mode == "collect", save)
        if (checkpoint_digest(checkpoint_path) != checkpoint_before or
            checkpoint_digest(save) != save_hash or
            checkpoint_digest(retained_save) != save_hash):
            raise ValueError("checkpoint or native control save changed")
        with (args.output / "engine.stdout").open() as stream:
            events = parse_events(stream)
        restored = [event for event in events
                    if event.get("type") == "curriculum_control_restore_ready"]
        if (resume_return or len(restored) != 1 or
            restored[0].get("key") != focus["key"] or
            restored[0].get("actor") != ready[0]["actor"] or
            restored[0].get("action") != ready[0]["action"] or
            restored[0].get("teacher_hooks") is not False or
            any(event.get("type") in ("curriculum_precondition_failed",
                                     "curriculum_control_preparation_ready")
                for event in events) or
            args.mode == "evaluate" and any(
                event.get("type", "").startswith("teacher_") or
                event.get("type") == "war1gus-ai.demonstration" for event in events)):
            raise ValueError("control restore was not the native prepared opportunity")
        if args.mode == "evaluate":
            with (args.output / "engine.model.jsonl").open() as stream:
                model_events = parse_events(stream)
            if (not any(event.get("type") == "league_configuration"
                        and event.get("snapshot_override") == str(checkpoint_path)
                        and event.get("action_selection") == "greedy"
                        and event.get("read_only") is True for event in model_events)
                or not any(event.get("type") == "network_request"
                           and event.get("request_kind") == "step"
                           and event.get("player") == args.seat for event in model_events)):
                raise ValueError("evaluation never queried the intended greedy checkpoint")
            expected_sequence = sum(event.get("type") == "war1gus-ai.action"
                                    and event.get("player") == args.seat for event in events)
            if (not any(event.get("type") == "network_request"
                        and event.get("request_kind") == "end"
                        and event.get("player") == args.seat
                        and event.get("sequence") == expected_sequence for event in model_events)
                or not any(event.get("type") == "reward_decomposition"
                           and event.get("session_id") == args.seat
                           and event.get("sequence") == expected_sequence
                           and event.get("terminal") is True for event in model_events)
                or not any(event.get("type") == "episode_finalized"
                           and event.get("player") == args.seat
                           and event.get("sequence") == expected_sequence
                           and event.get("trained") is False for event in model_events)
                or not model_events or model_events[-1].get("type") != "server_stop"):
                raise ValueError("evaluation model log lacks completed native-matched terminal proof")
        result = report(events, args.race, args.mode, args.output / "capabilities.result.json",
                        completed=any(event.get("type") == "curriculum_end" for event in events)
                        and not any(event.get("type") == "execution_dropped"
                                    and event.get("count", 0) > 0 for event in events),
                        expected_player=args.seat, learning_contract=MANIFEST["learning_contract"],
                        model_identity=curriculum_identity(args.mode, checkpoint_before),
                        initial_resources={"gold": args.gold, "wood": args.wood},
                        initial_workers={"requested_primary": args.starting_workers},
                        map_size=args.size,
                        seeds={"layout": args.seed, "lua": config["simulationSeed"],
                               "native_initialization": "InitSyncRand-fixed",
                               "native_init_seed": NATIVE_INIT_SEED})
        result["native_preparation"] = {"start": starts[0], "ready": ready[0],
                                        "save_sha256": save_hash}
        (args.output / "capabilities.result.json").write_text(json.dumps(result, indent=2) + "\n")
        if args.mode == "collect":
            result["promoted_records"] = promote_corpus(
                events, args.output / "demonstrations.jsonl", args.race)
        if not result["completed"] or args.mode == "collect" and not result["promoted_records"]:
            raise ValueError("control gameplay incomplete or no native-linked demonstration")
        print(json.dumps({key: value for key, value in result.items() if key != "events"}, indent=2))
        return 0
    except (ValueError, OSError) as error:
        print(f"Control roundtrip failed: {error}; inspect retained preparation/engine logs",
              file=sys.stderr)
        return 2

def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("collect", "evaluate", "combine", "repromote"))
    parser.add_argument("--race", choices=("human", "orc"))
    parser.add_argument("--seat", type=int, choices=range(4))
    parser.add_argument("--seed", type=int)
    parser.add_argument("--scenario", choices=("economy", "economy-diverse", "match", "cargo",
                                               "opening", "magic", "combat", "modes", "technology",
                                               "cancellation", "control"),
                        default="economy")
    parser.add_argument("--size", type=int, choices=(64, 128), default=64,
                        help="Procedural map width and height")
    parser.add_argument("--gold", type=int, help="Initial gold; match defaults to 2000, fixtures to 12000")
    parser.add_argument("--wood", type=int, help="Initial wood; match defaults to 1000, fixtures to 10000")
    parser.add_argument("--starting-workers", type=int, default=3,
                        help="Initial primary workers (1..16); default three")
    parser.add_argument("--starting-roads", type=int, choices=(0, 1), default=1,
                        help="Neutral roads per starting force in match (default one)")
    parser.add_argument("--opponent-ai", choices=("classic", "passive"), default="classic",
                        help="Collect/match only: opponent AI type (default classic)")
    parser.add_argument("--runtime", type=Path, help="Existing extracted game data; read-only")
    parser.add_argument("--checkpoint", type=Path, help="Private migrated or fitted checkpoint")
    parser.add_argument("--output", type=Path, required=True,
                        help="New result directory; combine: new JSON file")
    parser.add_argument("--cycles", type=int, default=96000)
    parser.add_argument("--prefix-cycles", type=int, default=0,
                        help="Collect/match only: greedy model until this native cycle, then teacher at an actor root")
    parser.add_argument("--engine", type=Path, default=ROOT / "stratagus/result/bin/stratagus")
    parser.add_argument("--binary", type=Path,
                        default=os.environ.get("WAR1GUS_AI_BINARY") or PACKAGE / "result/bin/War1gusAI")
    parser.add_argument("--reports", nargs="+", type=Path,
                        help="Capability reports for combine or original completed collection reports for repromote")
    parser.add_argument("--magic-spell", choices=sorted(
        {spell for race in MANIFEST["normal_races"].values() for spell in race["spells"]}
        | {"spell-summon-spiders", "spell-summon-daemon", "spell-slow", "spell-poison"}),
        help="Focus one real spell in an existing magic fixture")
    parser.add_argument("--magic-preference", choices=("manual", "auto"), default="manual",
                        help="Native manual cast or persistent native autocast for --magic-spell")
    parser.add_argument("--magic-actor", help="Caster identity (unit-medivh for hero summons)")
    parser.add_argument("--control-key", help="Exact owned_actor key in the race capability roster")
    args = parser.parse_args()
    if args.opponent_ai == "passive" and (args.mode != "collect" or args.scenario != "match"):
        parser.error("--opponent-ai passive requires collect --scenario match")
    if args.prefix_cycles < 0 or args.prefix_cycles > 0 and (
        args.mode != "collect" or args.scenario != "match"
    ):
        parser.error("--prefix-cycles must be >=0; positive values require collect --scenario match")
    if args.mode == "combine":
        if not args.reports or args.output.exists():
            parser.error("combine requires --reports and a new --output JSON path")
        combined = combine(args.reports, args.output)
        print(json.dumps({key: value for key, value in combined.items() if key != "capabilities"}, indent=2))
        return 0 if not combined["uncovered"] else 1
    if args.mode == "repromote":
        if not args.reports:
            parser.error("repromote requires --reports from completed collection runs")
        results = repromote(args.reports, args.output)
        print(json.dumps(results, indent=2))
        return 0
    if args.race is None or args.seat is None or args.seed is None or args.runtime is None or args.checkpoint is None:
        parser.error("collect/evaluate require --race --seat --seed --runtime --checkpoint")
    if args.cycles < 256 or args.output.exists():
        parser.error("cycles must be >=256 and output must not already exist")
    if args.prefix_cycles >= args.cycles and args.prefix_cycles > 0:
        parser.error("--prefix-cycles must be below --cycles to allow a teacher handoff")
    if args.gold is None:
        args.gold = 2000 if args.scenario == "match" else 12000
    if args.wood is None:
        args.wood = 1000 if args.scenario == "match" else 10000
    if args.gold < 0 or args.wood < 0:
        parser.error("initial gold and wood must be nonnegative")
    if not 1 <= args.starting_workers <= 16:
        parser.error("starting workers must be between 1 and 16")
    if args.scenario != "match" and args.starting_roads != 1:
        parser.error("--starting-roads 0 requires --scenario match")
    if args.magic_spell and args.scenario != "magic" or args.magic_actor and not args.magic_spell:
        parser.error("magic focus/actor requires --scenario magic and --magic-spell")
    if (args.scenario == "control") != (args.control_key is not None):
        parser.error("--control-key is required exactly for --scenario control")
    control_spec = None
    if args.control_key is not None:
        control_spec = next((spec for spec in capabilities(args.race)
                             if spec["key"] == args.control_key and spec["kind"] == "owned_actor"), None)
        if control_spec is None or args.control_key.split(":")[0] != args.race:
            parser.error("--control-key must be an exact owned capability of --race")
    summoned_status = {"human": {"spell-poison", "spell-slow"},
                       "orc": {"spell-slow"}}[args.race]
    if args.magic_spell and args.magic_spell not in MANIFEST["normal_races"][args.race]["spells"] and not (
        args.race == "human" and args.magic_spell in ("spell-summon-spiders", "spell-summon-daemon")
    ) and args.magic_spell not in summoned_status:
        parser.error("focused spell is not available to this race")
    if args.magic_spell and args.magic_preference == "auto" and not any(
        spec["verb"] == "cast-auto" and spec["id"] == args.magic_spell
        for spec in capabilities(args.race)
    ):
        parser.error("focused spell has no native cast-auto capability")
    if args.magic_spell in summoned_status and args.magic_actor is not None and (
        args.magic_actor != ("unit-scorpion" if args.magic_spell == "spell-poison" else "unit-spider")
    ):
        parser.error("summoned status focus requires its actual summoned actor")
    for file in (args.runtime, args.checkpoint, args.engine, args.binary):
        if not file.exists():
            parser.error(f"required path missing: {file}")
    if args.mode == "collect" and any(name in str(args.runtime).lower() for name in FORBIDDEN_TRAINING_NAMES):
        parser.error("heldout evaluation maps must not be used for demonstrations")
    simulation_seed = args.seed % (2**31)
    checkpoint_path = args.checkpoint.resolve()
    try:
        if args.prefix_cycles > 0 and not checkpoint_path.is_file():
            parser.error(f"model prefix requires a readable checkpoint file: {checkpoint_path}")
        checkpoint_before = checkpoint_digest(checkpoint_path)
    except OSError as error:
        parser.error(f"checkpoint is unreadable: {checkpoint_path}: {error}")
    args.output = args.output.resolve()
    args.output.mkdir(parents=True)
    (args.output / "state").mkdir()
    config = dict(mode=args.mode, race=args.race, scenario=args.scenario,
                  player=args.seat, enemy=(args.seat + 2) % 4,
                  timeout=args.cycles, effectTimeout=3000,
                  savedCargoPrecondition=args.scenario == "cargo",
                  initialGold=args.gold, initialWood=args.wood,
                  startingWorkers=args.starting_workers,
                  size=args.size,
                  simulationSeed=simulation_seed,
                  **MANIFEST["normal_races"][args.race])
    if args.scenario == "match":
        config["startingRoads"] = args.starting_roads
        config["opponentAiType"] = args.opponent_ai
    if args.prefix_cycles > 0:
        config["prefixCycles"] = args.prefix_cycles
    config["research"] = list(config["research"]) + MANIFEST["shared"]["dynamic_research"][args.race]
    config["spell_research"] = MANIFEST["shared"]["spell_research"][args.race]
    if control_spec is not None:
        category = args.control_key.split(":")[1]
        config["control"] = {"key": args.control_key, "category": category,
                             "unit": control_spec["id"], "verb": control_spec["verb"]}
        if category in ("owned-summon", "owned-hero-summon"):
            source = next((spec for spec in capabilities(args.race)
                           if spec["id"] == control_spec["id"] and
                           spec["key"].split(":")[1] ==
                           ("hero-summon" if category == "owned-hero-summon" else "summon")), None)
            if source is None:
                parser.error("summoned actor has no native source capability")
            spell = source["argument"]
            research = (entry for race_research in MANIFEST["shared"]["spell_research"].values()
                        for entry in race_research.items())
            upgrade, actor = next(((upgrade, entry["actor"]) for upgrade, entry in research
                                   if entry["spell"] == spell), (None, None))
            if category == "owned-hero-summon":
                actor = "unit-medivh"
            if upgrade is None:
                parser.error("summoned actor has no native spell research")
            config["control"].update(spell=spell, upgrade=upgrade, caster=actor)
    if args.magic_spell:
        spell_actors = {entry["spell"]: entry["actor"]
                        for entry in config["spell_research"].values()}
        config["magicSpell"] = args.magic_spell
        config["magicPreference"] = args.magic_preference
        if args.magic_spell in summoned_status:
            spider = args.magic_spell == "spell-slow"
            config["magicActor"] = "unit-spider" if spider else "unit-scorpion"
            config["magicSourceSpell"] = "spell-summon-spiders" if spider else "spell-summon-scorpions"
            config["magicSourceActor"] = (
                "unit-medivh" if args.race == "human" and spider else
                "unit-warlock" if spider else "unit-conjurer")
        else:
            config["magicActor"] = args.magic_actor or spell_actors.get(
                args.magic_spell, "unit-medivh")
    config["capabilities"] = [spec for spec in capabilities(args.race)
                              if spec["kind"] not in ("actor_order", "owned_actor")]
    for spec in config["capabilities"]:
        if spec["kind"].startswith("enemy_") or (
            spec["kind"] == "autocast" and spec["effect_kind"].startswith("enemy_")
        ):
            spec["owner"] = config["enemy"]
    if args.scenario == "cancellation":
        return run_cancellation(args, config, checkpoint_path, checkpoint_before)
    if args.scenario == "control":
        return run_control(args, config, checkpoint_path, checkpoint_before)
    with tempfile.TemporaryDirectory(prefix="war1gus-curriculum-") as scratch:
        directory = Path(scratch)
        runtime = overlay_runtime(args.runtime.resolve(), directory)
        map_path = generated_map(directory, config, args.seed)
        startup = directory / "start.lua"
        startup.write_text('preferences=preferences or {}\npreferences.RebalancedStats=true\n'
                           'Load("scripts/stratagus.lua")\n'
                           'assert(preferences.RebalancedStats, "rebalanced rules did not load")\n'
                           'SetTitleScreens({})\npreferences.War1gusAiHost="127.0.0.1"\n'
                           'CustomStartup=function()\nInitGameSettings()\n'
                           'math.randomseed(' + str(simulation_seed) + ')\n'
                           'GameSettings.GameType=-1\nRunMap(' + lua(str(map_path)) + ',false)\nExit(0)\nend\n')
        env = os.environ.copy()
        env.update(SDL_VIDEODRIVER="dummy", SDL_AUDIODRIVER="dummy", STRATAGUS_UNBUFFERED_STDIO="1",
                   WAR1GUS_AI_MODE="league-evaluate", WAR1GUS_AI_READ_ONLY="1",
                   WAR1GUS_AI_EVAL_TRAINING_MIXTURE="0", WAR1GUS_AI_TRAIN_PLAYER=str(args.seat),
                   WAR1GUS_AI_SEED=str(args.seed), WAR1GUS_AI_SNAPSHOT=str(checkpoint_path),
                   WAR1GUS_AI_LEAGUE_DIR=str((args.output / "league").resolve()),
                   WAR1GUS_AI_BINARY=str(args.binary.resolve()), WAR1GUS_AI_CHECKPOINT=str(checkpoint_path),
                   WAR1GUS_AI_PORT=str(free_tcp_port()), XDG_STATE_HOME=str(args.output / "state"),
                   WAR1GUS_AI_LOG_PATH=str(args.output / "model.jsonl"),
                   WAR1GUS_AI_EXECUTION_DIAGNOSTICS="1",
                   WAR1GUS_AI_VERBOSE_LOG="1",
                   WAR1GUS_AI_COLLECT_DEMONSTRATIONS="1" if args.mode == "collect" else "0",
                   WAR1GUS_AI_PREFIX_CYCLES=str(args.prefix_cycles))
        with ((args.output / "engine.stdout").open("wb") as engine_stdout,
              (args.output / "engine.stderr").open("wb") as engine_stderr):
            process = subprocess.Popen(
                [str(args.engine.resolve()), "-b", "-r", "-d", str(runtime), "-c", str(startup)],
                cwd=ROOT, env=env, stdout=engine_stdout, stderr=engine_stderr,
                start_new_session=True,
            )
            try:
                process.wait(timeout=1200)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait()
                engine_stderr.write(b"\nCurriculum engine exceeded wall-clock deadline\n")
            returncode = process.returncode
    try:
        checkpoint_after = checkpoint_digest(checkpoint_path)
    except OSError:
        if args.prefix_cycles == 0:
            raise
        checkpoint_after = None
    if checkpoint_after != checkpoint_before and args.prefix_cycles == 0:
        print(f"Input checkpoint changed during curriculum run: {checkpoint_before} -> {checkpoint_after}",
              file=sys.stderr)
        return 2
    with (args.output / "engine.stdout").open() as engine_stdout:
        events = parse_events(engine_stdout)
    prefix_receipt = (prefix_handoff_receipt(events, args.seat, args.prefix_cycles)
                      if args.prefix_cycles > 0 else None)
    model_events = []
    prefix_reason = prefix_receipt["reason"] if prefix_receipt is not None else None
    if prefix_receipt is not None and prefix_reason is None:
        try:
            with (args.output / "model.jsonl").open() as stream:
                model_events = parse_events(stream)
        except OSError:
            prefix_reason = "model-log-missing"
        if prefix_reason is None:
            prefix_reason = prefix_model_audit(
                events, model_events, checkpoint_path, args.seat, prefix_receipt)
    if prefix_receipt is not None:
        if checkpoint_after != checkpoint_before:
            prefix_reason = ("checkpoint-unreadable-after-run" if checkpoint_after is None
                             else "checkpoint-mutated")
    model_identity = curriculum_identity(args.mode, checkpoint_before)
    collection_metadata = None
    if prefix_receipt is not None:
        actual_steps = sum(event.get("type") == "war1gus-ai.prefix-step" and
                           event.get("player") == args.seat and
                           event.get("origin") == "model" and
                           event.get("stage") in ("actor", "action", "entity", "x", "y") and
                           type(event.get("selection")) is int and event["selection"] >= 0 and
                           type(event.get("sequence")) is int and 0 <= event["sequence"] < 2**32
                           for event in events)
        greedy_verified = any(
            event.get("type") == "league_configuration" and
            event.get("snapshot_override") == str(checkpoint_path) and
            event.get("action_selection") == "greedy" and
            event.get("read_only") is True for event in model_events)
        model_identity.update(
            selection=("greedy-prefix-then-teacher" if prefix_receipt["valid"] and
                       greedy_verified else
                       "greedy-prefix-no-handoff" if actual_steps and greedy_verified else
                       "model-prefix-unverified" if actual_steps else "prefix-no-inference"),
            checkpoint_used_for_inference=actual_steps > 0)
        collection_metadata = {
            "type": ("model-prefix-then-teacher" if prefix_receipt["valid"] else
                     "model-prefix-unavailable" if not actual_steps else
                     "model-prefix-only" if prefix_receipt["reason"] in
                     ("early-terminal", "missing-handoff") else
                     "model-prefix-invalid-handoff"),
            "prefix_cycles": args.prefix_cycles,
            "model_step_count": actual_steps,
            "handoff_index": prefix_receipt["handoff_index"],
            "handoff_cycle": prefix_receipt["handoff_cycle"],
            "handoff_player": prefix_receipt["handoff_player"],
            "handoff_origin": prefix_receipt["handoff_origin"],
            "handoff_stage": "actor" if prefix_receipt["valid"] else None,
            "handoff_root": True if prefix_receipt["valid"] else None,
            "handoff_pending_free": True if prefix_receipt["valid"] else None,
            "handoff_last_model_sequence": (
                events[prefix_receipt["handoff_index"]]["last_sequence"]
                if prefix_receipt["valid"] else None),
            "handoff_valid": prefix_receipt["valid"],
            "failure_reason": prefix_reason,
            "checkpoint_sha256_before": checkpoint_before,
            "checkpoint_sha256_after": checkpoint_after,
            "checkpoint_unchanged": checkpoint_before == checkpoint_after,
        }
    elif args.mode == "collect":
        collection_metadata = {
            "type": "teacher-only", "prefix_cycles": 0, "model_step_count": 0,
            "checkpoint_sha256_before": checkpoint_before,
            "checkpoint_sha256_after": checkpoint_after,
            "checkpoint_unchanged": checkpoint_before == checkpoint_after,
        }
    if args.mode == "collect" and args.scenario == "match":
        collection_metadata["requested_opponent_ai_type"] = args.opponent_ai
    cargo_ready = [event for event in events if event.get("type") == "curriculum_precondition_ready"
                   and event.get("source") == "saved-unit-cargo"
                   and event.get("player") == args.seat and event.get("held", 0) > 0
                   and isinstance(event.get("resource_id"), (str, int))]
    seed_events = [event for event in events if event.get("type") == "curriculum_rng_config"]
    seed_recorded = (len(seed_events) == 1 and seed_events[0].get("layout_seed") == args.seed
                     and seed_events[0].get("lua_seed") == simulation_seed
                     and seed_events[0].get("native_init_seed") == NATIVE_INIT_SEED
                     and seed_events[0].get("native_mode") == "InitSyncRand-fixed")
    worker_events = [event for event in events if event.get("type") == "curriculum_workers"]
    worker_inventory = worker_events[0] if len(worker_events) == 1 else None
    workers_recorded = (worker_inventory is not None and
                        worker_inventory.get("player") == args.seat and
                        worker_inventory.get("requested_primary") == args.starting_workers and
                        worker_inventory.get("actual_primary") == args.starting_workers and
                        isinstance(worker_inventory.get("actual_owned"), int) and
                        worker_inventory["actual_owned"] >= args.starting_workers)
    context_events = [event for event in events
                      if event.get("type") == "curriculum_initial_context"]
    initial_context = context_events[0] if len(context_events) == 1 else None
    context_players = initial_context.get("players", []) if initial_context else []
    context_units = initial_context.get("units", []) if initial_context else []
    match_roster = (match_starting_roster(initial_context or {}, args.starting_workers,
                                          args.starting_roads)
                    if args.scenario == "match" else None)
    context_recorded = (len(context_players) == 4 and
                        {player.get("player") for player in context_players} == set(range(4)) and
                        all(player.get("active_units", 0) >=
                            (args.starting_workers + 1 if args.scenario == "match" or
                             player["player"] == args.seat else 6)
                            and player.get("gold") == args.gold and player.get("wood") == args.wood
                            for player in context_players) and
                        all(any(unit.get("owner") == player["player"] and
                                unit.get("ident") == "unit-" + player["race"] + "-town-hall" and
                                unit.get("active") is True for unit in context_units)
                            for player in context_players) and
                        all(sum(unit.get("owner") == player["player"] and
                                unit.get("ident") == ("unit-peon" if player["race"] == "orc"
                                                      else "unit-peasant") and
                                unit.get("active") is True for unit in context_units) >=
                            (args.starting_workers if args.scenario == "match" else 5)
                            for player in context_players if player["player"] != args.seat) and
                        sum(unit.get("owner") == 15 and unit.get("ident") == "unit-gold-mine" and
                            unit.get("held", 0) > 0 for unit in context_units) >=
                            (4 if args.scenario == "match" else 12) and
                        initial_context.get("forest_tiles", 0) > 0 and
                        initial_context.get("size") == args.size and
                        (match_roster is None or match_roster["valid"]))
    if match_roster is not None and initial_context is not None:
        initial_context = {**initial_context, "starting_roster": match_roster}
    match_end_stats = [event for event in events
                       if event.get("type") == "curriculum_match_end_stats"]
    match_terminal = [event for event in events if event.get("type") == "curriculum_end"]
    match_opponents_ready = [event for event in events
                             if event.get("type") == "curriculum_match_opponents_ready"]
    match_outcome_recorded = (len(match_terminal) == 1 and
                              match_terminal[0].get("outcome") in
                              ("victory", "defeat", "draw", "timeout") and
                              len(match_end_stats) == 4 and
                              {event.get("player") for event in match_end_stats} ==
                              set(range(4)) and
                              len(match_opponents_ready) == 1 and
                              match_opponents_ready[0].get("player") == args.seat and
                              match_opponents_ready[0].get("local_player") == args.seat and
                              match_opponents_ready[0].get("opponents") == 3 and
                              not any(event.get("type") == "curriculum_match_precondition_failed"
                                      for event in events))
    own_context = next((player for player in context_players
                        if player.get("player") == args.seat), None)
    result = report(events, args.race, args.mode,
                    None if args.mode == "collect" else args.output / "capabilities.result.json",
                    model_identity=model_identity,
                    learning_contract=MANIFEST["learning_contract"],
                    completed=not returncode and
                    any(event["type"] == "curriculum_end" for event in events) and
                    any(event["type"] == "curriculum_rules" and event.get("rebalanced_stats") is True
                        for event in events) and
                    not any(event.get("type") == "execution_dropped" and event.get("count", 0) > 0
                            for event in events) and
                    (args.scenario != "cargo" or len(cargo_ready) == 2 and
                     len({event["actor"] for event in cargo_ready}) == 2 and
                     len({event["resource_id"] for event in cargo_ready}) == 2 and
                     not any(event.get("type") == "curriculum_precondition_failed"
                             for event in events)) and seed_recorded and workers_recorded and
                    (args.scenario not in ("economy-diverse", "match") or context_recorded) and
                    (args.scenario != "match" or match_outcome_recorded),
                    expected_player=args.seat,
                    initial_resources={"gold": own_context["gold"], "wood": own_context["wood"]}
                    if args.scenario in ("economy-diverse", "match") and own_context else
                    {"gold": args.gold, "wood": args.wood},
                    initial_workers={"requested_primary": args.starting_workers,
                                     "actual_primary": worker_inventory.get("actual_primary")
                                     if worker_inventory else None,
                                     "actual_owned": worker_inventory.get("actual_owned")
                                     if worker_inventory else None},
                    map_size=initial_context["size"] if args.scenario in ("economy-diverse", "match")
                    and initial_context else args.size,
                    seeds={"layout": args.seed, "lua": simulation_seed,
                           "native_initialization": "InitSyncRand-fixed" if seed_recorded else None,
                           "native_init_seed": NATIVE_INIT_SEED if seed_recorded else None},
                    initial_context=initial_context if args.scenario in ("economy-diverse", "match") else None,
                    collection_metadata=collection_metadata,
                    opponent_ai_type=args.opponent_ai)
    if args.mode == "collect":
        if prefix_receipt is not None:
            collection_metadata["native_outcome"] = (
                match_terminal[0].get("outcome") if len(match_terminal) == 1 else None)
            collection_metadata["native_run_completed"] = result["completed"]
            if not result["completed"] and prefix_reason is None:
                prefix_reason = "native-run-incomplete"
            if prefix_reason is None:
                result["promoted_records"] = promote_corpus(
                    events, args.output / "demonstrations.jsonl", args.race,
                    handoff_index=prefix_receipt["handoff_index"])
            else:
                (args.output / "demonstrations.jsonl").write_text("")
                result["promoted_records"] = 0
            if result["promoted_records"] == 0 and prefix_reason is None:
                prefix_reason = "no-post-handoff-effect-backed-teacher-rows"
            collection_metadata["failure_reason"] = prefix_reason
            result["completed"] = result["completed"] and prefix_reason is None
        else:
            result["promoted_records"] = promote_corpus(
                events, args.output / "demonstrations.jsonl", args.race)
        (args.output / "capabilities.result.json").write_text(json.dumps(result, indent=2) + "\n")
    if not result["completed"]:
        print((f"Model-prefix collection failed: {prefix_reason}; "
               if prefix_receipt is not None else
               "Engine run incomplete, rebalanced rules missing, or execution diagnostics dropped; ") +
              "inspect engine.stdout/engine.stderr", file=sys.stderr)
        return 2
    if args.mode == "collect" and result["promoted_records"] == 0:
        print("No demonstrated action produced a verified real effect; corpus is empty", file=sys.stderr)
        return 2
    print(json.dumps({key: value for key, value in result.items() if key != "events"}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
