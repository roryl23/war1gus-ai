const SUMMON_SPELLS = Dict(
 "unit-scorpion" => "spell-summon-scorpions", "unit-water-elemental" => "spell-summon-elemental",
 "unit-spider" => "spell-summon-spiders", "unit-daemon" => "spell-summon-daemon",
 "unit-the-dead" => "spell-raise-dead")
const CAST_EFFECTS = Dict(
 "spell-healing" => ("own_hp", "HitPoints"), "spell-invisibility" => ("own_status", "Invisible"),
 "spell-unholy-armor" => ("own_status", "UnholyArmor"), "spell-freeze" => ("enemy_status", "Slow"),
 "spell-rain-of-fire" => ("enemy_hp", "spell-rain-of-fire"),
 "spell-poison-cloud" => ("enemy_hp", "spell-poison-cloud"), "spell-hail" => ("enemy_hp", "HitPoints"),
 "spell-far-seeing" => ("unit", "unit-revealer"), "spell-dark-vision" => ("unit", "unit-revealer"))
const AUTO_EFFECTS = merge(
 Dict(spell => (kind, kind == "enemy_hp" ? "HitPoints" : target)
      for (spell, (kind, target)) in CAST_EFFECTS if target != "unit-revealer"),
 Dict(spell => ("unit", unit) for (unit, spell) in SUMMON_SPELLS))

"""Build the ordered capability menu. The teacher consumes this order, not dictionary order."""
function capabilities(race)
 roster = MANIFEST["normal_races"][race]
 shared = MANIFEST["shared"]
 entries = Dict{String,Any}[]
 function add(key, kind, id, verb; extras...)
  push!(entries, obj(; key="$race:$key", kind, id, verb, extras...))
 end
 for id in Iterators.flatten((roster["buildings"], shared["construction"]))
  add("build-at:$id", id == "unit-road" ? "road" : "unit", id, "build-at")
 end
 hall = roster["first_hall"]
 add("build-at:$hall", "unit", "unit-$race-town-hall", "build-at"; argument=hall)
 for id in roster["train"]
  add("train:$id", "unit", id, "train")
 end
 for id in roster["summons"]
  add("summon:$id", "unit", id, "cast-position"; argument=SUMMON_SPELLS[id])
 end
 hero_summons = race == "human" ? ("unit-spider", "unit-daemon") : ()
 for id in hero_summons
  add("hero-summon:$id", "unit", id, "cast-position"; argument=SUMMON_SPELLS[id])
 end
 if race == "human"
  add("hero-spider:spell-slow", "enemy_status", "Slow", "cast-unit"; argument="spell-slow")
 end
 for id in Iterators.flatten((roster["research"], shared["dynamic_research"][race]))
  stat = field(shared["stat_research"][race], id)
  if isnothing(stat)
   add("research:$id", "research", id, "research"; unlocks_spell=shared["spell_research"][race][id]["spell"])
  else
   add("research:$id", "research", id, "research"; stat_unit=stat[1], stat_field=stat[2])
  end
 end
 for spell in roster["spells"]
  haskey(CAST_EFFECTS, spell) || continue
  kind, target = CAST_EFFECTS[spell]
  targeted = endswith(kind, "status") || kind == "own_hp" || spell == "spell-hail"
  add("cast:$spell", kind, target, targeted ? "cast-unit" : "cast-position"; argument=spell)
 end
 add("deposited:gold", "resource", "gold", "resource"; argument="gold")
 add("deposited:wood", "resource", "wood", "resource-location"; argument="wood")
 mode = roster["catapult_hold_fire"]
 add("unit-mode:$mode", "mode", mode, "unit-mode")
 add("unit-mode:restore", "mode", replace(mode, "-noattack" => ""), "unit-mode")
 human = race == "human"
 add("summoned-status", "enemy_status", human ? "Poison" : "Slow", "cast-unit";
     argument=human ? "spell-poison" : "spell-slow")
 for verb in shared["orders"]
  verb in ("build-at", "train", "research", "cast-position", "cast-unit", "unit-mode",
           "cast-auto", "resource", "resource-location") && continue
  add("order:$verb", "actor_order", verb, verb)
 end
 for spell in roster["spells"]
  haskey(AUTO_EFFECTS, spell) || continue
  kind, target = AUTO_EFFECTS[spell]
  add("cast-auto:$spell", "autocast", spell, "cast-auto"; effect_kind=kind, effect_id=target)
 end
 for id in hero_summons
  spell = SUMMON_SPELLS[id]
  add("hero-cast-auto:$spell", "autocast", spell, "cast-auto"; effect_kind="unit", effect_id=id)
 end
 for id in Iterators.flatten((roster["summons"], hero_summons))
  spell = field(shared["summoned_abilities"], id)
  isnothing(spell) && continue
  add("cast-auto:$spell", "autocast", spell, "cast-auto";
      effect_kind="enemy_status", effect_id=spell == "spell-slow" ? "Slow" : "Poison")
 end
 for (category, ids) in (("trained", roster["train"]), ("hero", roster["heroes"]),
                         ("summon", roster["summons"]), ("hero-summon", hero_summons))
  for id in ids, verb in ("move", "attack", "stop", "stand-ground")
   verb == "attack" && id in (roster["worker"], "unit-grizelda", "unit-garona", "unit-wounded-lothar") && continue
   verb == "move" && id == "unit-wounded-lothar" && continue
   add("owned-$category:$id:$verb", "owned_actor", id, verb)
  end
 end
 return entries
end

function audit_catalog(events, race, specs, player=nothing)
 catalog = Set((field(e, "actor"), field(e, "verb"), field(e, "argument"))
               for e in events if field(e, "type") == "curriculum_catalog")
 ends = [e for e in events if field(e, "type") == "curriculum_catalog_end"]
 required = Set((s["verb"], field(s, "argument", s["id"])) for s in specs
                if !(s["kind"] in ("actor_order", "owned_actor", "resource")))
 unclassified = [obj(; actor, verb, argument) for (actor, verb, argument) in sort!(collect(catalog))
                 if !((verb, argument) in required)]
 receipt = length(ends) == 1 ? only(ends) : nothing
 ok = !isempty(catalog) && field(receipt, "count") == length(catalog) &&
      field(receipt, "rebalanced_stats") === true &&
      (isnothing(player) || field(receipt, "player") == player) && isempty(unclassified)
 return obj(; ok, entries=length(catalog), unclassified, player=field(receipt, "player"))
end

"""Validate the observed opening, not just the requested map parameters."""
function match_starting_roster(context, workers, roads, requested_halls=1)
 players = field(context, "players", [])
 units = field(context, "units", [])
 road_units = [u for u in units if field(u, "ident") == "unit-road"]
 forces = Dict{String,Any}[]
 for p in players
  player, race = field(p, "player"), field(p, "race")
  worker = race == "orc" ? "unit-peon" : "unit-peasant"
  owned = [field(u, "ident") for u in units if field(u, "active") === true && field(u, "owner") == player]
  halls = count(==("unit-$race-town-hall"), owned)
  actual = count(==(worker), owned)
  push!(forces, obj(; player, race, observed_halls=halls, observed_workers=actual,
                    observed_other_units=length(owned) - halls - actual))
 end
 neutral = [obj(x=field(u, "x"), y=field(u, "y")) for u in road_units
            if field(u, "owner") == 15 && field(u, "active") === true]
 valid = length(forces) == 4 && Set(f["player"] for f in forces) == Set(0:3) &&
         (requested_halls == 1 || requested_halls == 0 && roads == 0) &&
         count(u -> endswith(field(u, "ident", ""), "-town-hall"), units) == 4 * requested_halls &&
         all(f["race"] in ("human", "orc") && f["observed_halls"] == requested_halls &&
             f["observed_workers"] == workers && f["observed_other_units"] == 0 &&
             field(p, "active_units") == workers + requested_halls
             for (p, f) in zip(players, forces)) &&
         length(neutral) == length(road_units) == 4 * roads &&
         all(r["x"] isa Int && r["y"] isa Int for r in neutral)
 return obj(; requested_workers_per_force=workers, requested_halls_per_force=requested_halls,
            requested_neutral_roads_per_force=roads,
            forces, observed_neutral_roads=neutral, valid)
end
