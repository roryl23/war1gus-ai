const ORDER_ACTIONS = Dict(
    "stop" => 1, "stand-ground" => 2, "follow" => 3, "move" => 5,
    "attack" => 6, "attack-ground" => 7, "patrol" => 16, "repair" => 19,
    "return-goods" => 20,
)
const DAMAGING_SPELLS = Set(("spell-rain-of-fire", "spell-poison-cloud", "spell-hail", "spell-poison"))

actor_moved(effect) = (field(effect, "before_x"), field(effect, "before_y")) !=
                      (field(effect, "after_x"), field(effect, "after_y"))

function order_observed(verb, publication, effect)
    if verb in ("move", "explore")
        return field(effect, "type") == "actor_effect" &&
               all(k -> haskey(effect, k), ("before_x", "before_y", "after_x", "after_y")) &&
               actor_moved(effect)
    elseif verb == "repair"
        return field(effect, "type") == "actor_effect" && haskey(effect, "before_hp") &&
               haskey(effect, "after_hp") && effect["after_hp"] > effect["before_hp"]
    end
    field(effect, "type") == "order_effect" || return false
    if verb == "stop"
        return field(effect, "before_action") isa Integer && effect["before_action"] != 1 &&
               field(effect, "after_action") == 1
    end
    return field(effect, "after_action") == get(ORDER_ACTIONS, verb, -1)
end

# Equal records can represent distinct decisions, even on the same cycle. Keep
# references to the original events, and compare stream positions by identity.
struct EvidenceIndex{E}
    by_type::Dict{String,Vector{E}}
    positions::IdDict{Any,Int}
    publications::Vector{E}
end

EvidenceIndex{E}() where E = EvidenceIndex(Dict{String,Vector{E}}(), IdDict{Any,Int}(), E[])

function index_evidence!(index::EvidenceIndex{E}, events, rows) where E
    for i in rows
        event = events[i]
        index.positions[event] = i
        kind = field(event, "type")
        kind isa AbstractString || continue
        push!(get!(Vector{E}, index.by_type, kind), event)
        if kind == "war1gus-ai.publish" && field(event, "published") === true
            push!(index.publications, event)
        end
    end
    return index
end

EvidenceIndex(events) = index_evidence!(EvidenceIndex{eltype(events)}(), events, eachindex(events))

struct EvidenceStream{E}
    index::EvidenceIndex{E}
    race::String
    mode::String
    prepared::Union{Nothing,AbstractDict}
    prepared_valid::Bool
    executed_batches::Union{Nothing,AbstractVector}
end

function EvidenceStream(index::EvidenceIndex, race, mode, prepared, executed_batches)
    restored = get(index.by_type, "curriculum_restore_ready", ())
    prepared_valid = prepared !== nothing && length(restored) == 1 &&
        field(only(restored), "teacher_hooks") === false &&
        all(k -> field(only(restored), k) == field(prepared, k),
            ("player", "builder", "foundation", "trainer", "researcher", "building_ident",
             "trainee", "upgrade", "x", "y", "cycle", "gold", "wood", "slots", "builder_contained"))
    return EvidenceStream(index, race, mode, prepared, prepared_valid, executed_batches)
end

Base.getindex(stream::EvidenceStream{E}, kind::String) where E = get!(Vector{E}, stream.index.by_type, kind)
actor_changes(stream) = Iterators.flatten((stream["actor_effect"], stream["order_effect"]))

function within_cycles(start, event, duration=3000)
    cycle = field(event, "cycle")
    return cycle isa Integer && 0 <= cycle - start <= duration
end

function unique_evidence(predicate, events)
    found = nothing
    for event in events
        predicate(event) || continue
        found === nothing || return nothing
        found = event
    end
    return found
end

function executed_cancellation(stream, publication, receipt)
    batches = stream.executed_batches
    prepared = stream.prepared
    (prepared === nothing || batches === nothing || isempty(batches)) && return false
    field(publication, "sequence") isa Int || return false
    identity_fields = ("sequence", "player", "actor", "verb")
    execution = unique_evidence(batches) do batch
        all(k -> batch[k] == field(publication, k), identity_fields) &&
            prepared["cycle"] < publication["cycle"] <= batch["cycle"] <= receipt["cycle"]
    end
    execution === nothing && return false

    # A queued duplicate can be published but fail validation at execution.
    # Require one exact decision identity and no later batch for this actor.
    decision = unique_evidence(stream.index.publications) do other
        all(k -> field(other, k) == execution[k], identity_fields) &&
            prepared["cycle"] < field(other, "cycle", -1) <= execution["cycle"]
    end
    decision === nothing && return false
    return !any(batch["actor"] == execution["actor"] && batch["player"] == execution["player"] &&
                batch !== execution && execution["cycle"] <= batch["cycle"] <= receipt["cycle"]
                for batch in batches)
end

function positive_refund(receipt)
    gold, wood = field(receipt, "refund_gold"), field(receipt, "refund_wood")
    return gold isa Int && wood isa Int && gold >= 0 && wood >= 0 && (gold > 0 || wood > 0)
end

function cancelled_job(stream, publication)
    stream.prepared_valid || return false
    prepared = stream.prepared
    role, action, kind, argument, building = if publication["verb"] == "cancel-training"
        ("trainer", 10, "training-cancelled", "trainee", "town-hall")
    else
        ("researcher", 12, "research-cancelled", "upgrade", "blacksmith")
    end
    field(publication, "actor") == prepared[role] &&
        field(publication, "player") == prepared["player"] &&
        field(publication, "actor_current_action") == action &&
        field(publication, "actor_ident") == "unit-$(stream.race)-$building" || return false
    return any(stream[kind]) do receipt
        field(receipt, "actor") == publication["actor"] &&
            field(receipt, "owner") == publication["player"] &&
            field(receipt, "ident") == prepared[argument] &&
            field(receipt, "progress") isa Int && receipt["progress"] > 0 &&
            positive_refund(receipt) && within_cycles(publication["cycle"], receipt, 128) &&
            stream.index.positions[receipt] > stream.index.positions[publication] &&
            executed_cancellation(stream, publication, receipt)
    end
end

function cancelled_build(stream, publication)
    field(publication, "actor_current_action") == 13 || return false
    actor, prepared = field(publication, "actor"), stream.prepared
    pos = stream.index.positions
    for receipt in stream["construction-cancelled"]
        field(receipt, "actor") == actor && field(receipt, "unit") == actor &&
            field(receipt, "owner") == field(publication, "player") &&
            within_cycles(publication["cycle"], receipt) && pos[receipt] > pos[publication] || continue
        if prepared !== nothing
            stream.prepared_valid && actor == prepared["foundation"] &&
                field(receipt, "ident") == prepared["building_ident"] &&
                field(receipt, "x") == prepared["x"] && field(receipt, "y") == prepared["y"] &&
                positive_refund(receipt) && executed_cancellation(stream, publication, receipt) || continue
            any(field(spawn, "unit") == receipt["unit"] && pos[publication] < pos[spawn] < pos[receipt]
                for spawn in stream["unit_spawn_effect"]) && continue
        else
            starts = stream["construction_start_effect"]
            i = findlast(starts) do start
                field(start, "unit") == receipt["unit"] && pos[start] < pos[publication]
            end
            i === nothing && continue
            origin = starts[i]
            all(k -> field(origin, k) == field(receipt, k), ("ident", "owner", "x", "y")) || continue
            any(field(spawn, "unit") == receipt["unit"] && pos[origin] < pos[spawn] <= pos[receipt]
                for spawn in stream["unit_spawn_effect"]) && continue
        end
        # This native receipt is emitted only after Remove + UnitLost.
        return true
    end
    return false
end

spent(stream, start, finish) = any(start <= e["cycle"] <= finish for e in stream["resource_spend"])

function producer_lost(stream, actor, start, finish)
    return any(stream["unit_effect"]) do change
        field(change, "target") == actor && start < stream.index.positions[change] <= finish &&
            ((field(change, "field") == "Ident" && field(change, "before") != field(change, "after")) ||
             (field(change, "field") == "HitPoints" && field(change, "after", 1) <= 0))
    end
end

function superseded(stream, publication, effect; same_player=false)
    pos = stream.index.positions
    return any(field(other, "actor") == field(publication, "actor") &&
               (!same_player || field(other, "player") == field(publication, "player")) &&
               pos[publication] < pos[other] <= pos[effect] for other in stream.index.publications)
end

function active_job(stream, publication, action, completed)
    # A queued order on an already busy producer cannot identify a new job.
    actor, cycle = field(publication, "actor"), publication["cycle"]
    pos = stream.index.positions
    start, finish = pos[publication], pos[completed]
    (finish <= start || field(publication, "actor_current_action") == action) && return false
    entry = unique_evidence(stream["order_effect"]) do order
        field(order, "actor") == actor && start < pos[order] <= finish &&
            field(order, "after_action") == action && field(order, "before_action") != action &&
            within_cycles(cycle, order, 128)
    end
    entry === nothing && return false
    superseded(stream, publication, completed) && return false
    producer_lost(stream, actor, start, finish) && return false
    exited = false
    for order in stream["order_effect"]
        field(order, "actor") == actor && pos[entry] < pos[order] <= finish || continue
        exited && return false
        field(order, "before_action") == action && field(order, "after_action") == 1 &&
            completed["cycle"] - order["cycle"] <= 128 || return false
        exited = true
    end
    return true
end

function prior_research_cancelled(stream, prior, publication)
    # A cancellation has no publication ID. Only a native entry on a previously
    # idle producer can tie that receipt to the prior attempt.
    field(prior, "actor_current_action") == 12 && return false
    actor = field(prior, "actor")
    pos = stream.index.positions
    for receipt in stream["research-cancelled"]
        field(receipt, "actor") == actor && field(receipt, "owner") == field(publication, "player") &&
            field(receipt, "ident") == field(publication, "argument_value") &&
            pos[prior] < pos[receipt] < pos[publication] || continue
        any(field(entry, "actor") == actor && field(entry, "before_action") != 12 &&
            field(entry, "after_action") == 12 && pos[prior] < pos[entry] < pos[receipt] &&
            within_cycles(prior["cycle"], entry, 128) for entry in stream["order_effect"]) || continue
        any(field(birth, "slot") == actor && pos[prior] < pos[birth] <= pos[receipt]
            for birth in stream["unit_birth"]) && continue
        producer_lost(stream, actor, pos[prior], pos[receipt]) && continue
        return true
    end
    return false
end

function ambiguous_research_publication(stream, publication, completed)
    pos = stream.index.positions
    for other in stream.index.publications
        other === publication && continue
        field(other, "verb") == "research" &&
            field(other, "argument_value") == field(publication, "argument_value") &&
            field(other, "player") == field(publication, "player") && pos[other] < pos[completed] || continue
        pos[other] > pos[publication] && return true
        prior_research_cancelled(stream, other, publication) || return true
    end
    return false
end

function completed_research_job(stream, publication, completed)
    actor = field(publication, "actor")
    pos = stream.index.positions
    start, finish = pos[publication], pos[completed]
    field(publication, "actor_current_action") != 12 && field(completed, "before") == "A" &&
        field(completed, "after") == "R" && finish > start || return false
    for order in stream["order_effect"]
        stop = pos[order]
        field(order, "actor") == actor && field(order, "before_action") == 12 &&
            field(order, "after_action") == 1 && start < stop < finish &&
            within_cycles(order["cycle"], completed, RESEARCH_SNAPSHOT_CADENCE) &&
            active_job(stream, publication, 12, order) || continue
        # active_job already excludes accepted cancellations, death and Ident
        # changes through the exit. Later jobs cannot undo this completion.
        any(field(e, "slot") == actor && start < pos[e] <= stop for e in stream["unit_birth"]) && continue
        any(field(e, "unit") == actor && start < pos[e] <= stop for e in stream["unit_spawn_effect"]) && continue
        if field(publication, "actor_ident") !== nothing
            any(field(e, "actor") == actor && field(e, "actor_ident") != publication["actor_ident"] &&
                start < pos[e] <= stop for e in stream["war1gus-ai.construction"]) && continue
        end
        return true
    end
    return false
end

function research_completion_cycle(stream, spec, publication, done)
    cycle = publication["cycle"]
    pos = stream.index.positions
    # A teacher can record the exact completion before the periodic Allow poll.
    for change in stream["command_effect"]
        field(change, "key") == spec["key"] && field(change, "actor") == field(publication, "actor") &&
            field(change, "publication_cycle") == cycle && field(change, "before") != "R" &&
            field(change, "after") == "R" && cycle <= field(change, "cycle", -1) <= done["cycle"] &&
            pos[publication] < pos[change] < pos[done] && active_job(stream, publication, 12, change) || continue
        return change["cycle"]
    end
    # Only evaluation can use an earlier 12 -> 1 exit to bridge a successor job.
    if active_job(stream, publication, 12, done) ||
       (stream.mode == "evaluate" && completed_research_job(stream, publication, done))
        return done["cycle"]
    end
    return nothing
end

function research_stat_observed(stream, spec, publication, completion_cycle)
    for change in stream["research_stat_effect"]
        field(change, "key") == spec["key"] && field(change, "field") == spec["stat_field"] &&
            field(change, "before") != field(change, "after") &&
            within_cycles(completion_cycle, change, 128) || continue
        if any(field(e, "target") == field(change, "actor") &&
               field(e, "owner") == field(publication, "player") &&
               field(e, "field") == spec["stat_field"] && field(e, "before") == field(change, "before") &&
               field(e, "after") == field(change, "after") && field(e, "cycle") == field(change, "cycle")
               for e in stream["unit_effect"])
            return true
        end
    end
    return false
end

function spell_unlocked(stream, spec, publication, done)
    probe = field(MANIFEST["shared"]["spell_research"][stream.race], spec["id"])
    (probe === nothing || isempty(probe)) && return false
    for effect in stream["research_spell_availability_effect"]
        field(effect, "key") == spec["key"] && field(effect, "upgrade") == spec["id"] &&
            field(effect, "spell") == probe["spell"] && field(effect, "player") == field(publication, "player") &&
            field(effect, "mode") == stream.mode && field(effect, "attempt_cycle") === nothing &&
            field(effect, "baseline_cycle") isa Integer && 0 <= effect["baseline_cycle"] <= publication["cycle"] &&
            field(effect, "actor_ident") == probe["actor"] && field(effect, "actor") isa Integer &&
            field(effect, "verb") == probe["verb"] && field(effect, "before") === false &&
            field(effect, "after") === true && field(effect, "target_kind") == probe["target_kind"] &&
            field(effect, "allow_before") isa AbstractString && effect["allow_before"] != "R" &&
            field(effect, "allow_after") == "R" && within_cycles(done["cycle"], effect, 128) || continue

        # Availability must change without consuming mana, affecting health,
        # executing the spell, or changing any of the probe's preconditions.
        all(k -> field(effect, k) isa Integer,
            ("mana_before", "hp_before", "spell_executions_before", "diagnostic_drops_before")) || continue
        effect["mana_before"] == field(effect, "mana_after") &&
            effect["hp_before"] == field(effect, "hp_after") &&
            field(effect, "target_hp_before") == field(effect, "target_hp_after") &&
            effect["spell_executions_before"] == field(effect, "spell_executions_after") &&
            effect["diagnostic_drops_before"] == field(effect, "diagnostic_drops_after") &&
            field(effect, "precondition_same") === true && field(effect, "precondition_before") isa AbstractString &&
            !isempty(effect["precondition_before"]) &&
            effect["precondition_before"] == field(effect, "precondition_after") || continue
        if probe["verb"] == "cast-unit"
            field(effect, "target") isa Integer || continue
        else
            field(effect, "x") isa Integer && field(effect, "y") isa Integer || continue
        end
        return true
    end
    return false
end

function research_observed(stream, spec, publication)
    for done in stream["capability_effect"]
        field(done, "key") == spec["key"] && field(done, "cycle", -1) >= publication["cycle"] &&
            field(done, "after") == "R" && field(done, "before") != "R" || continue
        # A shared upgrade effect cannot identify overlapping model jobs.
        stream.mode == "evaluate" && ambiguous_research_publication(stream, publication, done) && continue
        completion = research_completion_cycle(stream, spec, publication, done)
        completion === nothing && continue
        haskey(spec, "stat_field") && research_stat_observed(stream, spec, publication, completion) && return true
        haskey(spec, "unlocks_spell") && spell_unlocked(stream, spec, publication, done) && return true
    end
    return false
end

function hit_near(hit, x, y, radius)
    return field(hit, "x") isa Integer && field(hit, "y") isa Integer && x isa Integer && y isa Integer &&
           max(abs(hit["x"] - x), abs(hit["y"] - y)) <= radius
end

function spell_damage_observed(stream, publication, execution)
    actor, target = field(publication, "actor"), field(execution, "target")
    hail = field(execution, "spell") == "spell-hail"
    field(publication, "actor_current_action") in (6, 7) && return false
    for hit in stream["execution_damage"]
        field(hit, "actor") == actor && field(hit, "amount", 0) > 0 &&
            within_cycles(execution["cycle"], hit) || continue
        if hail || target in (nothing, -1)
            hit_near(hit, field(execution, "x"), field(execution, "y"), hail ? 2 : 4) || continue
        else
            target >= 0 && field(hit, "target") == target || continue
        end
        any(field(order, "actor") == actor && field(order, "after_action") in (6, 7) &&
            field(order, "cycle", -1) <= hit["cycle"] for order in actor_changes(stream)) && continue
        any(field(other, "actor") == actor && field(other, "verb") in ("attack", "attack-ground") &&
            field(other, "cycle", -1) <= hit["cycle"] for other in stream.index.publications) && continue

        # Hail missiles persist up to 628 cycles after a cast.
        source = unique_evidence(stream["execution_spell"]) do other
            field(other, "actor") == actor && field(other, "spell") in DAMAGING_SPELLS &&
                publication["cycle"] - 628 <= field(other, "cycle", -1) <= hit["cycle"]
        end
        source == execution || continue
        if any(field(e, "target") == field(hit, "target") && field(e, "owner") != field(publication, "player") &&
               field(e, "field") == "HitPoints" && field(e, "after", 0) < field(e, "before", 0) &&
               within_cycles(hit["cycle"], e, 128) for e in stream["unit_effect"])
            return true
        end
    end
    return false
end

function spell_result(stream, spec, publication, execution)
    kind = field(spec, "effect_kind", spec["kind"])
    ident = field(spec, "effect_id", spec["id"])
    if kind == "enemy_hp"
        return spell_damage_observed(stream, publication, execution)
    elseif kind in ("own_hp", "enemy_status", "own_status")
        attribute = kind == "own_hp" ? "HitPoints" : ident
        return any(field(e, "target") == field(execution, "target") && field(e, "field") == attribute &&
                   within_cycles(execution["cycle"], e) && e["after"] > e["before"] &&
                   (field(e, "owner") == field(publication, "player")) == startswith(kind, "own_")
                   for e in stream["unit_effect"])
    elseif kind == "unit"
        return any(field(e, "actor") == field(publication, "actor") && field(e, "ident") == ident &&
                   field(e, "owner") == field(publication, "player") && within_cycles(execution["cycle"], e)
                   for e in stream["unit_spawn_effect"])
    end
    return false
end

at_published_site(event, publication) = field(event, "x") == field(publication, "argument_x") &&
                                       field(event, "y") == field(publication, "argument_y")

function spell_observed(stream, spec, publication, spell, automatic)
    return any(stream["execution_spell"]) do execution
        within_cycles(publication["cycle"], execution) && field(execution, "actor") == field(publication, "actor") &&
            field(execution, "spell") == spell && field(execution, "automatic") === automatic &&
            (field(publication, "argument_target") === nothing || field(execution, "target") == publication["argument_target"]) &&
            (field(publication, "argument_x") === nothing || at_published_site(execution, publication)) &&
            spell_result(stream, spec, publication, execution)
    end
end

function created(stream, spec, publication)
    cycle = publication["cycle"]
    first_hall = spec["verb"] == "build-at" && field(spec, "argument") == MANIFEST["normal_races"][stream.race]["first_hall"]
    produced = first_hall ? field(spec, "argument", spec["id"]) : spec["id"]
    for birth in stream["unit_spawn_effect"]
        field(birth, "ident") == produced && field(birth, "owner") == field(publication, "player") &&
            field(birth, "cycle", -1) >= cycle || continue
        if spec["verb"] == "train"
            field(birth, "actor") == field(publication, "actor") && active_job(stream, publication, 10, birth) && return true
            continue
        end
        at_published_site(birth, publication) && active_job(stream, publication, 17, birth) || continue
        any(field(start, "actor") == field(publication, "actor") && field(start, "unit") == field(birth, "unit") &&
            field(start, "ident") == produced && at_published_site(start, publication) &&
            cycle <= field(start, "cycle", -1) <= birth["cycle"] for start in stream["construction_start_effect"]) || continue
        if first_hall
            spent(stream, cycle, birth["cycle"]) || continue
            any(field(change, "field") == "Ident" && field(change, "target") == field(birth, "unit") &&
                field(change, "before") == produced && field(change, "after") == spec["id"] &&
                within_cycles(birth["cycle"], change) for change in stream["unit_effect"]) || continue
        end
        return true
    end
    return false
end

function road_observed(stream, publication)
    cycle = publication["cycle"]
    for start in stream["construction_start_effect"]
        field(start, "actor") == field(publication, "actor") && field(start, "ident") == "unit-road" &&
            field(start, "cycle", -1) >= cycle && at_published_site(start, publication) || continue
        if any(field(spawn, "unit") == field(start, "unit") && field(spawn, "ident") == "unit-road" &&
               field(spawn, "owner") == 15 && at_published_site(spawn, publication) &&
               start["cycle"] <= field(spawn, "cycle", -1) && active_job(stream, publication, 17, spawn) &&
               spent(stream, cycle, spawn["cycle"]) for spawn in stream["unit_spawn_effect"])
            return true
        end
    end
    return false
end

function deposit_observed(stream, publication; resource=nothing)
    return any(field(e, "actor") == field(publication, "actor") && field(e, "player") == field(publication, "player") &&
               (resource === nothing || field(e, "resource") == resource) && field(e, "amount", 0) > 0 &&
               within_cycles(publication["cycle"], e) for e in stream["resource_deposit_effect"])
end

function follow_observed(stream, publication, order)
    # Formation requires movement from both units after the Follow transition.
    leader, actor = field(publication, "argument_target"), field(publication, "actor")
    leader == actor && return false
    pos = stream.index.positions
    for step in stream["actor_effect"]
        field(step, "actor") == actor && field(step, "after_action") == ORDER_ACTIONS["follow"] &&
            pos[order] < pos[step] && within_cycles(publication["cycle"], step, 512) && actor_moved(step) || continue
        superseded(stream, publication, step) && continue
        if any(pos[order] < pos[change] <= pos[step] && field(change, "actor") == leader && actor_moved(change)
               for change in stream["actor_effect"])
            return true
        end
    end
    return false
end

function explore_observed(stream, publication, movement)
    # Explore dispatches a point-targeted CommandMove, not native action 18.
    pos = stream.index.positions
    entered_move = any(field(order, "actor") == field(publication, "actor") && field(order, "after_action") == 5 &&
                       pos[publication] < pos[order] <= pos[movement] for order in stream["order_effect"])
    return entered_move || (field(publication, "argument_x") isa Integer && field(publication, "argument_y") isa Integer &&
                            movement["after_x"] == publication["argument_x"] && movement["after_y"] == publication["argument_y"])
end

function attack_observed(stream, publication, order)
    # Even a same-target reissue owns its own hits. A rejected publication
    # does not supersede the active attack.
    for hit in stream["execution_damage"]
        field(hit, "amount", 0) > 0 && field(hit, "actor") == field(publication, "actor") &&
            within_cycles(publication["cycle"], hit) && stream.index.positions[hit] > stream.index.positions[order] || continue
        superseded(stream, publication, hit; same_player=true) && continue
        if publication["verb"] == "attack"
            field(hit, "target") == field(publication, "argument_target") || continue
        else
            hit_near(hit, field(publication, "argument_x"), field(publication, "argument_y"), 2) || continue
        end
        return true
    end
    return false
end

function actor_order_observed(stream, spec, publication)
    verb = spec["verb"]
    if spec["kind"] == "owned_actor" && field(publication, "actor_ident") != spec["id"]
        return false
    end
    if verb in ("cancel-training", "cancel-research")
        return cancelled_job(stream, publication)
    elseif verb == "cancel-build"
        return cancelled_build(stream, publication)
    elseif verb == "return-goods"
        return field(publication, "actor_resources_held", 0) > 0 && deposit_observed(stream, publication)
    end
    cycle = publication["cycle"]
    subject = field(publication, verb == "repair" ? "argument_target" : "actor")
    for effect in actor_changes(stream)
        within_cycles(cycle, effect) && stream.index.positions[effect] > stream.index.positions[publication] &&
            field(effect, "actor") == subject && order_observed(verb, publication, effect) || continue
        if verb == "repair"
            any(field(order, "actor") == field(publication, "actor") && field(order, "after_action") == 19 &&
                within_cycles(cycle, order) for order in stream["order_effect"]) || continue
        elseif verb == "follow"
            follow_observed(stream, publication, effect) || continue
        elseif verb in ("move", "explore")
            superseded(stream, publication, effect) && continue
            verb == "explore" && !explore_observed(stream, publication, effect) && continue
        elseif verb in ("attack", "attack-ground")
            attack_observed(stream, publication, effect) || continue
        end
        return true
    end
    return false
end

function publication_linked(stream, spec, publication)
    kind = spec["kind"]
    requested = field(spec, "argument", spec["id"])
    if kind in ("actor_order", "owned_actor")
        return actor_order_observed(stream, spec, publication)
    elseif kind == "autocast"
        return field(publication, "argument_value") == requested && spell_observed(stream, spec, publication, requested, true)
    elseif kind == "resource"
        return deposit_observed(stream, publication; resource=spec["id"])
    end
    requested in (field(publication, "argument_value"), field(publication, "argument_type"),
                  field(publication, "argument_spell")) || return false
    if kind == "road"
        return road_observed(stream, publication)
    elseif kind == "mode"
        return any(field(change, "field") == "Ident" && field(change, "target") == field(publication, "actor") &&
                   field(change, "before") == field(publication, "actor_ident") && field(change, "after") == spec["id"] &&
                   within_cycles(publication["cycle"], change) for change in stream["unit_effect"])
    elseif kind == "unit" && spec["verb"] in ("train", "build-at")
        return created(stream, spec, publication)
    elseif kind == "research"
        return research_observed(stream, spec, publication)
    elseif spec["verb"] in ("cast-position", "cast-unit")
        return spell_observed(stream, spec, publication, requested, false)
    end
    return false
end

function capability_proof(stream, specs, proof_verb, publication_cycle, publication_event)
    proof = String[]
    any(field(e, "count", 0) > 0 for e in stream["execution_dropped"]) && return proof
    publications = if isnothing(publication_event)
        stream.index.publications
    else
        haskey(stream.index.positions, publication_event) &&
            field(publication_event, "type") == "war1gus-ai.publish" &&
            field(publication_event, "published") === true || return proof
        (publication_event,)
    end
    for spec in specs
        proof_verb !== nothing && spec["verb"] != proof_verb && continue
        for publication in publications
            field(publication, "verb") == spec["verb"] && field(publication, "cycle", -1) >= 0 || continue
            publication_cycle !== nothing && publication["cycle"] != publication_cycle && continue
            if publication_linked(stream, spec, publication)
                push!(proof, spec["key"])
                break
            end
        end
    end
    return sort!(proof)
end

function match_evidence!(summary, stream, initial_context, expected_player, opponent_ai_type)
    opponent = opponent_ai_type == "passive" ? "wc1-passive" : "wc1-land-attack"
    players = [merge(player, obj(configured_ai_type=field(player, "player") == expected_player ? "war1gus-ai" : opponent))
               for player in field(initial_context, "players", ())]
    summary["initial_context"] = merge(initial_context, obj(players=players))

    # Native slots can be reused after death. Use the most recent spawn owner
    # at the time of each hit, not the final owner of the slot.
    spawned_owners = Dict{Any,Any}()
    owned_damage = 0
    for event in summary["events"]
        if field(event, "type") == "unit_spawn_effect"
            spawned_owners[event["unit"]] = field(event, "owner")
        elseif field(event, "type") == "execution_damage" && get(spawned_owners, field(event, "actor"), nothing) == expected_player
            owned_damage += field(event, "amount", 0)
        end
    end
    front = stream.race == "human" ? "unit-footman" : "unit-grunt"
    opponents = Dict{String,Any}()
    for player in 0:3
        player == expected_player && continue
        opponents[string(player)] = obj(
            deposits=count(e -> field(e, "player") == player, stream["resource_deposit_effect"]),
            construction_starts=count(e -> field(e, "owner") == player, stream["construction_start_effect"]),
            spawns=count(e -> field(e, "owner") == player, stream["unit_spawn_effect"]),
            position_changes=count(e -> field(e, "owner") == player && field(e, "field") in ("PosX", "PosY"), stream["unit_effect"]),
        )
    end
    summary["match_play"] = obj(
        opponents_ready_receipts=stream["curriculum_match_opponents_ready"],
        terminal_receipts=[obj(cycle=field(e, "cycle"), outcome=field(e, "outcome")) for e in stream["curriculum_end"]],
        frontline_spawns=count(e -> field(e, "owner") == expected_player && field(e, "ident") == front, stream["unit_spawn_effect"]),
        end_stats=stream["curriculum_match_end_stats"], opponent_effects=opponents, owned_combat_damage=owned_damage,
    )
end

function report(events, race, mode, output; model_identity=nothing, completed=false,
                publication_cycle=nothing, proof_verb=nothing, expected_player=nothing,
                initial_resources=nothing, map_size=nothing, seeds=nothing, initial_workers=nothing,
                publication_event=nothing, learning_contract=nothing, prepared=nothing,
                executed_batches=nothing, initial_context=nothing, collection_metadata=nothing,
                opponent_ai_type="classic")
    specs = capabilities(race)
    stream = EvidenceStream(EvidenceIndex(events), race, mode, prepared, executed_batches)
    proof = capability_proof(stream, specs, proof_verb, publication_cycle, publication_event)
    if publication_cycle !== nothing || publication_event !== nothing
        return obj(proved=proof)
    end
    catalog = audit_catalog(events, race, specs, expected_player)
    preconditions = [e for e in events if field(e, "type") in
                     ("curriculum_precondition_ready", "curriculum_precondition_failed")]
    if mode == "evaluate" && any(field(e, "type") == "curriculum_precondition_failed" ||
                                 field(e, "source") != "saved-unit-cargo" for e in preconditions)
        completed = false
    end
    completed = completed && catalog["ok"]
    proved = Set(proof)
    statuses = Dict{String,Any}()
    for spec in specs
        key = spec["key"]
        statuses[key] = key in proved ? obj(status="proved", evidence="engine_effect_and_command") :
                                        obj(status="uncovered", evidence=nothing)
    end
    uncovered = sort!([key for key in keys(statuses) if key ∉ proved])
    unlinked = Set{String}()
    for group in (stream["capability_effect"], stream["terrain_effect"]), event in group
        if haskey(event, "key") && event["key"] ∉ proved
            push!(unlinked, event["key"])
        end
    end
    summary = obj(
        schema=1, race=race, mode=mode, completed=completed, full_coverage=completed && isempty(uncovered),
        offline_preconditions=preconditions, initial_resources=initial_resources, initial_workers=initial_workers,
        map_size=map_size, seeds=seeds, learning_contract=learning_contract, catalog_audit=catalog,
        model_identity=model_identity, capabilities=statuses, proved=proof,
        effect_without_command_link=sort!(collect(unlinked)), uncovered=uncovered,
        not_available=MANIFEST["shared"]["unavailable_by_game_definition"], events=events,
    )
    if initial_context !== nothing
        if field(initial_context, "scenario") == "match"
            match_evidence!(summary, stream, initial_context, expected_player, opponent_ai_type)
        else
            summary["initial_context"] = initial_context
        end
    end
    collection_metadata !== nothing && (summary["collection"] = collection_metadata)
    output !== nothing && write_json(output, summary)
    return summary
end
