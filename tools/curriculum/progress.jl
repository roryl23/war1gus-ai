function progress_stream(result, seat)
    identity = field(result, "model_identity")
    require_option(field(result, "completed") === true && field(result, "mode") == "evaluate" &&
                   field(field(result, "initial_context"), "scenario") == "match" &&
                   field(result, "collection") === nothing && field(result, "events") isa AbstractVector &&
                   field(identity, "mode") == "league-evaluate" && field(identity, "selection") == "greedy" &&
                   field(identity, "read_only") === true && field(identity, "eval_training_mixture") === false &&
                   field(identity, "checkpoint_used_for_inference", true) === true,
                   "progress requires a completed read-only greedy match evaluation")
    require_option(seat in 0:3 && field(field(result, "catalog_audit"), "player") == seat,
                   "match was not evaluated for seat $seat")
    stream = EvidenceStream(EvidenceIndex(result["events"]), result["race"], "evaluate", nothing, nothing)
    require_option(!any(k -> startswith(k, "teacher_") || startswith(k, "war1gus-ai.prefix-") ||
                            k == "war1gus-ai.demonstration", keys(stream.index.by_type)) &&
                   !any(execution_dropped, stream["execution_dropped"]),
                   "mixed or incomplete evaluation receipts")
    play = field(result, "match_play")
    ready, ends, stats = stream["curriculum_match_opponents_ready"], stream["curriculum_end"], stream["curriculum_match_end_stats"]
    require_option(isempty(stream["curriculum_match_precondition_failed"]) && length(ready) == 1 &&
                   field(play, "opponents_ready_receipts") == ready && field(only(ready), "player") == seat &&
                   field(only(ready), "local_player") == seat && field(only(ready), "opponents") == 3,
                   "missing native opponents for seat $seat")
    require_option(length(ends) == 1 && stream.index.positions[only(ready)] < stream.index.positions[only(ends)],
                   "missing or ambiguous native match ending")
    terminal = only(ends)
    cycle, outcome = field(terminal, "cycle"), field(terminal, "outcome")
    receipts = field(play, "terminal_receipts", ())
    require_option(field(terminal, "mode") == "evaluate" && cycle isa Int &&
                   0 < field(only(ready), "cycle", 0) <= cycle && outcome in ("victory", "defeat", "draw", "timeout") &&
                   length(receipts) == 1 && field(only(receipts), "cycle") == cycle &&
                   field(only(receipts), "outcome") == outcome && field(play, "end_stats") == stats &&
                   length(stats) == 4 && all(p -> any(e -> field(e, "player") == p && field(e, "cycle") == cycle, stats), 0:3),
                   "invalid native terminal receipts")
    return stream, terminal
end

# Match this particular completion, not just some spawn of the same type in
# the report's capability proof. One producer decision can earn only one job.
function progress_job(stream, latest, birth, origin, training)
    if !training
        field(origin, "type") == "construction_start_effect" && origin["ident"] == birth["ident"] &&
            origin["owner"] == birth["owner"] || return false
    end
    producer = training ? birth["actor"] : origin["actor"]
    pub = get(latest, producer, nothing)
    field(pub, "verb") == (training ? "train" : "build-at") && pub["cycle"] <= birth["cycle"] || return false
    if training
        birth["ident"] in (field(pub, "argument_value"), field(pub, "argument_type")) &&
            active_job(stream, pub, 10, birth) || return false
        delete!(latest, producer)
        return true
    end
    return field(pub, "argument_type") == birth["ident"] && stream.index.positions[pub] < stream.index.positions[origin] &&
           pub["cycle"] <= origin["cycle"] <= birth["cycle"] &&
           at_published_site(origin, pub) && at_published_site(birth, pub) && active_job(stream, pub, 17, birth)
end

"""Native totals and independent, order-backed gates for one greedy match evaluation."""
function match_progress(result, seat)
    stream, terminal = progress_stream(result, seat)
    race = stream.race
    worker = MANIFEST["normal_races"][race]["worker"]
    farm, barracks_id = "unit-$race-farm", "unit-$race-barracks"
    front = race == "human" ? "unit-footman" : "unit-grunt"
    units = Dict{Int,Any}(u["slot"] => u for u in result["initial_context"]["units"] if haskey(u, "slot"))
    latest = Dict{Int,eltype(result["events"])}()
    attacking = Dict{Int,Int}()
    gold = wood = workers = farms = barracks = military = damage = orders = 0
    road_orders = cancellations = repeated_holds = 0
    cooldown = field(result["model_identity"], "cooldown", 0)
    last_order = nothing
    minimum_gap = nothing
    mined = logged = trained = built_farm = built_barracks = recruited = false
    first_worker_cycle = nothing
    for e in result["events"]
        e === terminal && break
        kind, actor = e["type"], field(e, "actor")
        if kind == "war1gus-ai.publish" && e["player"] == seat && e["published"] === true
            if !isnothing(last_order)
                gap = e["cycle"] - last_order
                require_option(gap >= cooldown, "published orders exceeded the requested difficulty cadence")
                minimum_gap = isnothing(minimum_gap) ? gap : min(minimum_gap, gap)
            end
            last_order = e["cycle"]
            orders += 1
            road_orders += e["verb"] == "build-at" && field(e, "argument_type") == "unit-road"
            cancellations += startswith(e["verb"], "cancel-")
            repeated_holds += e["verb"] == "stand-ground" && field(get(latest, actor, nothing), "verb") == "stand-ground"
            latest[actor] = e
            delete!(attacking, actor) # Even a same-target reissue needs a new native order.
        elseif kind == "resource_deposit_effect" && e["player"] == seat && e["amount"] > 0
            pub = get(latest, actor, nothing)
            if e["resource"] == "gold"
                gold += e["amount"]
                mined |= field(pub, "verb") == "resource" && within_cycles(pub["cycle"], e)
            elseif e["resource"] == "wood"
                wood += e["amount"]
                logged |= field(pub, "verb") == "resource-location" && within_cycles(pub["cycle"], e)
            end
        elseif kind in ("construction_start_effect", "unit_spawn_effect")
            slot, ident = e["unit"], e["ident"]
            origin = get(units, slot, nothing)
            units[slot] = e
            delete!(latest, slot)
            delete!(attacking, slot)
            kind == "unit_spawn_effect" && e["owner"] == seat && e["cycle"] > 0 || continue
            if ident == worker && actor >= 0
                workers += 1
                if !trained && progress_job(stream, latest, e, origin, true)
                    # Native slots can be reused. Require distinct jobs and birth cycles.
                    trained = !isnothing(first_worker_cycle) && e["cycle"] > first_worker_cycle
                    first_worker_cycle = e["cycle"]
                end
            elseif ident == front && actor >= 0
                military += 1
                recruited = recruited || progress_job(stream, latest, e, origin, true)
            elseif ident == farm
                farms += 1
                built_farm = built_farm || progress_job(stream, latest, e, origin, false)
            elseif ident == barracks_id
                barracks += 1
                built_barracks = built_barracks || progress_job(stream, latest, e, origin, false)
            end
        elseif kind == "order_effect"
            pub = get(latest, actor, nothing)
            field(pub, "verb") == "attack" || continue
            source = get(units, actor, nothing)
            if order_observed("attack", pub, e) && e["before_action"] != e["after_action"] && within_cycles(pub["cycle"], e) &&
               field(source, "type") == "unit_spawn_effect" && source["owner"] == seat &&
               source["cycle"] > 0 && source["actor"] >= 0 && source["ident"] == front && field(pub, "actor_ident") == front
                attacking[actor] = e["cycle"]
            else
                # Leaving the order ends its credit, even if native autoattack resumes.
                delete!(attacking, actor)
                delete!(latest, actor)
            end
        elseif kind == "execution_damage" && e["amount"] > 0 && haskey(attacking, actor)
            pub = latest[actor]
            target = get(units, e["target"], nothing)
            owner = field(target, "owner")
            owner isa Int && owner in 0:3 && owner != seat && field(pub, "argument_target") == e["target"] &&
                get(stream.index.positions, target, 0) < stream.index.positions[pub] &&
                attacking[actor] <= e["cycle"] && within_cycles(pub["cycle"], e) || continue
            damage += e["amount"]
        end
    end
    outcome = terminal["outcome"]
    gates = Dict("gather" => (mined && logged), "workers" => trained, "construction" => (built_farm && built_barracks),
                 "military" => recruited, "attack" => (damage > 0), "victory" => (outcome == "victory"))
    return obj(; gold, wood, workers, farms, barracks, military, damage, orders, road_orders, cancellations, repeated_holds, minimum_gap,
               outcome, cycles=terminal["cycle"], gates)
end
