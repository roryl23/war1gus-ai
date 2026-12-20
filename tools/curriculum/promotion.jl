# Receipt order, not just the game cycle, determines which side of the
# handoff a command belongs to. Only the persisted handoff index is zero-based.
function prefix_handoff_receipt(events, player, threshold)
    steps = 0
    last_step = first_handoff = first_terminal = 0
    duplicate = unavailable = false
    valid_steps = true
    for (index, event) in enumerate(events)
        kind = field(event, "type")
        if kind == "war1gus-ai.prefix-step"
            steps += 1
            last_step = index
            valid_steps &= field(event, "player") == player && field(event, "origin") == "model" &&
                field(event, "cycle") isa Int && field(event, "sequence") isa Int &&
                0 <= event["sequence"] < 2^32 &&
                field(event, "stage") in ("actor", "action", "entity", "x", "y") &&
                field(event, "selection") isa Int && event["selection"] >= 0
        elseif kind == "war1gus-ai.prefix-handoff"
            if first_handoff == 0
                first_handoff = index
            else
                duplicate = true
            end
        elseif kind == "curriculum_end" && first_terminal == 0
            first_terminal = index
        elseif kind == "war1gus-ai.lifecycle" && field(event, "event") == "processor-unavailable"
            unavailable = true
        end
    end
    reason = if duplicate
        "duplicate-handoff"
    elseif steps == 0
        unavailable ? "model-unavailable" : "no-model-steps"
    elseif first_handoff == 0
        first_terminal == 0 ? "missing-handoff" : "early-terminal"
    elseif last_step >= first_handoff
        "model-step-after-handoff"
    elseif first_terminal <= first_handoff
        "early-terminal"
    elseif !valid_steps
        "invalid-model-step-receipt"
    else
        handoff = events[first_handoff]
        step = events[last_step]
        if field(handoff, "player") != player || field(handoff, "origin") != "model-to-teacher" ||
           field(handoff, "stage") != "actor" || field(handoff, "root") !== true ||
           field(handoff, "pending_free") !== true || field(handoff, "threshold") != threshold ||
           !(field(handoff, "cycle") isa Int) || handoff["cycle"] < threshold ||
           handoff["cycle"] < step["cycle"] || field(handoff, "model_steps") != steps ||
           field(handoff, "last_sequence") != step["sequence"]
            "invalid-root-handoff-receipt"
        end
    end
    valid = isnothing(reason)
    return obj(; valid, reason, model_step_count=steps,
               handoff_index=valid ? first_handoff - 1 : nothing,
               handoff_cycle=valid ? events[first_handoff]["cycle"] : nothing,
               handoff_player=valid ? player : nothing,
               handoff_origin=valid ? "model-to-teacher" : nothing)
end

function prefix_model_audit(events, model_events, checkpoint, player, receipt)
    receipt["valid"] || return receipt["reason"]
    handoff = events[receipt["handoff_index"] + 1]
    expected_sequence = mod(handoff["last_sequence"] + 1, 2^32)
    loaded = ended = rewarded = finalized = false
    requests = 0
    for event in model_events
        kind = field(event, "type")
        if kind == "league_configuration"
            loaded |= field(event, "snapshot_override") == checkpoint &&
                field(event, "action_selection") == "greedy" && field(event, "read_only") === true
        elseif kind == "network_request" && field(event, "player") == player
            requests += field(event, "request_kind") == "step"
            ended |= field(event, "request_kind") == "end" && field(event, "sequence") == expected_sequence
        elseif kind == "reward_decomposition"
            rewarded |= field(event, "session_id") == player && field(event, "sequence") == expected_sequence &&
                field(event, "terminal") === true
        elseif kind == "episode_finalized"
            finalized |= field(event, "player") == player && field(event, "sequence") == expected_sequence &&
                field(event, "trained") === false
        end
    end
    loaded || return "greedy-checkpoint-not-loaded"
    requests >= receipt["model_step_count"] || return "model-step-request-missing"
    terminal = nothing
    for event in events
        field(event, "type") == "curriculum_end" || continue
        isnothing(terminal) || return "native-terminal-not-delivered"
        terminal = event
    end
    if isnothing(terminal) || !any(e -> field(e, "type") == "war1gus-ai.lifecycle" &&
            field(e, "player") == player && field(e, "event") == field(terminal, "outcome"), events)
        return "native-terminal-not-delivered"
    end
    if !(ended && rewarded && finalized && field(last(model_events), "type") == "server_stop")
        return "model-terminal-not-drained"
    end
    return nothing
end

function validate_demonstration(event)
    contract = MANIFEST["learning_contract"]
    protocol = contract["state_protocol"]
    header = contract["header_words"]
    entity_words = contract["entity_words"]
    candidate_words = contract["candidate_words"]
    state = field(event, "state")
    if !(state isa AbstractVector) || length(state) < header ||
       !all(word -> word isa Int && 0 <= word <= typemax(UInt32), state) || state[1] != protocol
        throw(ArgumentError("demonstration requires an observed protocol-$protocol packed UInt32 state"))
    end
    entities, candidates = state[11], state[12]
    first_candidate = header + entities * entity_words + 1
    expected = first_candidate - 1 + candidates * candidate_words
    selected = field(event, "selected")
    if !(1 <= candidates <= 512) || expected != length(state) || expected > 1_048_576 ||
       state[first_candidate] != 0 || !(selected isa Int) || !(0 <= selected < candidates)
        throw(ArgumentError("demonstration has an invalid protocol-$protocol state shape or catalog selection"))
    end
    for offset in (header + 1):entity_words:(first_candidate - 1)
        x, y = state[offset + 17], state[offset + 18]
        if state[offset + 14] > 2 || state[offset + 16] > entities ||
           !((x == 0 && y == 0) || (1 <= x <= state[9] && 1 <= y <= state[10]))
            throw(ArgumentError("demonstration has invalid observed current-order intent"))
        end
    end
    # Only root actor choices carry the offered semantic verb bits (IDs 1..27).
    for offset in first_candidate:candidate_words:expected
        kind, actor, target = state[offset], state[offset + 1], state[offset + 2]
        verb, offered = state[offset + 7], state[offset + 12]
        if kind >= 19 || actor > entities || target > entities || verb > 27 ||
           (kind == 13 && (actor == 0 || !(0 < offered < 1 << 27))) || (kind != 13 && offered != 0)
            throw(ArgumentError("demonstration has invalid authoritative catalog fields or offered verb mask"))
        end
    end
    return nothing
end

function complete_hybrid_teacher_chain(labels, decision, attempt, publication, positions)
    verb = decision["verb"]
    stages = if verb in ("build-at", "cast-position", "explore", "move", "patrol",
                       "attack-ground", "resource-location", "unload")
        (("actor", 13), ("action", 14), ("x", 16), ("y", 17))
    elseif verb in ("cast-unit", "attack", "follow", "resource", "repair", "board", "return-goods")
        (("actor", 13), ("action", 14), ("entity", 15))
    else
        (("actor", 13), ("action", 14))
    end
    contract = MANIFEST["learning_contract"]
    index = 1
    for label in labels
        selected = label["selected"]
        command = field(label, "command")
        if index > length(stages) || field(label, "stage") != stages[index][1] || selected <= 0 ||
           !(attempt["cycle"] <= field(label, "cycle", -1) <= publication["cycle"]) ||
           positions[label] <= positions[decision] || !(command isa AbstractDict) ||
           field(command, "verb") != verb || field(command, "actor") != field(publication, "actor")
            return false
        end
        state = label["state"]
        offset = contract["header_words"] + state[11] * contract["entity_words"] +
                 selected * contract["candidate_words"] + 1
        choice = state[offset]
        choice == 18 && continue # Paging does not advance the stage.
        choice == stages[index][2] || return false
        index += 1
    end
    return index > length(stages)
end

function promotion_races(events, race)
    !isnothing(race) && !isempty(race) && return (race,)
    races = Set{String}()
    for event in events
        key = field(event, "key")
        key isa AbstractString && occursin(':', key) || continue
        candidate = first(split(key, ':'; limit=2))
        haskey(MANIFEST["normal_races"], candidate) && push!(races, candidate)
    end
    return races
end

execution_dropped(event) = field(event, "type") == "execution_dropped" && field(event, "count", 0) > 0

function promote_corpus(events, destination, race=nothing; prepared=nothing,
                        executed_batches=nothing, handoff_index=nothing, promoted_positions=nothing)
    # An observation cycle can contain both model and teacher events. Keep
    # the full history for causal exclusions (e.g. a live model Hail missile).
    history = EvidenceIndex(events)
    positions = history.positions
    teacher_side(event) = isnothing(handoff_index) || positions[event] > handoff_index + 1
    demonstrations = [event for event in get(history.by_type, "war1gus-ai.demonstration", ()) if teacher_side(event)]
    foreach(validate_demonstration, demonstrations)
    accepted = Dict{String,Tuple{Int,Int,Bool}}()
    if !isempty(demonstrations) && !any(execution_dropped, get(history.by_type, "execution_dropped", ()))
        catalogs = [(stream=EvidenceStream(history, candidate, "collect", prepared, executed_batches),
                     specs=capabilities(candidate)) for candidate in promotion_races(events, race)]
        production_keys = Set{String}()
        labels_by_id = Dict{String,Vector{eltype(events)}}()
        if !isnothing(handoff_index)
            for label in demonstrations
                id = field(label, "demonstration_id")
                id isa AbstractString && push!(get!(Vector{eltype(events)}, labels_by_id, id), label)
            end
            for catalog in catalogs, spec in catalog.specs
                if spec["kind"] in ("unit", "road", "research") ||
                   (spec["kind"] == "autocast" && field(spec, "effect_kind") == "unit")
                    push!(production_keys, spec["key"])
                end
            end
        end
        # A duplicate attempt ID has no unique original. Publications must
        # fall strictly between the original and its teacher receipt.
        attempts = Dict{String,Int}()
        published = Dict{Tuple,Vector{Int}}()
        effects = Dict{String,Vector{Int}}()
        for (i, event) in enumerate(events)
            teacher_side(event) || continue
            kind = field(event, "type")
            if kind == "teacher_attempt"
                id = field(event, "attempt_id")
                id isa AbstractString && !isempty(id) || continue
                attempts[id] = haskey(attempts, id) ? 0 : i
            elseif kind == "war1gus-ai.publish" && field(event, "published") === true
                key = (field(event, "cycle"), field(event, "actor"), field(event, "verb"))
                push!(get!(Vector{Int}, published, key), i)
            elseif kind == "command_effect"
                id = field(event, "attempt_id")
                id isa AbstractString && push!(get!(Vector{Int}, effects, id), i)
            end
        end
        proven = Dict{String,Tuple{Int,Set{String},Int}}()
        for decision in get(history.by_type, "teacher_publication", ())
            teacher_side(decision) && field(decision, "accepted") === true || continue
            id, demo = field(decision, "attempt_id"), field(decision, "demonstration_id")
            id isa AbstractString && demo isa AbstractString && !isempty(demo) || continue
            (haskey(proven, id) || haskey(accepted, demo)) && continue
            original = get(attempts, id, 0)
            receipt = positions[decision]
            0 < original < receipt || continue
            attempt = events[original]
            if field(attempt, "accepted") !== true || field(attempt, "cycle") != field(decision, "attempt_cycle") ||
               field(attempt, "actor") != field(decision, "actor") || field(attempt, "verb") != field(decision, "verb") ||
               !(field(decision, "cycle") isa Int) || decision["cycle"] < attempt["cycle"]
                continue
            end
            key = (decision["cycle"], decision["actor"], decision["verb"])
            matches = get(published, key, nothing)
            isnothing(matches) && continue
            first_match = searchsortedlast(matches, original) + 1
            first_match == searchsortedfirst(matches, receipt) - 1 || continue
            publication_index = matches[first_match]
            publication = events[publication_index]
            if !isnothing(handoff_index)
                labels = get(labels_by_id, demo, ())
                complete_hybrid_teacher_chain(labels, decision, attempt, publication, positions) || continue
            end
            proof = Set{String}()
            for catalog in catalogs
                union!(proof, capability_proof(catalog.stream, catalog.specs, publication["verb"], nothing, publication))
            end
            # In hybrid runs a native birth can belong to a pre-existing job.
            # Require the later effect of this exact teacher trial as well.
            if !isempty(production_keys)
                filter!(proof) do capability
                    capability ∉ production_keys || any(get(effects, id, ())) do i
                        i > receipt || return false
                        event = events[i]
                        field(event, "key") == capability && field(event, "publication_cycle") == publication["cycle"] &&
                            field(event, "actor") == publication["actor"] && field(event, "cycle") isa Int &&
                            event["cycle"] > publication["cycle"]
                    end
                end
            end
            isempty(proof) && continue
            proven[id] = (publication_index, proof, receipt)
            accepted[demo] = (attempt["cycle"], publication["cycle"], field(decision, "focused") === true)
        end
        # A Wait needs proof against its prefix, never against future events.
        # Grow a second index in receipt order instead of rebuilding every prefix.
        prefix = EvidenceIndex{eltype(events)}()
        prefix_end = 0
        for waiting in get(history.by_type, "teacher_wait", ())
            # A focused spell oracle withholds other legal commands; its
            # silence cannot establish that Wait is the best action.
            if !teacher_side(waiting) ||
               field(waiting, "focused") === true || field(waiting, "accepted") !== true
                continue
            end
            demo = field(waiting, "demonstration_id")
            demo isa AbstractString && !isempty(demo) && !haskey(accepted, demo) || continue
            original = get(proven, field(waiting, "attempt_id"), nothing)
            isnothing(original) && continue
            publication_index, proof, receipt = original
            publication = events[publication_index]
            index = positions[waiting]
            if field(waiting, "attempt_cycle") != events[receipt]["attempt_cycle"] ||
               field(waiting, "publication_cycle") != publication["cycle"] ||
               field(waiting, "actor") != publication["actor"] ||
               field(waiting, "cycle", -1) <= publication["cycle"] || index <= receipt
                continue
            end
            # Only a later changed snapshot promotes a pending job's Wait;
            # native proof must not already have completed at this point.
            subsequent = any(get(effects, waiting["attempt_id"], ())) do i
                i > index || return false
                event = events[i]
                field(event, "publication_cycle") == publication["cycle"] && field(event, "key") in proof &&
                    field(event, "actor") == publication["actor"] && field(event, "cycle", -1) > waiting["cycle"]
            end
            subsequent || continue
            index_evidence!(prefix, events, prefix_end+1:index)
            prefix_end = index
            completed = any(catalogs) do catalog
                stream = EvidenceStream(prefix, catalog.stream.race, "collect", prepared, executed_batches)
                !isdisjoint(proof, capability_proof(stream, catalog.specs, publication["verb"], nothing, publication))
            end
            completed || (accepted[demo] = (waiting["cycle"], waiting["cycle"], false))
        end
    end
    return write_artifact(destination) do out
        promoted = 0
        for event in demonstrations
            window = get(accepted, field(event, "demonstration_id"), nothing)
            isnothing(window) && continue
            start, stop, focused = window
            start <= field(event, "cycle", -1) <= stop || continue
            focused && event["selected"] == 0 && continue
            write_json_value(out, event)
            write(out, '\n')
            promoted += 1
            isnothing(promoted_positions) || push!(promoted_positions, positions[event])
        end
        promoted
    end
end

const COMPACT_CORPUS = "demonstrations.jsonl.zst"
const DEMONSTRATION_REF = "war1gus-ai.demonstration-ref"

# Only replace rows actually emitted by promotion. Rejected demonstrations and
# prefix events must remain in place for later independent proof checks.
function compact_receipts!(report, corpus, promoted_positions)
    report["corpus_sha256"] = checkpoint_digest(corpus)
    events = report["events"]
    for (row, position) in enumerate(promoted_positions)
        events[position] = obj(; type=DEMONSTRATION_REF, row, position)
    end
end

function read_capability_report(path)
    data = read_json(path)
    events = field(data, "events")
    reference(e) = field(e, "type") == DEMONSTRATION_REF
    invalid = ArgumentError("invalid demonstration references: $path")
    if !haskey(data, "corpus_sha256")
        events isa AbstractVector && any(reference, events) && throw(invalid)
        return data
    end
    count = field(data, "promoted_records")
    field(data, "mode") == "collect" && events isa AbstractVector &&
        count isa Int && 0 <= count <= length(events) || throw(invalid)
    # The report cannot redirect reads. Bind it to the exact compressed sibling.
    corpus = joinpath(dirname(path), COMPACT_CORPUS)
    isfile(corpus) && !islink(corpus) && checkpoint_digest(corpus) == data["corpus_sha256"] ||
        throw(ArgumentError("missing or mismatched demonstration corpus: $path"))
    read_artifact(corpus) do io
        row = 0
        for (position, event) in enumerate(events)
            reference(event) || continue
            row += 1
            length(event) == 3 && field(event, "row") === row && field(event, "position") === position &&
                row <= count && !eof(io) || throw(invalid)
            label = parse_json_object(readline(io))
            field(label, "type") == "war1gus-ai.demonstration" || throw(invalid)
            events[position] = label
        end
        row == count && eof(io) || throw(invalid)
    end
    return data
end

function validate_prefix_collection(data, events, path)
    collection = field(data, "collection")
    hybrid = field(collection, "type") == "model-prefix-then-teacher"
    if hybrid || any(e -> startswith(field(e, "type", ""), "war1gus-ai.prefix-"), events)
        if !hybrid || !(field(collection, "prefix_cycles") isa Int) || collection["prefix_cycles"] <= 0 ||
           !isnothing(field(collection, "failure_reason")) ||
           field(collection, "checkpoint_sha256_before") != field(collection, "checkpoint_sha256_after") ||
           field(field(data, "model_identity"), "checkpoint_used_for_inference") !== true
            throw(ArgumentError("invalid model-prefix collection: $path"))
        end
        receipt = prefix_handoff_receipt(events, field(collection, "handoff_player"), collection["prefix_cycles"])
        if !receipt["valid"] || receipt["handoff_index"] != field(collection, "handoff_index")
            throw(ArgumentError("invalid model-prefix handoff receipts: $path"))
        end
    end
    return field(collection, "handoff_index")
end

function cancellation_context(data, events, path)
    preparation = field(data, "native_preparation")
    execution = field(data, "native_execution")
    restored = [event for event in events if field(event, "type") == "curriculum_restore_ready"]
    if isempty(restored) && isnothing(execution) && (isnothing(preparation) ||
            any(e -> field(e, "type") == "curriculum_control_restore_ready", events))
        return nothing, nothing
    end
    ready = field(preparation, "ready")
    batches = field(execution, "batches")
    replay_sources = field(execution, "sources")
    numbers = ("player", "builder", "foundation", "trainer", "researcher", "x", "y", "cycle", "gold", "wood")
    names = ("building_ident", "trainee", "upgrade", "slots")
    invalid = ArgumentError("invalid native cancellation context: $path")
    if !(ready isa AbstractDict) || !all(k -> field(ready, k) isa Int, numbers) ||
       !all(k -> field(ready, k) isa AbstractString && !isempty(ready[k]), names) ||
       !(field(ready, "builder_contained") isa Bool) || length(restored) != 1 ||
       field(only(restored), "teacher_hooks") !== false ||
       !all(k -> field(only(restored), k) == ready[k], (numbers..., names..., "builder_contained")) ||
       !(replay_sources isa AbstractVector) || !(batches isa AbstractVector)
        throw(invalid)
    end
    paths = Set{String}()
    for source in replay_sources
        if !(source isa AbstractDict) || !(field(source, "path") isa AbstractString) || isempty(source["path"]) ||
           !(field(source, "sha256") isa AbstractString) || length(source["sha256"]) != 64
            throw(invalid)
        end
        push!(paths, source["path"])
    end
    for batch in batches
        if !(batch isa AbstractDict) || !all(k -> field(batch, k) isa Int, ("cycle", "player", "sequence", "actor", "line")) ||
           !(field(batch, "verb") isa AbstractString) || !(field(batch, "source") isa AbstractString) ||
           batch["source"] ∉ paths
            throw(invalid)
        end
    end
    if isempty(batches) && any(events) do e
            (field(e, "type") == "war1gus-ai.publish" && field(e, "verb") in ("cancel-build", "cancel-training", "cancel-research")) ||
                field(e, "type") in ("construction-cancelled", "training-cancelled", "research-cancelled")
        end
        throw(ArgumentError("missing native cancellation execution: $path"))
    end
    return ready, batches
end

# v7 through v10 recorded the same state and menus. Accept only an exact
# contract, not a report assembled from compatible-looking individual fields.
const V7_LEARNING_CONTRACT = obj(state_protocol=5, header_words=22, entity_words=19,
                                entity_features=64, candidate_words=13, candidate_features=115,
                                catalog_version=10, policy_version=5, checkpoint_version=7)
const V8_LEARNING_CONTRACT = obj(state_protocol=5, header_words=22, header_features=38, entity_words=19,
                                entity_features=64, candidate_words=13, candidate_features=131,
                                catalog_version=10, policy_version=6, checkpoint_version=8)
const V9_LEARNING_CONTRACT = merge(V8_LEARNING_CONTRACT, obj(candidate_features=135, policy_version=7, checkpoint_version=9))

function compatible_learning_contract(contract, identity)
    contract isa AbstractDict && all(value -> value isa Int, values(contract)) &&
        contract in (MANIFEST["learning_contract"], V9_LEARNING_CONTRACT, V8_LEARNING_CONTRACT, V7_LEARNING_CONTRACT) || return false
    version = contract["checkpoint_version"]
    return isnothing(identity) || (identity isa AbstractDict &&
        field(identity, "required_checkpoint_version", version) === version)
end

function repromote(reports, output)
    if ispath(output) || isempty(reports) || length(Set(basename(dirname(p)) for p in reports)) != length(reports)
        throw(ArgumentError("re-promotion requires original distinct run directories and a new output directory"))
    end
    # Validate every original before creating any output or rescoring events.
    sources = map(reports) do path
        data = read_capability_report(path)
        events = field(data, "events")
        learning_contract = field(data, "learning_contract")
        if field(data, "schema") != 1 || field(data, "mode") != "collect" || field(data, "completed") !== true ||
           !compatible_learning_contract(learning_contract, field(data, "model_identity")) ||
           !haskey(MANIFEST["normal_races"], field(data, "race")) || !(events isa AbstractVector) ||
           any(execution_dropped, events)
            throw(ArgumentError("source is not a complete real-engine collection: $path"))
        end
        handoff_index = validate_prefix_collection(data, events, path)
        prepared, executed_batches = cancellation_context(data, events, path)
        (; path, events, race=data["race"], learning_contract, handoff_index, prepared, executed_batches)
    end
    mkpath(output)
    return map(sources) do source
        (; path, events, race, learning_contract, handoff_index, prepared, executed_batches) = source
        target = joinpath(output, basename(dirname(path)))
        mkdir(target)
        suffix = endswith(path, ".zst") ? ".zst" : ""
        count = promote_corpus(events, joinpath(target, "demonstrations.jsonl" * suffix), race;
                               prepared, executed_batches, handoff_index)
        record = obj(; source=realpath(path), source_sha256=checkpoint_digest(path), race,
                     promoted_records=count, learning_contract)
        write_json(joinpath(target, "promotion.json" * suffix), record)
        record
    end
end

function combine(reports, output)
    sources = Dict{String,Vector{String}}()
    model_identity = learning_contract = nothing
    for path in reports
        data = read_capability_report(path)
        if field(data, "schema") != 1 || field(data, "mode") != "evaluate"
            throw(ArgumentError("not a model-only engine capability result: $path"))
        end
        contract = field(data, "learning_contract")
        identity = field(data, "model_identity")
        if !isnothing(contract) && !compatible_learning_contract(contract, identity)
            throw(ArgumentError("result has incompatible learning contract: $path"))
        end
        if !(identity isa AbstractDict) || !(field(identity, "checkpoint_sha256") isa AbstractString) ||
           length(identity["checkpoint_sha256"]) != 64 || field(identity, "selection") != "greedy" ||
           field(identity, "mode") != "league-evaluate" || field(identity, "read_only") !== true ||
           field(identity, "eval_training_mixture") !== false || field(identity, "rebalanced_stats") !== true ||
           field(data, "completed") !== true || field(field(data, "catalog_audit"), "ok") !== true
            throw(ArgumentError("result lacks a completed greedy checkpoint identity: $path"))
        end
        level = field(identity, "difficulty")
        receipts = [e for e in field(data, "events", ()) if field(e, "type") == "war1gus-ai.difficulty"]
        if !difficulty_recorded(receipts, level) || field(identity, "cooldown") !== get(DIFFICULTY_COOLDOWNS, level, nothing) ||
           (!isnothing(level) && field(field(data, "initial_context"), "scenario") != "match")
            throw(ArgumentError("result has inconsistent difficulty evidence: $path"))
        end
        if isnothing(model_identity)
            model_identity = identity
            learning_contract = contract
        elseif identity != model_identity || contract != learning_contract
            throw(ArgumentError("results evaluate different checkpoint, learning contract or inference settings: $path"))
        end
        for key in field(data, "proved", ())
            push!(get!(Vector{String}, sources, key), path)
        end
    end
    required = Set{String}(spec["key"] for race in ("human", "orc") for spec in capabilities(race))
    proved, uncovered = String[], String[]
    coverage = Dict{String,Any}()
    for key in sort!(collect(required))
        found = haskey(sources, key)
        push!(found ? proved : uncovered, key)
        coverage[key] = obj(status=found ? "proved" : "uncovered", evidence_reports=found ? sources[key] : String[])
    end
    combined = obj(; schema=1, mode="model-only-combined", full_coverage=!isnothing(model_identity) && isempty(uncovered),
                   model_identity, learning_contract, capabilities=coverage, proved, uncovered,
                   not_available=MANIFEST["shared"]["unavailable_by_game_definition"], sources=reports)
    write_json(output, combined)
    return combined
end
