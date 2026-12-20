function league_fixture(event, source)
    id, map = field(event, "match_id"), field(event, "map")
    seat, limit = field(event, "train_player"), field(event, "timeout_cycles")
    text = field(event, "seed")
    seed = text isa String ? tryparse(Int, text) : nothing
    id isa String && !isempty(id) && map isa String && !isempty(map) &&
        seat isa Int && 0 <= seat <= 3 && limit isa Int && limit > 0 &&
        seed isa Int && 0 < seed <= typemax(Int32) && string(seed) == text &&
        field(event, "mode") == "evaluate" && field(event, "action_selection") == "greedy" &&
        field(event, "training_temperature", false) === nothing ||
        throw(ArgumentError("expected a greedy evaluation schedule at $source"))
    return (; id, map, seat, seed, limit)
end

function league_policy(perf, source)
    perf isa AbstractDict || throw(ArgumentError("missing match performance at $source"))
    checkpoint = field(perf, "checkpoint_before_sha256")
    snapshot = field(perf, "snapshot_sha256")
    updates = field(perf, "updates_before")
    learner, decisions = field(perf, "learner_decisions"), field(perf, "decisions")
    all(hash -> hash isa String && occursin(r"\A[0-9a-f]{64}\z", hash), (checkpoint, snapshot)) &&
        checkpoint != snapshot && field(perf, "checkpoint_after_sha256") == checkpoint &&
        field(perf, "checkpoint_loaded") === true && updates isa Int && updates >= 0 &&
        field(perf, "updates_after") === updates && field(perf, "ppo_updates") === 0 &&
        field(perf, "collected_steps") === 0 && field(perf, "discarded_steps") === 0 &&
        field(perf, "terminal_collected") === false && learner isa Int && learner > 0 &&
        decisions isa Int && decisions - learner >= 3 ||
        throw(ArgumentError("expected read-only play against a frozen policy at $source"))
    return (; checkpoint, snapshot, updates)
end

function league_outcome(record, row, source)
    record isa AbstractDict || throw(ArgumentError("missing evaluation record at $source"))
    outcome, cycles = field(record, "outcome"), field(record, "cycles")
    field(record, "type") == "rollout_terminal" && field(record, "mode") == "evaluate" &&
        field(record, "match_id") == row.id && field(record, "map") == row.map &&
        field(record, "seed") === row.seed && field(record, "trainable_player") === row.seat &&
        outcome in ("win", "loss", "draw", "timeout") && cycles isa Int && 0 < cycles <= row.limit &&
        (outcome != "timeout" || cycles == row.limit) ||
        throw(ArgumentError("terminal does not match the scheduled evaluation at $source"))
    return outcome == "loss" ? "losses" : outcome * "s"
end

league_counts() = obj(matches=0, wins=0, losses=0, draws=0, timeouts=0)

league_evaluation(path) = read_artifact(io -> league_evaluation(io, path), path)

function league_evaluation(io, path)
    schedule = NamedTuple[]
    seats = Dict{String,Vector{Int}}()
    seeds = Set{Int}()
    # Workers may finish out of order. Only the next receipt for each match is legal.
    pending = Dict{String,Tuple{Int,String}}()
    score = league_counts()
    activity = obj(games_producing_units=0, produced_units=0, completed_buildings=0, kills=0, razings=0)
    per_map = Dict{String,Dict{String,Any}}()
    phase = :schedule
    settings = policy = nothing
    for (line_number, line) in enumerate(eachline(io))
        source = "$path:$line_number"
        event = child_json_object(line)
        isnothing(event) && throw(ArgumentError("invalid evaluation event at $source"))
        kind, id = field(event, "type"), field(event, "match_id")
        if phase == :schedule && kind == "schedule"
            row = league_fixture(event, source)
            checkpoint, snapshot = field(event, "checkpoint"), field(event, "league_snapshot")
            config = (checkpoint, snapshot, row.limit)
            checkpoint isa String && !isempty(checkpoint) && snapshot isa String && !isempty(snapshot) &&
                checkpoint != snapshot && (isnothing(settings) || config == settings) ||
                throw(ArgumentError("missing or inconsistent pinned policies or timeout at $source"))
            settings = config
            !haskey(pending, id) && row.seed ∉ seeds || throw(ArgumentError("duplicate match or seed at $source"))
            push!(seeds, row.seed)
            push!(schedule, row)
            pending[id] = (length(schedule), "match_start")
            get!(() -> zeros(Int, 4), seats, row.map)[row.seat + 1] += 1
        elseif phase in (:schedule, :matches) && haskey(pending, id)
            phase = :matches
            index, expected = pending[id]
            kind == expected || throw(ArgumentError("expected $expected for $id at $source"))
            row = schedule[index]
            if kind == "match_start"
                command = field(event, "command")
                field(event, "mode") == "evaluate" && field(event, "map") == row.map &&
                    command isa AbstractVector && "--league-evaluate" in command && "--league-train" ∉ command ||
                    throw(ArgumentError("not the scheduled evaluation at $source"))
                pending[id] = (index, "evaluation_record")
            elseif kind == "evaluation_record"
                record = field(event, "record")
                result = league_outcome(record, row, source)
                for key in ("produced_units", "completed_buildings", "kills", "razings")
                    value = field(record, key)
                    value isa Int && value >= 0 || throw(ArgumentError("invalid $key at $source"))
                    activity[key] += value
                end
                activity["games_producing_units"] += record["produced_units"] > 0
                for counts in (score, get!(league_counts, per_map, row.map))
                    counts["matches"] += 1
                    counts[result] += 1
                end
                pending[id] = (index, "match_complete")
            else
                receipt = league_policy(field(event, "performance"), source)
                isnothing(policy) || receipt == policy || throw(ArgumentError("policy changed at $source"))
                policy = receipt
                delete!(pending, id)
            end
        elseif phase == :matches && kind == "evaluation_aggregate" && isempty(pending)
            metrics = field(event, "metrics")
            score["win_rate"] = score["wins"] / length(schedule)
            field(event, "complete") === true && field(event, "action_selection") == "greedy" &&
                metrics isa AbstractDict && all(field(metrics, k) == v for (k, v) in score) &&
                field(metrics, "per_map") == per_map ||
                throw(ArgumentError("aggregate disagrees with completed greedy matches at $source"))
            phase = :aggregate
        elseif phase == :aggregate && kind == "orchestration_complete"
            field(event, "mode") == "evaluate" && field(event, "failures") === 0 &&
                field(event, "matches") === length(schedule) || throw(ArgumentError("failed evaluation at $source"))
            phase = :done
        else
            throw(ArgumentError("unexpected $kind during $phase at $source"))
        end
    end
    phase == :done || throw(ArgumentError("incomplete evaluation: $path"))
    all(n -> n * 4 * length(seats) == length(schedule), Iterators.flatten(values(seats))) ||
        throw(ArgumentError("expected equal coverage of all four seats on every map: $path"))
    score["activity"] = activity
    score["checkpoint_sha256"] = policy.checkpoint
    score["snapshot_sha256"] = policy.snapshot
    return schedule, score
end

function league_comparison(candidate_log, baseline_log)
    schedule, candidate = league_evaluation(candidate_log)
    reverse_schedule, baseline = league_evaluation(baseline_log)
    schedule == reverse_schedule || throw(ArgumentError("league evaluation schedules differ"))
    candidate["checkpoint_sha256"] == baseline["snapshot_sha256"] &&
        candidate["snapshot_sha256"] == baseline["checkpoint_sha256"] ||
        throw(ArgumentError("league evaluations must reverse the same two policies"))
    passed = candidate["wins"] > 0 && candidate["win_rate"] > baseline["win_rate"]
    return obj(; candidate, baseline, passed)
end
