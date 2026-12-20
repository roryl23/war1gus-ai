# Native saves are Lua scripts. Read the calls as data, never execute the save.
function saved_call(text, name, identifier)
    header = match(Regex("(?m)^\\Q$name\\E\\($identifier\\s*,"), text)
    isnothing(header) && throw(ArgumentError("native save has no $name($identifier)"))
    return saved_call_body(text, header, name, identifier)
end

function saved_call_body(text, header, name, identifier)
    depth = 1
    quoted = escaped = false
    offset = header.offset + ncodeunits(header.match)
    while offset <= lastindex(text)
        c = text[offset]
        if quoted
            if escaped
                escaped = false
            elseif c == '\\'
                escaped = true
            elseif c == '"'
                quoted = false
            end
        elseif c == '"'
            quoted = true
        elseif c == '('
            depth += 1
        elseif c == ')'
            depth -= 1
            depth == 0 && return SubString(text, header.offset, offset)
        end
        offset = nextind(text, offset)
    end
    throw(ArgumentError("native save has truncated $name($identifier)"))
end

function saved_property(text, key, value)
    return occursin(Regex("\"$key\",\\s*\"\\Q$value\\E\""), text)
end

"""Audit private counters and worker containment that visible unit variables omit."""
function saved_job_audit(path, ready, prepared)
    text = endswith(path, ".gz") ? read(`gzip -dc -- $path`, String) : read(path, String)
    cycle_match = match(r"(?m)^GameCycle = (\d+)\r?$", text)
    cycle = isnothing(cycle_match) ? 0 : parse(Int, cycle_match[1])
    cycle > 0 && cycle == field(ready, "cycle") ||
        throw(ArgumentError("native save cycle differs from simultaneous readiness"))
    occursin(r"(?m)^local oldCreateUnit = CreateUnit\r?$", text) ||
        throw(ArgumentError("save lacks native map replay header"))
    player = saved_call(text, "Player", ready["player"])
    resources = match(r"\"resources\",\s*\{([^}]*)\}", player)
    isnothing(resources) && throw(ArgumentError("native save lacks player resources"))
    balances = Dict(m[1] => parse(Int, m[2]) for m in eachmatch(r"\"([^\"]+)\",\s*(-?\d+)", resources[1]))
    all(name -> get(balances, name, nothing) == field(ready, name), ("gold", "wood")) ||
        throw(ArgumentError("saved paid resources differ from native readiness"))
    saved_property(player, "ai-name", "war1gus-ai") ||
        throw(ArgumentError("preparation did not retain registered war1gus-ai"))

    # Timer slots follow the order of the native upgrade definitions, not unit slots.
    names = [m[1] for m in eachmatch(r"(?m)^DefineAllow\(\"(upgrade-[^\"]+)\"", text)]
    index = findfirst(==(ready["upgrade"]), names)
    timers = match(r"\"timers\",\s*\{([^}]*)\}", player)
    if isnothing(timers) || isnothing(index)
        throw(ArgumentError("native save lacks research timer or upgrade identifier"))
    end
    timer_values = [parse(Int, m.match) for m in eachmatch(r"-?\d+", timers[1])]
    index <= length(timer_values) && timer_values[index] > 0 ||
        throw(ArgumentError("research was accepted but has no serialized progress"))

    units = Dict{Int,SubString{String}}()
    for header in eachmatch(r"(?m)^Unit\((\d+),", text)
        slot = parse(Int, header[1])
        haskey(units, slot) && throw(ArgumentError("native save contains duplicate unit slots"))
        units[slot] = saved_call_body(text, header, "Unit", slot)
    end
    owner = Regex("\"player\",\\s*$(ready["player"])\\b")
    function active_job(role, ident, order)
        unit = get(units, ready[role], "")
        saved_property(unit, "type", ident) && occursin(owner, unit) ||
            throw(ArgumentError("saved $role slot, owner, or type differs from readiness"))
        found = match(Regex("\"orders\",\\s*\\{\\s*\\{\"$order\"([^}]*)\\}"), unit)
        if isnothing(found) || occursin("\"finished\"", found[1])
            throw(ArgumentError("saved $role has no active native $order"))
        end
        return found[1]
    end
    built = active_job("foundation", ready["building_ident"], "action-built")
    train = active_job("trainer", prepared["trainer"], "action-train")
    research = active_job("researcher", prepared["researcher"], "action-research")
    progress = match(r"\"progress\",\s*(\d+)", built)
    ticks = match(r"\"ticks\",\s*(\d+)", train)
    worker = match(r"\"worker\",\s*\"U([0-9A-F]+)\"", built)
    foundation = units[ready["foundation"]]
    contained = match(r"\"units-contained\",\s*\{([^}]*)\}", foundation)
    inside = isnothing(contained) ? Int[] :
        [parse(Int, m[1]; base=16) for m in eachmatch(r"\"U([0-9A-F]+)\"", contained[1])]
    progress_value = isnothing(progress) ? 0 : parse(Int, progress[1])
    tick_value = isnothing(ticks) ? 0 : parse(Int, ticks[1])
    worker_slot = isnothing(worker) ? nothing : parse(Int, worker[1]; base=16)
    if progress_value <= 0 || tick_value <= 0 ||
       !saved_property(train, "type", ready["trainee"]) || !saved_property(research, "upgrade", ready["upgrade"]) ||
       worker_slot != ready["builder"] || !(ready["builder"] in inside)
        throw(ArgumentError("native jobs lack progress, producer, worker containment, or arguments"))
    end
    builder = get(units, ready["builder"], "")
    site = match(r"\"tile\",\s*\{\s*(-?\d+)\s*,\s*(-?\d+)\s*\}", foundation)
    slots = Dict(role => ready[role] for role in ("builder", "foundation", "trainer", "researcher"))
    if !allunique(values(slots)) || !saved_property(builder, "type", prepared["trainee"]) ||
       !occursin(owner, builder) || !occursin("\"removed\"", builder) || isnothing(site) ||
       (parse(Int, site[1]), parse(Int, site[2])) != (ready["x"], ready["y"])
        throw(ArgumentError("native save has duplicate, misplaced, or uncontained actors"))
    end
    if field(ready, "live_server") !== false || occursin(r"(?m)^\s*stratagus\.gameData\.War1gusAiServer\s*=", text)
        throw(ArgumentError("preparation serialized a live model server"))
    end
    return obj(save_sha256=checkpoint_digest(path), cycle=cycle,
               resources=obj(gold=balances["gold"], wood=balances["wood"]), slots=slots,
               foundation_progress=progress_value, foundation_worker=worker_slot, contained_slots=inside,
               training_ticks=tick_value, research_timer=timer_values[index])
end

const AI_REPLAY_LINE = r"^Log\( \{ GameCycle = (\d+), AiBatch = \{ Player = (\d+), Sequence = (\d+), Commands = \{(.*?)\} \}, Action = \"ai-command-batch\","
const AI_REPLAY_COMMAND = r"\{ Verb = \"([^\"]+)\", Actor = (\d+), X = \d+, Y = \d+, Target = \d+ \},"

"""Read actual validated AI dispatch, not merely accepted queued batches."""
function native_executed_batches(user, ready)
    logs = [joinpath(dir, file) for (dir, _, files) in walkdir(user) for file in files
            if startswith(file, "log_of_stratagus_") && endswith(file, ".log")]
    isempty(logs) && throw(ArgumentError("private native AI replay command log is missing"))
    actors = (ready["foundation"], ready["trainer"], ready["researcher"])
    executed = Dict{String,Any}[]
    sources = Dict{String,Any}[]
    for log in sort!(logs)
        push!(sources, obj(path=log, sha256=checkpoint_digest(log)))
        for (number, line) in enumerate(eachline(log))
            occursin("Action = \"ai-command-batch\"", line) || continue
            batch = match(AI_REPLAY_LINE, line)
            isnothing(batch) && throw(ArgumentError("unparseable native AI batch in $log:$number"))
            cycle = parse(Int, batch[1])
            cycle > ready["cycle"] || continue
            player = parse(Int, batch[2])
            sequence = parse(Int, batch[3])
            commands = batch[4]
            parsed = 0
            for command in eachmatch(AI_REPLAY_COMMAND, commands)
                parsed += 1
                actor = parse(Int, command[2])
                actor in actors || continue
                push!(executed, obj(cycle=cycle, player=player, sequence=sequence,
                                    verb=String(command[1]), actor=actor, source=log, line=number))
            end
            parsed == count("Verb = \"", commands) ||
                throw(ArgumentError("unparseable native AI command in $log:$number"))
        end
    end
    return executed, sources
end

function prepare_startup(path, map_path, seed)
    write(path, """
        preferences=preferences or {}
        preferences.RebalancedStats=true
        Load("scripts/stratagus.lua")
        SetTitleScreens({})
        preferences.War1gusAiHost="127.0.0.1"
        CustomStartup=function()
        InitGameSettings()
        math.randomseed($seed)
        GameSettings.GameType=-1
        War1gusCurriculumPrepareFreshMap=true
        RunMap($(lua(map_path)),false)
        Exit(0)
        end
        """)
end

function resume_startup(path, resume, save_path)
    write(path, """
        local resumeConfig=$(lua(resume))
        local savePath=$(lua(save_path))
        War1gusCurriculumPrepareFreshMap=false
        preferences=preferences or {}
        preferences.RebalancedStats=true
        Load("scripts/stratagus.lua")
        SetTitleScreens({})
        CustomStartup=function()
        War1gusCurriculumPrepareFreshMap=false
        GameStarting=function()
          preferences=preferences or {}
        preferences.RebalancedStats=true
          preferences.War1gusAiHost="127.0.0.1"
          assert(stratagus.gameData.War1gusAiServer==nil,"preparation restored a live model server")
          ReInitAiGameData()
          War1gusAiTeacherProposal=nil
        War1gusAiTeacherEvent=nil
          dofile($(lua(joinpath(PACKAGE, "curriculum.lua"))))
          War1gusCurriculumInstall(resumeConfig)
        end
        StartSavedGame(savePath)
        Exit(0)
        end
        """)
end

function execute_prepared_stage(args, runtime, user, stage, startup; save=nothing)
    env = engine_environment(args, "$stage.model.jsonl", isnothing(save) || args.mode == "collect")
    command = `$(args.engine) -b -r -d $runtime -u $user -c $startup`
    isnothing(save) || (command = `$command -G $save`)
    stdout_path = joinpath(args.output, "$stage.stdout")
    status = run_engine(command, env, stdout_path, joinpath(args.output, "$stage.stderr"), 1200)
    return status, parse_events(eachline(stdout_path))
end

function cancellation_preparation(args, prepared, status, events)
    model = joinpath(args.output, "prepare.model.jsonl")
    if isfile(model) && !isempty(parse_events(eachline(model)))
        throw(ArgumentError("preparation unexpectedly started a model server"))
    end
    starts = [e for e in events if e["type"] == "curriculum_preparation_start"]
    saves = [e for e in events if e["type"] == "curriculum_preparation_ready"]
    if status != 0 || length(starts) != 1 || length(saves) != 1 ||
       any(e -> e["type"] in ("curriculum_precondition_failed", "execution_dropped"), events)
        throw(ArgumentError("native preparation did not reach one complete, diagnostics-clean save"))
    end
    start, ready = only(starts), only(saves)
    linked(e) = e["type"] == "construction_start_effect" && field(e, "unit") == ready["foundation"] &&
                field(e, "actor") == ready["builder"] && field(e, "owner") == args.seat &&
                field(e, "ident") == ready["building_ident"] && field(e, "x") == field(ready, "x") &&
                field(e, "y") == field(ready, "y")
    if field(ready, "player") != args.seat || field(start, "player") != args.seat ||
       field(ready, "building_ident") != prepared["building"] || field(ready, "trainee") != prepared["trainee"] ||
       field(ready, "upgrade") != prepared["upgrade"] || field(ready, "builder_contained") !== true ||
       field(ready, "live_server") !== false || !(field(ready, "slots") isa Union{AbstractString,AbstractVector}) ||
       field(start, "gold", 0) <= field(ready, "gold", 0) || field(start, "wood", 0) <= field(ready, "wood", 0) ||
       field(start, "slots") == ready["slots"] || !any(linked, events) || any(e -> e["type"] == "war1gus-ai.server", events)
        throw(ArgumentError("preparation has no paid linked native three-job state"))
    end
    return start, ready
end

function paid_control_spell(start, ready)
    mana = field(start, "caster_mana")
    after = field(ready, "caster_mana_after")
    return field(ready, "spell_cycle", -1) >= start["cycle"] &&
           field(ready, "spawn_cycle", -1) >= ready["spell_cycle"] && field(ready, "caster") == field(start, "caster") &&
           mana isa Integer && mana > 0 && mana == field(start, "caster_mana_max") && field(start, "spell_allow") == "R" &&
           field(ready, "caster_mana_before") == mana && field(ready, "caster_mana_max_before") == start["caster_mana_max"] &&
           field(ready, "spell_allow") == "R" && after isa Integer && after < mana
end

function control_preparation(args, focus, status, events)
    starts = [e for e in events if e["type"] == "curriculum_control_preparation_start"]
    saves = [e for e in events if e["type"] == "curriculum_control_preparation_ready"]
    failure = "native control spell/order preparation failed"
    if status != 0 || length(starts) != 1 || length(saves) != 1 ||
       any(e -> e["type"] in ("curriculum_precondition_failed", "execution_dropped", "war1gus-ai.server"), events)
        throw(ArgumentError(failure))
    end
    start, ready = only(starts), only(saves)
    if field(ready, "key") != focus["key"] || field(ready, "player") != args.seat ||
       field(ready, "live_server") !== false || field(ready, "actor", -1) < 0 ||
       (focus["verb"] == "stop" && !(field(ready, "pre_order") in ("move", "stand-ground"))) ||
       (haskey(focus, "spell") && !paid_control_spell(start, ready))
        throw(ArgumentError(failure))
    end
    return start, ready
end

function check_prepared_restore(args, ready, status, events, control)
    restore_type = control ? "curriculum_control_restore_ready" : "curriculum_restore_ready"
    restored = [e for e in events if e["type"] == restore_type]
    required = control ? ("key", "actor", "action") :
        ("cycle", "player", "builder", "builder_contained", "foundation", "trainer", "researcher",
         "building_ident", "trainee", "upgrade", "x", "y", "gold", "wood", "slots")
    excluded = control ? ("curriculum_precondition_failed", "curriculum_control_preparation_ready") :
        ("curriculum_preparation_ready", "curriculum_preparation_start", "curriculum_precondition_failed")
    teacher(e) = startswith(e["type"], "teacher_") || e["type"] == "war1gus-ai.demonstration"
    if status != 0 || length(restored) != 1 || field(only(restored), "teacher_hooks") !== false ||
       any(k -> field(only(restored), k) != (control ? ready[k] : field(ready, k)), required) ||
       any(e -> e["type"] in excluded, events) || (args.mode == "evaluate" && any(teacher, events))
        throw(ArgumentError(control ? "control restore was not the native prepared opportunity" :
                                      "native restore or teacher-free model run failed"))
    end
end

function check_greedy_evaluation(args, checkpoint_path, events, log_name; require_terminal)
    model = parse_events(eachline(joinpath(args.output, log_name)))
    greedy(e) = e["type"] == "league_configuration" && field(e, "snapshot_override") == checkpoint_path &&
                field(e, "checkpoint") == checkpoint_path && field(e, "checkpoint_loaded") === true &&
                field(e, "train_player") == args.seat && field(e, "action_selection") == "greedy" &&
                field(e, "read_only") === true
    request(e, kind) = e["type"] == "network_request" && field(e, "request_kind") == kind && field(e, "player") == args.seat
    if count(greedy, model) != 1 || count(e -> e["type"] == "league_configuration", model) != 1 ||
       !any(e -> request(e, "step"), model)
        throw(ArgumentError("evaluation never queried the intended greedy checkpoint"))
    end
    require_terminal || return
    actions = [e for e in events if e["type"] == "war1gus-ai.action" && field(e, "player") == args.seat]
    sequence = length(actions)
    if args.scenario == "match"
        decisions = (e for e in model if e["type"] == "decision_scores" && field(e, "player") == args.seat)
        index = 0
        for decision in decisions
            index += 1
            index <= sequence && field(decision, "sequence") == index - 1 &&
                field(decision, "action_selection") == "greedy" && field(decision, "collectable") === false &&
                field(decision, "selected") isa Int && decision["selected"] == field(actions[index], "candidate") ||
                throw(ArgumentError("engine action does not match greedy decision $index"))
        end
        index == sequence || throw(ArgumentError("missing greedy decision receipts"))
    end
    terminal(e) = e["type"] == "reward_decomposition" && field(e, "session_id") == args.seat &&
                  field(e, "sequence") == sequence && field(e, "terminal") === true
    finalized(e) = e["type"] == "episode_finalized" && field(e, "player") == args.seat &&
                   field(e, "sequence") == sequence && field(e, "trained") === false
    if sequence == 0 || count(e -> request(e, "step"), model) != sequence ||
       any(e -> field(e, "event") in ("invalid-selection", "terminal-delivery-failed"), events) ||
       count(e -> request(e, "end") && field(e, "sequence") == sequence, model) != 1 ||
       count(terminal, model) != 1 || count(finalized, model) != 1 || last(model)["type"] != "server_stop"
        throw(ArgumentError("evaluation model log lacks completed native-matched terminal proof"))
    end
end

function prepared_report(args, config, checkpoint_before, events, preparation, user, control)
    ready = preparation["ready"]
    executed, sources = control ? (nothing, nothing) : native_executed_batches(user, ready)
    prepared = control ? nothing : ready
    output = joinpath(args.output, "capabilities.result.json")
    completed = any(e -> e["type"] == "curriculum_end", events) &&
                !any(e -> e["type"] == "execution_dropped" && field(e, "count", 0) > 0, events)
    result = report(events, args.race, args.mode, nothing;
                    prepared, executed_batches=executed, completed, expected_player=args.seat,
                    learning_contract=MANIFEST["learning_contract"],
                    model_identity=curriculum_identity(args.mode, checkpoint_before),
                    initial_resources=obj(gold=args.gold, wood=args.wood),
                    initial_workers=obj(requested_primary=args.starting_workers), map_size=args.size,
                    seeds=obj(layout=args.seed, lua=config["simulationSeed"],
                              native_initialization="InitSyncRand-fixed", native_init_seed=NATIVE_INIT_SEED))
    result["native_preparation"] = preparation
    if !control
        result["native_execution"] = obj(sources=sources, batches=executed)
    end
    write_json(output, result)
    if args.mode == "collect"
        result["promoted_records"] = promote_corpus(events, joinpath(args.output, "demonstrations.jsonl"), args.race;
                                                    prepared, executed_batches=executed)
    end
    if !result["completed"] || (args.mode == "collect" && result["promoted_records"] == 0)
        prefix = control ? "control" : "resumed"
        throw(ArgumentError("$prefix gameplay incomplete or no native-linked demonstration"))
    end
    println(json_value(Dict(k => v for (k, v) in result if k != "events")))
    return 0
end

function run_prepared(args, config, checkpoint_path, checkpoint_before, runtime, user; control)
    # Preparation always uses the bounded ordinary teacher, even for evaluation.
    merge!(config, obj(mode="collect", phase="prepare", saveName=control ? "control-ready.sav" : "cancel-ready.sav",
                       timeout=control ? 400 : 12000))
    map_path = generated_map(args.output, config, args.seed)
    mkdir(user)
    prepare = joinpath(args.output, "prepare.lua")
    prepare_startup(prepare, map_path, config["simulationSeed"])
    try
        status, events = execute_prepared_stage(args, runtime, user, "prepare", prepare)
        start, ready = control ? control_preparation(args, config["control"], status, events) :
                                 cancellation_preparation(args, config["prepared"], status, events)
        name = config["saveName"]
        saves = [joinpath(dir, file) for (dir, _, files) in walkdir(user) for file in files
                 if file == name || file == name * ".gz"]
        length(saves) == 1 || throw(ArgumentError(control ? "expected one native control save" :
                                                  "expected exactly one native save in private user directory"))
        save = only(saves)
        record = joinpath(args.output, "preparation.json")
        if control
            save_hash = checkpoint_digest(save)
            retained_save = joinpath(args.output, basename(save))
            cp(save, retained_save; force=true)
            preparation = obj(start=start, ready=ready, save_sha256=save_hash)
            write_json(record, merge(preparation, obj(save_path=retained_save)))
        else
            audit = saved_job_audit(save, ready, config["prepared"])
            save_hash = audit["save_sha256"]
            preparation = obj(ready=ready, save=audit)
            write_json(record, obj(start=start, ready=ready, native_save=audit, save_path=save))
        end
        resume = merge(config, obj(mode=args.mode, phase="resume", timeout=args.cycles))
        resume[control ? "expectedControl" : "expectedPreparation"] = ready
        startup = joinpath(args.output, "resume.lua")
        save_path = "~save/$(basename(save))"
        resume_startup(startup, resume, save_path)
        status, events = execute_prepared_stage(args, runtime, user, "engine", startup; save=save_path)
        if control
            if checkpoint_digest(checkpoint_path) != checkpoint_before || checkpoint_digest(save) != save_hash ||
               checkpoint_digest(retained_save) != save_hash
                throw(ArgumentError("checkpoint or native control save changed"))
            end
        else
            checkpoint_digest(checkpoint_path) == checkpoint_before ||
                throw(ArgumentError("input checkpoint changed during cancellation roundtrip"))
            checkpoint_digest(save) == save_hash || throw(ArgumentError("native save changed during model-only resume"))
        end
        check_prepared_restore(args, ready, status, events, control)
        args.mode == "evaluate" && check_greedy_evaluation(args, checkpoint_path, events, "engine.model.jsonl";
                                                          require_terminal=control)
        return prepared_report(args, config, checkpoint_before, events, preparation, user, control)
    catch err
        err isa Union{ArgumentError,SystemError,Base.IOError,ProcessFailedException} || rethrow()
        label = control ? "Control" : "Cancellation"
        message = err isa ArgumentError ? err.msg : sprint(showerror, err)
        println(stderr, "$label roundtrip failed: $message; inspect retained preparation/engine logs")
        return 2
    end
end

function run_cancellation(args, config, checkpoint_path, checkpoint_before)
    # Retain the private runtime alongside the real save, map and both process logs.
    runtime = overlay_runtime(realpath(args.runtime), args.output)
    config["prepared"] = obj(building="unit-$(args.race)-farm", trainer="unit-$(args.race)-town-hall",
                             trainee=config["worker"], researcher="unit-$(args.race)-blacksmith",
                             upgrade=args.race == "human" ? "upgrade-sword1" : "upgrade-axe1")
    user = abspath(args.output, "private-user")
    return run_prepared(args, config, checkpoint_path, checkpoint_before, runtime, user; control=false)
end

function run_control(args, config, checkpoint_path, checkpoint_before)
    # Retain the save and logs, but not the extracted-data overlay.
    return mktempdir(; prefix="war1gus-control-runtime-") do scratch
        runtime = overlay_runtime(realpath(args.runtime), scratch)
        user = abspath(dirname(runtime), "private-user")
        run_prepared(args, config, checkpoint_path, checkpoint_before, runtime, user; control=true)
    end
end
