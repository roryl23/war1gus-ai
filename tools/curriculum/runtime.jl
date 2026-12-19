lua(value::Nothing) = "nil"
lua(value::Union{Integer,AbstractFloat}) = string(value)
lua(value::AbstractString) = "\"" * replace(value, "\\" => "\\\\", "\"" => "\\\"", "\n" => "\\n") * "\""
lua(values::Union{Tuple,AbstractVector}) = "{" * join((lua(v) for v in values), ',') * "}"
lua(d::AbstractDict) = "{" * join(("[$(lua(k))]=$(lua(d[k]))" for k in sort!(collect(keys(d)))), ',') * "}"
checkpoint_digest(path) = bytes2hex(open(sha256, path))

function curriculum_identity(mode, checkpoint_sha256)
 evaluate = mode == "evaluate"
 identity = obj(; checkpoint_sha256, selection=evaluate ? "greedy" : "teacher",
                mode=evaluate ? "league-evaluate" : "demonstration-collection",
                read_only=true, eval_training_mixture=false, rebalanced_stats=true,
                required_checkpoint_version=MANIFEST["learning_contract"]["checkpoint_version"])
 evaluate || (identity["checkpoint_used_for_inference"] = false)
 return identity
end

function parse_events(lines)
 events = Dict{String,Any}[]
 for line in lines
  event = child_json_object(line)
  isnothing(event) || push!(events, event)
 end
 return events
end

# Preserve symlinks but prune the installed AI bundle *before* copying. The chosen
# model binary and private checkpoint are external to this temporary runtime.
function overlay_runtime(source, directory)
 target = joinpath(directory, "data.War1gus")
 function copy_tree(relative)
  mkdir(joinpath(target, relative))
  for name in readdir(joinpath(source, relative); sort=false)
   path = joinpath(relative, name)
   path == joinpath("scripts", "ai", "war1gus") && continue
   src = joinpath(source, path)
   if !islink(src) && isdir(src) && path in ("scripts", joinpath("scripts", "ai"))
    copy_tree(path)
   else
    cp(src, joinpath(target, path); follow_symlinks=false)
   end
  end
 end
 copy_tree("")
 sync_runtime(ROOT, target)
 return target
end

function free_tcp_port()
 socket = listen(ip"127.0.0.1", 0)
 try
  return Int(getsockname(socket)[2])
 finally
  close(socket)
 end
end

function run_engine(command::Cmd, env, stdout_path, stderr_path, timeout_seconds;
                    timeout_message="Curriculum engine exceeded wall-clock deadline")
 open(stdout_path, "w") do out
  open(stderr_path, "w") do err
   timed_out, status = run_match_process(Cmd(command; dir=ROOT), env, out, timeout_seconds; error_log=err)
   timed_out && println(err, '\n', timeout_message)
   return timed_out ? -9 : status
  end
 end
end

function launch_scenario(a, config, directory)
 runtime = overlay_runtime(a.runtime, directory)
 map_path = generated_map(directory, config, a.seed)
 startup = joinpath(directory, "start.lua")
 write(startup, """
 preferences=preferences or {}
 preferences.RebalancedStats=true
 Load("scripts/stratagus.lua")
 assert(preferences.RebalancedStats, "rebalanced rules did not load")
 SetTitleScreens({})
 preferences.War1gusAiHost="127.0.0.1"
 CustomStartup=function()
 InitGameSettings()
 math.randomseed($(config["simulationSeed"]))
 GameSettings.GameType=-1
 RunMap($(lua(map_path)),false)
 Exit(0)
 end
 """)
 env = engine_environment(a, "model.jsonl", a.mode == "collect")
 return run_engine(`$(a.engine) -b -r -d $runtime -c $startup`, env, joinpath(a.output, "engine.stdout"),
                   joinpath(a.output, "engine.stderr"), 1200)
end

function engine_environment(a, log_name, collect_demonstrations)
 return Dict("SDL_VIDEODRIVER" => "dummy", "SDL_AUDIODRIVER" => "dummy", "STRATAGUS_UNBUFFERED_STDIO" => "1",
            "WAR1GUS_AI_MODE" => "league-evaluate", "WAR1GUS_AI_READ_ONLY" => "1",
            "WAR1GUS_AI_EVAL_TRAINING_MIXTURE" => "0", "WAR1GUS_AI_TRAIN_PLAYER" => string(a.seat),
            "WAR1GUS_AI_SEED" => string(a.seed), "WAR1GUS_AI_SNAPSHOT" => a.checkpoint,
            "WAR1GUS_AI_LEAGUE_DIR" => joinpath(a.output, "league"), "WAR1GUS_AI_BINARY" => a.binary,
            "WAR1GUS_AI_CHECKPOINT" => a.checkpoint, "WAR1GUS_AI_PORT" => string(free_tcp_port()),
            "XDG_STATE_HOME" => joinpath(a.output, "state"), "WAR1GUS_AI_LOG_PATH" => joinpath(a.output, log_name),
            "WAR1GUS_AI_EXECUTION_DIAGNOSTICS" => "1", "WAR1GUS_AI_VERBOSE_LOG" => "1",
            "WAR1GUS_AI_COLLECT_DEMONSTRATIONS" => (collect_demonstrations ? "1" : "0"),
            "WAR1GUS_AI_PREFIX_CYCLES" => string(a.prefix_cycles))
end

function collection_metadata!(identity, events, a, before, after)
 a.mode == "collect" || return nothing
 metadata = obj(type="teacher-only", prefix_cycles=a.prefix_cycles, model_step_count=0,
                checkpoint_sha256_before=before, checkpoint_sha256_after=after, checkpoint_unchanged=before == after)
 a.scenario == "match" && (metadata["requested_opponent_ai_type"] = a.opponent_ai)
 a.prefix_cycles == 0 && return metadata
 receipt = prefix_handoff_receipt(events, a.seat, a.prefix_cycles)
 reason = receipt["reason"]
 model = Dict{String,Any}[]
 if isnothing(reason)
  try
   model = parse_events(eachline(joinpath(a.output, "model.jsonl")))
  catch err
   err isa Union{SystemError,Base.IOError} || rethrow()
   reason = "model-log-missing"
  end
  isnothing(reason) && (reason = prefix_model_audit(events, model, a.checkpoint, a.seat, receipt))
 end
 if after != before
  reason = isnothing(after) ? "checkpoint-unreadable-after-run" : "checkpoint-mutated"
 end
 steps = count(e -> e["type"] == "war1gus-ai.prefix-step" && field(e, "player") == a.seat &&
               field(e, "origin") == "model" && field(e, "stage") in ("actor", "action", "entity", "x", "y") &&
               field(e, "selection") isa Int && e["selection"] >= 0 && field(e, "sequence") isa Int &&
               0 <= e["sequence"] < 2^32, events)
 greedy = any(e -> e["type"] == "league_configuration" && field(e, "snapshot_override") == a.checkpoint &&
              field(e, "action_selection") == "greedy" && field(e, "read_only") === true, model)
 valid = receipt["valid"]
 identity["selection"] = valid && greedy ? "greedy-prefix-then-teacher" :
                         steps > 0 && greedy ? "greedy-prefix-no-handoff" :
                         steps > 0 ? "model-prefix-unverified" : "prefix-no-inference"
 identity["checkpoint_used_for_inference"] = steps > 0
 metadata["type"] = valid ? "model-prefix-then-teacher" : steps == 0 ? "model-prefix-unavailable" :
                    receipt["reason"] in ("early-terminal", "missing-handoff") ? "model-prefix-only" : "model-prefix-invalid-handoff"
 for k in ("handoff_index", "handoff_cycle", "handoff_player", "handoff_origin")
  metadata[k] = receipt[k]
 end
 return merge!(metadata, obj(model_step_count=steps, handoff_stage=valid ? "actor" : nothing,
                             handoff_root=valid ? true : nothing, handoff_pending_free=valid ? true : nothing,
                             handoff_last_model_sequence=valid ? events[receipt["handoff_index"] + 1]["last_sequence"] : nothing,
                             handoff_valid=valid, failure_reason=reason))
end

function opening_recorded(context, a)
 players = field(context, "players", [])
 units = field(context, "units", [])
 match = a.scenario == "match"
 length(players) == 4 && Set(field(p, "player") for p in players) == Set(0:3) || return false
 for p in players
  seat, race = p["player"], p["race"]
  required = match || seat == a.seat ? a.starting_workers : 5
  field(p, "active_units", 0) >= required + 1 && field(p, "gold") == a.gold && field(p, "wood") == a.wood || return false
  active(u) = field(u, "owner") == seat && field(u, "active") === true
  any(u -> active(u) && field(u, "ident") == "unit-$race-town-hall", units) || return false
  worker = race == "orc" ? "unit-peon" : "unit-peasant"
  seat == a.seat || count(u -> active(u) && field(u, "ident") == worker, units) >= required || return false
 end
 mines = count(u -> field(u, "owner") == 15 && field(u, "ident") == "unit-gold-mine" && field(u, "held", 0) > 0, units)
 return mines >= (match ? 4 : 12) && field(context, "forest_tiles", 0) > 0 && field(context, "size") == a.size &&
        (!match || context["starting_roster"]["valid"])
end

function observed_report(events, a, config, status, identity, metadata)
 oftype(name) = [e for e in events if e["type"] == name]
 function single(name)
  matches = oftype(name)
  return length(matches) == 1 ? only(matches) : nothing
 end
 seed = single("curriculum_rng_config")
 recorded = field(seed, "layout_seed") == a.seed && field(seed, "lua_seed") == config["simulationSeed"] &&
            field(seed, "native_init_seed") == NATIVE_INIT_SEED && field(seed, "native_mode") == "InitSyncRand-fixed"
 workers = single("curriculum_workers")
 completed = status == 0 && recorded && field(workers, "player") == a.seat &&
             field(workers, "requested_primary") == a.starting_workers && field(workers, "actual_primary") == a.starting_workers &&
             field(workers, "actual_owned") isa Int && workers["actual_owned"] >= a.starting_workers &&
             any(e -> e["type"] == "curriculum_end", events) &&
             any(e -> e["type"] == "curriculum_rules" && field(e, "rebalanced_stats") === true, events) &&
             !any(e -> e["type"] == "execution_dropped" && field(e, "count", 0) > 0, events)
 if a.scenario == "cargo"
  cargo = [e for e in oftype("curriculum_precondition_ready") if field(e, "source") == "saved-unit-cargo" &&
           field(e, "player") == a.seat && field(e, "held", 0) > 0 && field(e, "resource_id") isa Union{String,Int}]
  completed &= length(cargo) == 2 && cargo[1]["actor"] != cargo[2]["actor"] &&
               cargo[1]["resource_id"] != cargo[2]["resource_id"] && isempty(oftype("curriculum_precondition_failed"))
 end
 context = a.scenario in ("economy-diverse", "match") ? single("curriculum_initial_context") : nothing
 if a.scenario == "match"
  if !isnothing(context)
   context = merge(context, obj(starting_roster=match_starting_roster(context, a.starting_workers, a.starting_roads)))
  end
  stats = oftype("curriculum_match_end_stats")
  ready = single("curriculum_match_opponents_ready")
  completed &= field(single("curriculum_end"), "outcome") in ("victory", "defeat", "draw", "timeout") &&
               length(stats) == 4 && Set(field(e, "player") for e in stats) == Set(0:3) &&
               field(ready, "player") == a.seat && field(ready, "local_player") == a.seat &&
               field(ready, "opponents") == 3 && isempty(oftype("curriculum_match_precondition_failed"))
 end
 if a.scenario in ("economy-diverse", "match")
  completed &= opening_recorded(context, a)
 end
 resources = obj(gold=a.gold, wood=a.wood)
 for p in field(context, "players", [])
  if field(p, "player") == a.seat
   resources = obj(gold=p["gold"], wood=p["wood"])
   break
  end
 end
 return report(events, a.race, a.mode, nothing; model_identity=identity, learning_contract=MANIFEST["learning_contract"],
               completed, expected_player=a.seat, initial_resources=resources,
               initial_workers=obj(requested_primary=a.starting_workers, actual_primary=field(workers, "actual_primary"),
                                   actual_owned=field(workers, "actual_owned")), map_size=field(context, "size", a.size),
               seeds=obj(layout=a.seed, lua=config["simulationSeed"], native_initialization=recorded ? "InitSyncRand-fixed" : nothing,
                         native_init_seed=recorded ? NATIVE_INIT_SEED : nothing), initial_context=context,
               collection_metadata=metadata, opponent_ai_type=a.opponent_ai)
end

function run_scenario(a, config, before)
 status = mktempdir(; prefix="war1gus-curriculum-") do directory
  launch_scenario(a, config, directory)
 end
 after = try
  checkpoint_digest(a.checkpoint)
 catch err
  a.prefix_cycles > 0 && err isa Union{SystemError,Base.IOError} || rethrow()
  nothing
 end
 if after != before && a.prefix_cycles == 0
  println(stderr, "Input checkpoint changed during curriculum run: $before -> $after")
  return 2
 end
 events = parse_events(eachline(joinpath(a.output, "engine.stdout")))
 identity = curriculum_identity(a.mode, before)
 metadata = collection_metadata!(identity, events, a, before, after)
 result = observed_report(events, a, config, status, identity, metadata)
 reason = field(metadata, "failure_reason")
 if a.mode == "collect"
  corpus = joinpath(a.output, "demonstrations.jsonl")
  if a.prefix_cycles > 0
   terminals = [e for e in events if e["type"] == "curriculum_end"]
   metadata["native_outcome"] = length(terminals) == 1 ? field(only(terminals), "outcome") : nothing
   metadata["native_run_completed"] = result["completed"]
   !result["completed"] && isnothing(reason) && (reason = "native-run-incomplete")
   if isnothing(reason)
    result["promoted_records"] = promote_corpus(events, corpus, a.race; handoff_index=metadata["handoff_index"])
    result["promoted_records"] == 0 && (reason = "no-post-handoff-effect-backed-teacher-rows")
   else
    write(corpus, "")
    result["promoted_records"] = 0
   end
   metadata["failure_reason"] = reason
   result["completed"] &= isnothing(reason)
  else
   result["promoted_records"] = promote_corpus(events, corpus, a.race)
  end
 end
 write_json(joinpath(a.output, "capabilities.result.json"), result)
 if !result["completed"]
  println(stderr, isnothing(reason) ? "Engine run incomplete, rebalanced rules missing, or execution diagnostics dropped; " :
          "Model-prefix collection failed: $reason; ", "inspect engine.stdout/engine.stderr")
  return 2
 elseif a.mode == "collect" && result["promoted_records"] == 0
  println(stderr, "No demonstrated action produced a verified real effect; corpus is empty")
  return 2
 end
 println(json_value(delete!(result, "events")))
 return 0
end
