using Test
using Sockets

include(joinpath(@__DIR__, "..", "orchestrate.jl"))

function orchestration_args(mode; extras=String[], data_dir=joinpath(tempdir(), "war1gus-data"), matches=8,
 launcher=joinpath(tempdir(), "war1gus-launcher"), output=joinpath(tempdir(), "rollouts.jsonl"),
 state_root=joinpath(tempdir(), "war1gus-state"))
 base = String[
  mode, "--launcher", launcher, "--data-dir", data_dir,
  "--matches", string(matches), "--workers", mode == "train" ? "1" : "3",
  "--timeout-cycles", "12000", "--seed", "73", "--output", output,
  "--state-root", state_root, "--rollout-config", joinpath(tempdir(), "rollout.lua"),
 ]
 append!(base, extras)
 return base
end

function roster_map(data_dir, name, player_types; ai_types=Dict{Int,String}(), line_ending="\n")
 map = joinpath("maps", name * ".smp")
 path = joinpath(data_dir, map)
 mkpath(dirname(path))
 write(path, "DefinePlayerTypes(" * join(("\"" * type * "\"" for type in player_types), ", ") * ")" * line_ending)
 write(replace(path, r"\.smp$" => ".sms"),
  join(("SetAiType($seat, \"$ai\")" for (seat, ai) in sort!(collect(ai_types); by=first)), "\n") * "\n")
 return map
end

@testset "orchestration options reject invalid mode and incomplete evaluation" begin
 @test_throws ArgumentError parse_options(String[])
 @test_throws ArgumentError parse_options(["play"])
 @test_throws ArgumentError parse_options(orchestration_args("train"))
 @test_throws ArgumentError parse_options(orchestration_args("train"; extras=["--map", "goldrush", "--workers", "2"]))
 @test_throws ArgumentError parse_options(orchestration_args("train"; extras=["--map", "goldrush", "--reset"]))
 @test_throws ArgumentError parse_options(orchestration_args("evaluate"; extras=["--held-out-map", "ice"]))
 @test_throws ArgumentError parse_options(orchestration_args("evaluate"; extras=["--held-out-map", "ice", "--league-snapshot", joinpath(tempdir(), "frozen-opponent")]))
 @test_throws ArgumentError parse_options(orchestration_args("evaluate"; extras=["--held-out-map", "ice", "--checkpoint", joinpath(tempdir(), "policy"), "--reset"]))
 @test_throws ArgumentError parse_options(orchestration_args("train"; extras=["--map", "goldrush", "--training-mixture"]))
 withenv("WAR1GUS_AI_READ_ONLY" => "true") do
  @test_throws ArgumentError parse_options(orchestration_args("train"; extras=["--map", "goldrush", "--checkpoint", "policy", "--reset"]))
 end
 @test_throws ArgumentError parse_options(orchestration_args("evaluate"; extras=["--held-out-map", "ice", "--checkpoint", "policy", "--training-mixture", "--training-mixture"]))
 for (mode, selection) in (("train", ["--map", "goldrush"]), ("evaluate", ["--held-out-map", "ice", "--checkpoint", joinpath(tempdir(), "policy")]))
  @test_throws ArgumentError parse_options(orchestration_args(mode; extras=[selection; "--fast-forward"; "--fast-forward"]))
  @test_throws ArgumentError parse_options(orchestration_args(mode; extras=[selection; "--headless"; "--headless"]))
  @test_throws ArgumentError parse_options(orchestration_args(mode; extras=[selection; "--headless"; "--fast-forward"]))
 end
 @test_throws ArgumentError parse_options(orchestration_args("train"; extras=["--map", "goldrush", "--wall-timeout-seconds", "0"]))
 @test parse_options(orchestration_args("train"; extras=["--map", "goldrush"])).wall_timeout_seconds ==
       DEFAULT_WALL_TIMEOUT_SECONDS
 @test parse_options(orchestration_args("train"; extras=["--map", "goldrush",
  "--wall-timeout-seconds", "3"])).wall_timeout_seconds == 3
end

@testset "coordinator freezes training temperature without changing evaluation" begin
 mktempdir() do data_dir
  map = roster_map(data_dir, "temperature", ["computer", "computer"])
  train_arguments = orchestration_args(
   "train"; data_dir, matches=1, extras=["--map", map],
  )
  eval_arguments = orchestration_args(
   "evaluate"; data_dir, matches=1,
   extras=["--held-out-map", map, "--checkpoint", joinpath(data_dir, "frozen.jls")],
  )
  withenv("WAR1GUS_AI_TRAIN_TEMPERATURE" => nothing) do
   @test isnothing(parse_options(train_arguments).training_temperature)
  end
  withenv("WAR1GUS_AI_TRAIN_TEMPERATURE" => "20") do
   options = parse_options(train_arguments)
   @test options.training_temperature == 20.0f0
   match = only(build_schedule(options))
   withenv("WAR1GUS_AI_TRAIN_TEMPERATURE" => "3") do
    @test options.training_temperature == 20.0f0
    _, overrides, _ = build_match_command(options, match)
    @test overrides["WAR1GUS_AI_TRAIN_TEMPERATURE"] == "20.0"
   end
  end
  withenv("WAR1GUS_AI_TRAIN_TEMPERATURE" => "invalid") do
   @test_throws ArgumentError parse_options(train_arguments)
   evaluation = parse_options(eval_arguments)
   @test isnothing(evaluation.training_temperature)
   _, overrides, _ = build_match_command(evaluation, only(build_schedule(evaluation)))
   @test !haskey(overrides, "WAR1GUS_AI_TRAIN_TEMPERATURE")
  end
 end
end

@testset "schedules use each selected map's trainable computer roster" begin
 mktempdir() do data_dir
  duel = roster_map(data_dir, "duel", ["computer", "computer", "person"];
   ai_types=Dict(0 => "war1gus-ai", 1 => "war1gus-ai"))
  duel_crlf = roster_map(data_dir, "duel-crlf", ["computer", "computer", "person"];
   ai_types=Dict(0 => "war1gus-ai", 1 => "war1gus-ai"), line_ending="\r\n")
  four = roster_map(data_dir, "four", ["computer", "computer", "computer", "computer", "person"];
   ai_types=Dict(seat => "war1gus-ai" for seat in 0:3))
  mixed = roster_map(data_dir, "mixed", ["person", "computer", "person", "computer", "person"];
   ai_types=Dict(1 => "war1gus-ai", 3 => "war1gus-ai"))
  other_ai = roster_map(data_dir, "other-ai", ["computer", "computer", "person"];
   ai_types=Dict(0 => "wc1-land-attack", 1 => "war1gus-ai"))

  duel_options = parse_options(orchestration_args("train"; data_dir, matches=4,
   extras=["--map", duel]))
  duel_schedule = build_schedule(duel_options)
  @test sort([match.train_player for match in duel_schedule]) == [0, 0, 1, 1]
  @test all(match -> match.train_player in (0, 1), duel_schedule)
  crlf_options = parse_options(orchestration_args("train"; data_dir, matches=4,
   extras=["--map", duel_crlf]))
  @test sort([match.train_player for match in build_schedule(crlf_options)]) == [0, 0, 1, 1]

  four_options = parse_options(orchestration_args("train"; data_dir, matches=4,
   extras=["--map", four]))
  @test sort([match.train_player for match in build_schedule(four_options)]) == collect(0:3)

  train = parse_options(orchestration_args("train"; data_dir, matches=16,
   extras=["--map", duel, "--map", four, "--map", mixed, "--map", other_ai]))
  first_schedule = build_schedule(train)
  @test first_schedule == build_schedule(train)
  @test length(unique(match.seed for match in first_schedule)) == length(first_schedule)
  @test all(match -> 1 <= match.seed <= typemax(Int32), first_schedule)
  @test Set(match.map for match in first_schedule) == Set([duel, four, mixed, other_ai])
  @test Set(match.train_player for match in first_schedule if match.map == duel) == Set([0, 1])
  @test Set(match.train_player for match in first_schedule if match.map == four) == Set(0:3)
  @test Set(match.train_player for match in first_schedule if match.map == mixed) == Set([1, 3])
  @test all(match -> match.train_player == 1, (match for match in first_schedule if match.map == other_ai))
  @test length(unique(match.port for match in first_schedule)) == length(first_schedule)
  @test length(unique(match.match_id for match in first_schedule)) == length(first_schedule)

  evaluate = parse_options(orchestration_args("evaluate"; data_dir,
   extras=["--map", duel, "--held-out-map", mixed, "--held-out-map", other_ai,
    "--checkpoint", joinpath(tempdir(), "policy")]))
  evaluation_schedule = build_schedule(evaluate)
  @test evaluation_schedule == build_schedule(evaluate)
  @test all(match -> match.map in (mixed, other_ai), evaluation_schedule)
  @test all(match -> match.map == mixed ? match.train_player in (1, 3) :
                     match.train_player == 1, evaluation_schedule)
  @test all(match -> match.mode == "evaluate", evaluation_schedule)
  @test sort([m.train_player for m in evaluation_schedule if m.map == mixed]) == [1, 1, 3, 3]
  mixture = parse_options(orchestration_args("evaluate"; data_dir,
   extras=["--map", duel, "--held-out-map", mixed, "--held-out-map", other_ai,
    "--checkpoint", joinpath(tempdir(), "policy"), "--training-mixture"]))
  @test mixture.training_mixture
  @test !evaluate.training_mixture
  @test build_schedule(mixture) == evaluation_schedule

  no_computer = roster_map(data_dir, "spectators", ["person", "person"])
  unsupported = roster_map(data_dir, "unsupported", ["computer", "person"];
   ai_types=Dict(0 => "wc1-land-attack"))
  for map in (no_computer, unsupported)
   options = parse_options(orchestration_args("train"; data_dir, extras=["--map", map]))
   @test_throws ArgumentError build_schedule(options)
  end
  malformed = joinpath(data_dir, "maps", "dynamic.smp")
  write(malformed, "DefinePlayerTypes(compute_players())\n")
  write(replace(malformed, r"\.smp$" => ".sms"), "")
  options = parse_options(orchestration_args("train"; data_dir,
   extras=["--map", joinpath("maps", "dynamic.smp")]))
  @test_throws ArgumentError build_schedule(options)
 end
end

@testset "explicit TSV schedules preserve maps, seats, and child seeds" begin
 mktempdir() do root
  duel = roster_map(root, "duel", ["computer", "computer", "person"];
   ai_types=Dict(0 => "war1gus-ai", 1 => "war1gus-ai"))
  other = roster_map(root, "other", ["computer", "computer", "person"];
   ai_types=Dict(0 => "wc1-land-attack", 1 => "war1gus-ai"))
  schedule_path = joinpath(root, "schedule.tsv")
  header = "map\ttrain_player\tseed\n"
  rows = "$duel\t0\t902001\n$other\t1\t2147483647\n$duel\t1\t902003\n"
  write(schedule_path, header * rows)
  for mode in ("train", "evaluate")
   map_flag = mode == "train" ? "--map" : "--held-out-map"
   selection = [map_flag, duel, map_flag, other]
   mode == "evaluate" && append!(selection, ["--checkpoint", joinpath(root, "policy.jls")])
   options = parse_options(orchestration_args(mode; data_dir=root, matches=3,
    state_root=joinpath(root, "run"), extras=[selection; "--schedule"; schedule_path]))
   actual = build_schedule(options)
   @test [(match.map, match.train_player, match.seed) for match in actual] ==
         [(duel, 0, 902001), (other, 1, typemax(Int32)), (duel, 1, 902003)]
   @test [match.ordinal for match in actual] == 1:3
   @test all(match -> startswith(match.match_id, "$mode-"), actual)
   @test length(unique(match.port for match in actual)) == 3
   @test [(match.map, match.train_player, match.seed, match.match_id, match.port) for match in actual] ==
         [(match.map, match.train_player, match.seed, match.match_id, match.port)
          for match in build_schedule(options)]
   alternate_checkpoint = merge(options, (; checkpoint=joinpath(root, "another-policy.jls"), seed=9876))
   @test [(match.map, match.train_player, match.seed, match.match_id, match.port) for match in actual] ==
         [(match.map, match.train_player, match.seed, match.match_id, match.port)
          for match in build_schedule(alternate_checkpoint)]
   for invalid in (
    "map\tseat\tseed\n" * rows,
    header * "$duel\t0\t902001\n",
    header * rows * "$duel\t0\t2\n",
    header * "$duel\t0\t902001\n$other\t0\t902002\n$duel\t1\t902003\n",
    header * "$duel\t0\t902001\nmaps/missing.smp\t1\t902002\n$duel\t1\t902003\n",
    header * "$duel\t0\t902001\n$other\t1\t902001\n$duel\t1\t902003\n",
    header * "$duel\t0\t0\n$other\t1\t902002\n$duel\t1\t902003\n",
    header * "$duel\t0\t2147483648\n$other\t1\t902002\n$duel\t1\t902003\n",
    header * "$duel\t-1\t902001\n$other\t1\t902002\n$duel\t1\t902003\n",
    header * "$duel\t0\t902001\textra\n$other\t1\t902002\n$duel\t1\t902003\n",
    header * "$duel\t0\t902001\n\n$duel\t1\t902003\n",
   )
    write(schedule_path, invalid)
    @test_throws ArgumentError build_schedule(options)
   end
   write(schedule_path, header * rows)
   rm(schedule_path)
   @test_throws ArgumentError build_schedule(options)
   write(schedule_path, header * rows)
  end
 end
end

@testset "repository observer maps never schedule their observer" begin
 source_dir = normpath(joinpath(@__DIR__, "..", "..", "..", ".."))
 duel = joinpath("maps", "Forest1AI-Observer(3).smp")
 source_options = parse_options(orchestration_args("train"; data_dir=source_dir, matches=4,
  extras=["--map", duel]))
 @test sort([match.train_player for match in build_schedule(source_options)]) == [0, 0, 1, 1]

 for name in ("Forest1AI-Observer(5).smp", "Forest1AI-2x-Max-Observer(5).smp",
  "GoldRushAI-Max-Observer(5).smp", "4-middle-ground-AI-Observer(5).smp")
  map = joinpath("maps", name)
  options = parse_options(orchestration_args("train"; data_dir=source_dir, matches=4,
   extras=["--map", map]))
  @test sort([match.train_player for match in build_schedule(options)]) == collect(0:3)
 end
end

@testset "evaluation aggregate reports outcomes and zero-safe efficiencies" begin
 metrics = aggregate_evaluation([
  Dict("map" => "ice", "outcome" => "win", "cycles" => 100, "units" => 4, "buildings" => 1, "total_units" => 70, "total_buildings" => 20, "produced_units" => 4, "completed_buildings" => 2, "lost_units" => 1, "lost_buildings" => 1, "kills" => 6, "razings" => 2, "gold" => 500, "wood" => 200),
  Dict("map" => "ice", "outcome" => "loss", "cycles" => 200, "units" => 2, "buildings" => 3, "total_units" => 40, "total_buildings" => 60, "produced_units" => 3, "completed_buildings" => 1, "lost_units" => 2, "lost_buildings" => 1, "kills" => 1, "razings" => 3, "gold" => 300, "wood" => 400),
  Dict("map" => "island", "outcome" => "timeout", "cycles" => 300, "produced_units" => 0, "completed_buildings" => 0, "lost_units" => 0, "lost_buildings" => 0),
 ])
 @test metrics["matches"] == 3
 @test (metrics["wins"], metrics["losses"], metrics["draws"], metrics["timeouts"]) == (1, 1, 0, 1)
 @test metrics["win_rate"] == 1 / 3
 @test metrics["mean_cycles"] == 200.0
 @test metrics["mean_elimination_time"] == 100.0
 @test metrics["destroyed_assets"] == 12.0
 @test metrics["own_losses"] == 5.0
 @test !haskey(metrics, "own_loss_proxy")
 @test metrics["total_production"] == 10.0
 @test metrics["asset_efficiency"] == 12 / 5
 @test metrics["combat_efficiency"] == 7 / 5
 @test (metrics["total_gold"], metrics["total_wood"]) == (800.0, 600.0)
 @test metrics["per_map"]["ice"]["wins"] == 1
 @test aggregate_evaluation(Dict{String,Any}[])["combat_efficiency"] == 0.0
end

@testset "rollout terminal records are complete and unique" begin
 match = (; match_id="evaluate-000001", map="held-out", mode="evaluate", train_player=2, seed=31)
 terminal_line = json_line(
  "rollout_terminal";
  match_id=match.match_id,
  map=match.map,
  mode=match.mode,
  trainable_player=match.train_player,
  seed=match.seed,
  cycles=100,
  kills=3,
  razings=1,
  gold=500,
  wood=200,
  units=4,
  buildings=2,
  total_units=7,
  total_buildings=3,
  produced_units=3,
  completed_buildings=1,
  lost_units=2,
  lost_buildings=0,
  outcome="win",
 )
 large_diagnostic_line = json_line("training_sample"; payload=repeat("diagnostic", 10_000))
 fatal_line = json_line("error"; error="incompatible checkpoint")
 incomplete_line = json_line(
  "rollout_terminal";
  match_id=match.match_id,
  map=match.map,
  mode=match.mode,
  trainable_player=match.train_player,
  seed=match.seed,
  cycles=100,
  kills=3,
  razings=1,
  gold=500,
  wood=200,
  units=4,
  buildings=2,
  total_units=7,
  outcome="win",
 )
 write_log = function (path, lines)
  open(path, "w") do io
   for line in lines
    println(io, line)
   end
  end
 end
 mktempdir() do root
  paths = (; child_log=joinpath(root, "launcher.log"), ai_log=joinpath(root, "ai.jsonl"))
  write_log(paths.child_log, ["engine noise", large_diagnostic_line, terminal_line])
  write_log(paths.ai_log, [large_diagnostic_line, terminal_line])
  events = collect_result_events(paths)
  @test [event["type"] for event in events] == ["rollout_terminal"]
  @test require_rollout_terminal(events, match)["outcome"] == "win"
  for field in ("produced_units", "completed_buildings", "lost_units", "lost_buildings")
   without_field = copy(only(events))
   delete!(without_field, field)
   @test_throws ArgumentError require_rollout_terminal([without_field], match)
  end
  @test_throws ArgumentError require_rollout_terminal(Dict{String,Any}[], match)

  write_log(paths.ai_log, [large_diagnostic_line, terminal_line, fatal_line])
  retained = collect_result_events(paths)
  @test [event["type"] for event in retained] == ["rollout_terminal", "error"]
  @test_throws ArgumentError require_rollout_terminal(retained, match)

  write_log(paths.ai_log, String[])
  write_log(paths.child_log, [terminal_line, terminal_line])
  @test_throws ArgumentError require_rollout_terminal(collect_result_events(paths), match)

  write_log(paths.child_log, [terminal_line])
  rm(paths.ai_log)
  options = parse_options(orchestration_args("evaluate"; data_dir=root,
   extras=["--held-out-map", match.map, "--checkpoint", "policy"]))
  @test_throws ArgumentError require_match_result(options, match, paths, collect_result_events(paths),
   nothing, nothing, 0.0, 1.0)

  write_log(paths.child_log, [incomplete_line])
  @test_throws ArgumentError require_rollout_terminal(collect_result_events(paths), match)
 end
end

@testset "match receipts require actual decisions, completed updates and a persisted checkpoint" begin
 mktempdir() do root
  map = roster_map(root, "duel", ["computer", "computer"])
  checkpoint = joinpath(root, "policy.jls")
  options = parse_options(orchestration_args("train"; data_dir=root, matches=1,
   extras=["--map", map, "--checkpoint", checkpoint]))
  match = only(build_schedule(options))
  player = match.train_player
  paths = (; child_log=joinpath(root, "launcher.log"), ai_log=joinpath(root, "ai.jsonl"))
  terminal = json_line("rollout_terminal"; match_id=match.match_id, mode=match.mode,
   map=rollout_map_path(options, map), trainable_player=player, seed=match.seed, cycles=options.timeout_cycles,
   outcome="timeout", kills=0, razings=0, gold=0, wood=0, units=1, buildings=1, total_units=1,
   total_buildings=1, produced_units=0, completed_buildings=0, lost_units=0, lost_buildings=0)
  function engine_result(headless, frames; cycles=options.timeout_cycles)
   simulation = json_line("simulation_end"; headless, frames, cycles, elapsed_ms=1500, sync_hash=82, sync_seed=29)
   write(paths.child_log, terminal, "\n", simulation, "\n")
  end
  engine_result(false, 100)
  config = json_line("league_configuration"; mode="league", train_player=player, seed=match.seed,
   checkpoint, checkpoint_loaded=true, update_count=7, snapshot_override=nothing, read_only=false,
   action_selection=action_selection(options), training_temperature=options.training_temperature)
  start = json_line("server_start"; port=match.port, timestamp=20.5)
  assignment = json_line("league_assignment"; player, trainable=true)
  episode = json_line("episode_finalized"; player, decisions=130, sequence=130, trained=true,
   game_cycle=options.timeout_cycles, collected_steps=128, discarded_steps=2, terminal_collected=false)
  update = json_line("ppo_update"; update_count=8, steps=128, duration_ms=8.5)
  saved = json_line("checkpoint_saved"; checkpoint, update_count=8)
  stop = json_line("server_stop")
  write(checkpoint, "initial")
  before = checkpoint_digest(checkpoint)
  function result(receipts)
   write(paths.ai_log, join(receipts, '\n'))
   return last(require_match_result(options, match, paths, collect_result_events(paths),
    before, nothing, 20.0, 2.0))
  end
  receipts = [config, start, assignment, episode, update, saved, stop]
  @test_throws ArgumentError result(receipts) # Unchanged file despite a claimed save.
  write(checkpoint, "updated")
  metrics = result(receipts)
  @test (metrics.updates_before, metrics.updates_after) == (7, 8)
  @test (metrics.decisions_per_second, metrics.collected_steps_per_second) == (65, 64)
  @test metrics.discarded_fraction == 2 / 130
  @test !metrics.terminal_collected
  @test metrics.startup_seconds == 0.5
  @test !metrics.headless && metrics.frames == 100
  options = merge(options, (; headless=true))
  @test_throws ArgumentError result(receipts) # Silently ignored -H.
  engine_result(true, 1)
  @test_throws ArgumentError result(receipts)
  engine_result(true, 0; cycles=1)
  @test_throws ArgumentError result(receipts)
  engine_result(true, 0)
  simulation = result(receipts)
  @test simulation.headless && simulation.frames == 0
  @test (simulation.sync_hash, simulation.sync_seed) == (82, 29)
  for absent in (config, assignment, episode, update, saved, stop)
   @test_throws ArgumentError result(filter(!=(absent), receipts))
  end
  for bad in ("client_error", "ppo_update_failed", "logger_error")
   @test_throws ArgumentError result([receipts[1:end-1]; json_line(bad); stop])
  end
  for (original, invalid) in (
   (config, replace(config, "\"read_only\":false" => "\"read_only\":true")),
   (episode, replace(episode, "\"decisions\":130" => "\"decisions\":0", "\"sequence\":130" => "\"sequence\":0")),
   (episode, replace(episode, "\"game_cycle\":12000" => "\"game_cycle\":0")),
   (update, replace(update, "\"steps\":128" => "\"steps\":129")),
   (saved, replace(saved, "\"update_count\":8" => "\"update_count\":7")),
  )
   @test_throws ArgumentError result(replace(receipts, original => invalid))
  end
 end
end

@testset "coordinator sync uses a private runtime and leaves the installation alone" begin
 mktempdir() do root
  template = joinpath(root, "template")
  installed = joinpath(template, "scripts", "ai.lua")
  bundle = joinpath(template, "scripts", "ai", "war1gus")
  mkpath(bundle)
  write(joinpath(template, "war1data"), "extracted")
  write(installed, "installed AI")
  write(joinpath(template, "scripts", "wc1-config.lua"), "generated")
  write(joinpath(bundle, "checkpoint.jls"), "private")
  runtime = overlay_runtime(template, mkpath(joinpath(root, "stratagus")))
  @test read(installed, String) == "installed AI"
  @test read(joinpath(runtime, "scripts", "ai.lua")) == read(joinpath(ROOT, "scripts", "ai.lua"))
  @test read(joinpath(runtime, "scripts", "wc1-config.lua"), String) == "generated"
  @test !ispath(joinpath(runtime, "scripts", "ai", "war1gus"))
 end
end

@testset "child environment preserves runtime variables without loader overrides" begin
 withenv(
  "LD_LIBRARY_PATH" => "/nix/store/incompatible",
  "LD_PRELOAD" => "/nix/store/incompatible.so",
  "WAR1GUS_ORCHESTRATOR_TEST_KEEP" => "kept",
 ) do
  child = child_environment(Dict("WAR1GUS_ORCHESTRATOR_TEST_OVERRIDE" => "set"))
  @test !haskey(child, "LD_LIBRARY_PATH")
  @test !haskey(child, "LD_PRELOAD")
  @test child["WAR1GUS_ORCHESTRATOR_TEST_KEEP"] == "kept"
  @test child["WAR1GUS_ORCHESTRATOR_TEST_OVERRIDE"] == "set"
 end
end

@testset "match commands isolate state and preserve train versus evaluation contracts" begin
 mktempdir() do data_dir
  checkpoint = joinpath(data_dir, "checkpoints", "checkpoint")
  snapshot = joinpath(data_dir, "snapshot")
  frozen_policy = joinpath(data_dir, "frozen-policy")
  frozen_snapshot = joinpath(data_dir, "frozen-snapshot")
  absolute_map = joinpath(data_dir, "already-absolute.smp")
  map = roster_map(data_dir, "goldrush", ["computer", "computer", "person"];
   ai_types=Dict(0 => "war1gus-ai", 1 => "war1gus-ai"))
  held_out = roster_map(data_dir, "ice", ["computer", "computer", "person"];
   ai_types=Dict(0 => "war1gus-ai", 1 => "war1gus-ai"))
  train = parse_options(orchestration_args("train"; data_dir, extras=["--map", map, "--checkpoint", checkpoint, "--league-snapshot", snapshot, "--reset"]))
  @test train.workers == 1
  schedule = build_schedule(train)
  first_command, first_environment, first_paths = build_match_command(train, schedule[1])
  next_command, next_environment, next_paths = build_match_command(train, schedule[2])
  @test first_command.exec[1] == train.launcher
  @test "--league-train" in first_command.exec
  @test !in("--reset-train", first_command.exec)
  @test "-b" in first_command.exec
  @test "--league-train" in next_command.exec
  @test !in("--reset-train", next_command.exec)
  @test "-b" in next_command.exec
  data_index = findfirst(==("-d"), first_command.exec)
  config_index = findfirst(==("-c"), first_command.exec)
  @test first_command.exec[data_index+1] == train.data_dir
  @test first_command.exec[config_index+1] == train.rollout_config
  @test first_environment["WAR1GUS_ROLLOUT_MAP"] == abspath(joinpath(train.data_dir, schedule[1].map))
  @test rollout_map_path(train, absolute_map) == absolute_map
  @test Set(["WAR1GUS_ROLLOUT_MAP", "WAR1GUS_ROLLOUT_SEED", "WAR1GUS_ROLLOUT_TRAIN_PLAYER",
   "WAR1GUS_ROLLOUT_TIMEOUT_CYCLES", "WAR1GUS_ROLLOUT_MATCH_ID", "WAR1GUS_ROLLOUT_MODE",
   "WAR1GUS_AI_TRAIN_PLAYER", "WAR1GUS_AI_SEED", "WAR1GUS_AI_BINARY", "WAR1GUS_AI_CHECKPOINT",
   "WAR1GUS_AI_LEAGUE_DIR", "WAR1GUS_AI_SNAPSHOT", "WAR1GUS_AI_LOG_PATH", "XDG_STATE_HOME",
   "STRATAGUS_UNBUFFERED_STDIO", "WAR1GUS_AI_PORT"]) ⊆
        Set(keys(first_environment))
  @test first_environment["WAR1GUS_AI_SEED"] == string(schedule[1].seed)
  @test first_environment["XDG_CONFIG_HOME"] != next_environment["XDG_CONFIG_HOME"]
  withenv("WAR1GUS_AI_BINARY" => nothing) do
   local_launcher = merge(train, (; launcher=joinpath(data_dir, "war1gus")))
   @test ai_binary_path(local_launcher) == joinpath(dirname(train.rollout_config), "result", "bin", "War1gusAI")
   packaged = joinpath(data_dir, "War1gusAI")
   symlink(first(Base.julia_cmd().exec), packaged)
   @test ai_binary_path(local_launcher) == packaged
  end
  withenv("WAR1GUS_AI_READ_ONLY" => "1", "WAR1GUS_AI_COLLECT_DEMONSTRATIONS" => "1") do
   child = child_environment(first_environment)
   @test child["WAR1GUS_AI_READ_ONLY"] == "0"
   @test child["WAR1GUS_AI_COLLECT_DEMONSTRATIONS"] == "0"
  end
  withenv("WAR1GUS_AI_BINARY" => joinpath(data_dir, "custom-ai")) do
   _, overrides, _ = build_match_command(train, schedule[1])
   @test overrides["WAR1GUS_AI_BINARY"] == joinpath(data_dir, "custom-ai")
  end
  @test first_environment["WAR1GUS_AI_CHECKPOINT"] == checkpoint
  @test first_environment["WAR1GUS_AI_LEAGUE_DIR"] == joinpath(dirname(checkpoint), "league")
  @test first_environment["WAR1GUS_AI_SNAPSHOT"] == snapshot
  @test first_environment["WAR1GUS_AI_LEAGUE_DIR"] == next_environment["WAR1GUS_AI_LEAGUE_DIR"]
  @test first_environment["WAR1GUS_AI_CHECKPOINT"] == next_environment["WAR1GUS_AI_CHECKPOINT"]
  @test first_environment["WAR1GUS_AI_SNAPSHOT"] == next_environment["WAR1GUS_AI_SNAPSHOT"]
  @test first_environment["XDG_STATE_HOME"] != next_environment["XDG_STATE_HOME"]
  @test first_environment["WAR1GUS_AI_LOG_PATH"] != next_environment["WAR1GUS_AI_LOG_PATH"]
  @test first_environment["WAR1GUS_AI_PORT"] != next_environment["WAR1GUS_AI_PORT"]
  @test first_environment["STRATAGUS_UNBUFFERED_STDIO"] == "1"
  @test first_paths.root != next_paths.root

  default_train = parse_options(orchestration_args("train"; data_dir, extras=["--map", map]))
  default_schedule = build_schedule(default_train)
  _, default_first_environment, _ = build_match_command(default_train, default_schedule[1])
  _, default_next_environment, _ = build_match_command(default_train, default_schedule[2])
  shared_checkpoint = default_first_environment["WAR1GUS_AI_CHECKPOINT"]
  @test !isempty(shared_checkpoint)
  @test shared_checkpoint == joinpath(default_train.state_root, "checkpoint.jls")
  @test shared_checkpoint == default_next_environment["WAR1GUS_AI_CHECKPOINT"]
  @test default_first_environment["WAR1GUS_AI_LEAGUE_DIR"] == joinpath(dirname(shared_checkpoint), "league")

  evaluate = parse_options(orchestration_args("evaluate"; data_dir, extras=["--held-out-map", held_out, "--checkpoint", frozen_policy, "--league-snapshot", frozen_snapshot]))
  evaluation_command, evaluation_environment, _ = build_match_command(evaluate, first(build_schedule(evaluate)))
  @test "--league-evaluate" in evaluation_command.exec
  @test !in("--league-train", evaluation_command.exec)
  @test !in("--reset-train", evaluation_command.exec)
  @test "-b" in evaluation_command.exec
  @test evaluation_environment["WAR1GUS_AI_READ_ONLY"] == "1"
  @test !evaluate.training_mixture
  @test evaluation_environment["WAR1GUS_AI_EVAL_TRAINING_MIXTURE"] == "0"
  @test first_environment["WAR1GUS_AI_EVAL_TRAINING_MIXTURE"] == "0"
  mixture = parse_options(orchestration_args("evaluate"; data_dir, extras=["--held-out-map", held_out,
   "--checkpoint", frozen_policy, "--league-snapshot", frozen_snapshot, "--training-mixture"]))
  @test build_schedule(mixture) == build_schedule(evaluate)
  mixture_command, mixture_environment, _ = build_match_command(mixture, first(build_schedule(mixture)))
  @test mixture_command.exec == evaluation_command.exec
  @test mixture_environment["WAR1GUS_AI_READ_ONLY"] == "1"
  @test mixture_environment["WAR1GUS_AI_EVAL_TRAINING_MIXTURE"] == "1"
  @test mixture_environment["WAR1GUS_AI_CHECKPOINT"] == evaluation_environment["WAR1GUS_AI_CHECKPOINT"]
  @test mixture_environment["WAR1GUS_AI_SNAPSHOT"] == evaluation_environment["WAR1GUS_AI_SNAPSHOT"]
  withenv("WAR1GUS_AI_EVAL_TRAINING_MIXTURE" => "1") do
   @test child_environment(first_environment)["WAR1GUS_AI_EVAL_TRAINING_MIXTURE"] == "0"
   @test child_environment(evaluation_environment)["WAR1GUS_AI_EVAL_TRAINING_MIXTURE"] == "0"
   @test child_environment(mixture_environment)["WAR1GUS_AI_EVAL_TRAINING_MIXTURE"] == "1"
  end
  @test evaluation_environment["WAR1GUS_AI_CHECKPOINT"] == frozen_policy
  @test evaluation_environment["WAR1GUS_AI_SNAPSHOT"] == frozen_snapshot
  @test evaluation_environment["WAR1GUS_AI_LEAGUE_DIR"] == joinpath(dirname(frozen_policy), "league")
  withenv("WAR1GUS_ROLLOUT_FAST_FORWARD" => "1") do
   @test child_environment(default_first_environment)["WAR1GUS_ROLLOUT_FAST_FORWARD"] == "0"
   @test child_environment(evaluation_environment)["WAR1GUS_ROLLOUT_FAST_FORWARD"] == "0"
   for (mode, selection) in (("train", ["--map", map]), ("evaluate", ["--held-out-map", held_out, "--checkpoint", frozen_policy]))
    options = parse_options(orchestration_args(mode; data_dir, extras=[selection; "--fast-forward"]))
    command, overrides, _ = build_match_command(options, first(build_schedule(options)))
    @test child_environment(overrides)["WAR1GUS_ROLLOUT_FAST_FORWARD"] == "1"
    @test !("-H" in command.exec)
    headless = parse_options(orchestration_args(mode; data_dir, extras=[selection; "--headless"]))
    @test build_schedule(headless) == build_schedule(options)
    command, overrides, _ = build_match_command(headless, first(build_schedule(headless)))
    @test "-H" in command.exec
    @test child_environment(overrides)["WAR1GUS_ROLLOUT_FAST_FORWARD"] == "0"
   end
  end
 end
end

@testset "reset removes only explicit training artifacts" begin
 mktempdir() do directory
  checkpoint = joinpath(directory, "configured", "policy.jls")
  league = joinpath(dirname(checkpoint), "league")
  retained_log = joinpath(directory, "matches", "preserved.jsonl")
  mkpath(league)
  mkpath(dirname(retained_log))
  write(checkpoint, "checkpoint")
  write(joinpath(league, "snapshot.jls"), "snapshot")
  write(retained_log, "log")

  train = parse_options(orchestration_args("train"; extras=["--map", "goldrush", "--checkpoint", checkpoint, "--reset"]))
  reset_training_state!(train)
  @test !ispath(checkpoint)
  @test !ispath(league)
  @test ispath(retained_log)
 end
end

@testset "host non-ephemeral ports support 1000 matches without changing seed or seat order" begin
 low, high = linux_ephemeral_port_range()
 mktempdir() do root
  map = roster_map(root, "port-schedule", ["computer", "computer", "person"])
  options = parse_options(orchestration_args("train"; data_dir=root, matches=1000,
   state_root=joinpath(root, "run-a"), extras=["--map", map]))
  schedule = build_schedule(options)
  @test length(unique(match.port for match in schedule)) == 1000
  @test all(match -> 1024 <= match.port <= 65535 && !(low <= match.port <= high), schedule)
  other = build_schedule(merge(options, (; state_root=joinpath(root, "run-b"))))
  @test [(match.match_id, match.map, match.seed, match.train_player) for match in schedule] ==
        [(match.match_id, match.map, match.seed, match.train_player) for match in other]
  @test length(match_port_schedule(20_000, root, 32768, 60999)) == 20_000
  @test_throws ArgumentError match_port_schedule(1000, root, 1024, 65_000)
 end
end

@testset "stalled launcher and child are killed, reaped, and recorded" begin
 mktempdir() do root
  map = roster_map(root, "stalled", ["computer", "person"])
  launcher = joinpath(root, "launcher.sh")
  launcher_pid = joinpath(root, "launcher.pid")
  child_pid = joinpath(root, "child.pid")
  write(launcher, "#!/bin/sh\n" *
                  "echo \$\$ > \"\$LAUNCHER_PID_FILE\"\n" *
                  "sleep 600 &\n" *
                  "echo \$! > \"\$CHILD_PID_FILE\"\n" *
                  "wait\n")
  chmod(launcher, 0o755)
  options = parse_options(orchestration_args("train"; data_dir=root, matches=1,
   launcher, state_root=joinpath(root, "state"),
   extras=["--map", map, "--wall-timeout-seconds", "3"]))
  match = only(build_schedule(options))
  output = IOBuffer()
  withenv("LAUNCHER_PID_FILE" => launcher_pid, "CHILD_PID_FILE" => child_pid) do
   @test_throws ErrorException run_one_match(options, match, output, ReentrantLock())
  end
  @test isfile(launcher_pid) && isfile(child_pid)
  events = [child_json_object(line) for line in split(String(take!(output)), '\n') if !isempty(line)]
  @test [event["type"] for event in events] == ["match_start", "child_timeout"]
  @test events[2]["timeout_seconds"] == 3
  @test isfile(match_paths(options, match).child_log)
  for pid_path in (launcher_pid, child_pid)
   pid = parse(Int, strip(read(pid_path, String)))
   stat = "/proc/$pid/stat"
   # A briefly unreaped orphan can be a zombie; it must not remain runnable.
   @test timedwait(() -> !isfile(stat) || split(read(stat, String))[3] == "Z", 3; pollint=0.05) == :ok
  end
 end
end

@testset "occupied AI port fails before launch and leaves existing output untouched" begin
 mktempdir() do root
  map = roster_map(root, "occupied", ["computer", "person"])
  launcher = joinpath(root, "launcher.sh")
  marker = joinpath(root, "started")
  write(launcher, "#!/bin/sh\nprintf started > \"\$LAUNCH_MARKER\"\n")
  chmod(launcher, 0o755)
  options = parse_options(orchestration_args("train"; data_dir=root, matches=1,
   launcher, state_root=joinpath(root, "state"), output=joinpath(root, "existing.jsonl"),
   extras=["--map", map]))
  match = only(build_schedule(options))
  occupied = listen(ip"0.0.0.0", match.port)
  output = IOBuffer()
  try
   withenv("LAUNCH_MARKER" => marker) do
    @test_throws ErrorException run_one_match(options, match, output, ReentrantLock())
   end
  finally
   close(occupied)
  end
  @test !isfile(marker)
  events = [child_json_object(line) for line in split(String(take!(output)), '\n') if !isempty(line)]
  @test [event["type"] for event in events] == ["match_start", "child_failure"]
  @test occursin("AI port $(match.port) is unavailable", events[2]["error"])
  previous_log = read(match_paths(options, match).child_log, String)
  @test_throws Exception run_one_match(options, match, IOBuffer(), ReentrantLock())
  @test read(match_paths(options, match).child_log, String) == previous_log

  write(options.output, "preserved\n")
  @test main(orchestration_args("train"; data_dir=root, matches=1,
   launcher, state_root=joinpath(root, "state"), output=options.output,
   extras=["--map", map])) == 1
  @test read(options.output, String) == "preserved\n"
 end
end
