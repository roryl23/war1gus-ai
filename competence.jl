#!/usr/bin/env julia
# Train privately, then run identical unseen matches with both frozen policies.
module Competence
include("curriculum.jl")
module Rollouts
include("orchestrate.jl")
end
import .Curriculum as C
using .Curriculum: obj, write_json, checkpoint_digest, require_option
if abspath(PROGRAM_FILE) == (@__FILE__) && !isempty(ARGS) && first(ARGS) in ("train", "refine", "replay", "refit")
 import War1gusAI
end

const USAGE = """
Usage: julia --project=. competence.jl train DATA ENGINE AI_BINARY BASELINE NEW_DIR
       julia --project=. competence.jl refine DATA ENGINE AI_BINARY BASELINE NEW_DIR TRAIN_DIR
       julia --project=. competence.jl replay TRAIN_DIR REFINED_DIR NEW_DIR
       julia --project=. competence.jl refit BASELINE REPLAY_DIR NEW_DIR
       julia --project=. competence.jl develop DATA ENGINE AI_BINARY CANDIDATE NEW_DIR
       julia --project=. competence.jl evaluate DATA ENGINE AI_BINARY BASELINE NEW_DIR CANDIDATE LAUNCHER [CYCLES]
Paths are explicit; no run writes to or automatically promotes a source checkpoint.
"""
const OBSERVER = "maps/4-middle-ground-AI-Observer(5).smp"
const SKILLS = ("gather", "workers", "construction", "military", "attack")

const STANDARD = (size=64, workers=3, roads=1)
const OPENINGS = (standard=STANDARD, roadless=(size=128, workers=5, roads=0))
game_name(race, seat, seed, opponent, rest...) = "$race-$seat-$seed-$opponent"

function play(paths, mode, group, checkpoint, race, seat, seed, opponent, cycles, prefix=0, opening=STANDARD)
 name = game_name(race, seat, seed, opponent)
 dir = joinpath(paths.root, group, name)
 a = C.parse_options([mode, "--scenario", "match", "--runtime", paths.data, "--engine", paths.engine,
                      "--binary", paths.binary, "--output", dir, "--checkpoint", checkpoint,
                      "--race", race, "--seat", string(seat), "--seed", string(seed),
                      "--opponent-ai", opponent, "--cycles", string(cycles), "--prefix-cycles", string(prefix),
                      "--size", string(opening.size), "--starting-workers", string(opening.workers),
                      "--starting-roads", string(opening.roads)])
 result = C.run_scenario(a, C.scenario_inputs(a)...; runtime=paths.runtime)
 summary = obj(; race, seat, seed, opponent, opening, directory=relpath(dir, paths.root),
               checkpoint_sha256=result["model_identity"]["checkpoint_sha256"])
 if mode == "collect"
  summary["prefix_cycles"] = prefix
  summary["promoted_records"] = result["promoted_records"]
 else
  summary["progress"] = result["progress"]
  play = result["match_play"]
  stats = only(s for s in play["end_stats"] if s["player"] == seat)
  summary["combat"] = obj(frontline_spawns=play["frontline_spawns"],
                          kills=stats["kills"], razings=stats["razings"])
 end
 println(group, " ", C.json_value(summary))
 return summary
end

# Rotate seats across cohorts so starting position is not a reliable proxy
# for the player's seat.
function collect_round(paths, group, checkpoint, cases)
 rows = asyncmap(cases; ntasks=4) do case
  play(paths, "collect", group, checkpoint, case...)
 end
 sort!(rows; by=row -> row["directory"])
 write_json(joinpath(paths.root, group, "sources.json.zst"), rows)
 return [joinpath(paths.root, row["directory"], C.COMPACT_CORPUS) for row in rows]
end

function fit(paths, sources, name, epochs, rate, seed; normalize=true, wait_stride=1, final_rate=rate)
 target = joinpath(paths.root, "$name.jls")
 result = War1gusAI.fit_demonstrations!(sources, paths.base, target; epochs, seed, batch_size=64,
                                        learning_rate=rate, final_learning_rate=final_rate,
                                        normalize_inputs=normalize, wait_stride)
 write_json(joinpath(paths.root, "$name.json.zst"), obj(; source_sha256=checkpoint_digest(paths.base),
            checkpoint_sha256=checkpoint_digest(target), seed, epochs, learning_rate=rate,
            final_learning_rate=final_rate, wait_stride,
            normalize_inputs=normalize, sources=relpath.(sources, paths.root), fit=result))
 return target
end

race(i) = iseven(i ÷ 4) ? "human" : "orc"
opponent(i) = iseven(i + i ÷ 4) ? "passive" : "classic"

function initial_rounds()
 handoff = (40, 340, 800, 1550, 1050, 780, 275, 45)
 return (
  teacher=[(race(i), i % 4, 6712+i, iseven(i+i÷4) ? "classic" : "passive", 9400) for i in 0:7],
  recovery=[(i < 2 ? "human" : "orc", i, 6824+i, iseven(i) ? "classic" : "passive", 7600, 3200) for i in 0:3],
  openings=[(race(i), mod(i+1+i÷8, 4), 6960+i, opponent(i), 4600, i < 8 ? 0 : handoff[i-7]) for i in 0:15],
  diverse=[(race(i), mod(i+i÷8, 4), 7400+i, opponent(i), 3560) for i in 0:31])
end

function train(paths)
 cases = initial_rounds()
 teacher = collect_round(paths, "teacher", paths.base, cases.teacher)
 first = fit(paths, teacher, "first", 14, 0.003f0, 6881; normalize=false)
 recovery = collect_round(paths, "recovery", first, cases.recovery)
 openings = collect_round(paths, "openings", first, cases.openings)
 diverse = collect_round(paths, "diverse", paths.base, cases.diverse)
 # Refit from the PPO baseline: the first policy generates recovery states,
 # not the initialization or labels of the final model.
 return fit(paths, [teacher; recovery; openings; diverse], "candidate", 11, 0.001f0, 7691)
end

# Only replay scheduled training games, never a recursive glob that could
# pick up evaluation, development or unrelated demonstrations.
function replay_sources(root, rounds=initial_rounds())
 sources = String[]
 for (group, cases) in pairs(rounds)
  for name in sort!([game_name(case...) for case in cases])
   path = joinpath(root, String(group), name, "demonstrations.jsonl")
   source = isfile(path * ".zst") ? path * ".zst" : path
   require_option(isfile(source), "missing training game: $source")
   push!(sources, source)
  end
 end
 return sources
end

function transfer_rounds()
 # Vary one opening constraint at a time, then allow enough play for a
 # second production line. No held-out map or saved evaluation state is used.
 cases = Tuple[]
 for (rotation, (seed, size, workers, cycles)) in enumerate(((9064, 128, 5, 5600),
      (10268, 64, 5, 5600), (12320, 128, 3, 5600), (12424, 128, 5, 8700)))
  for i in 0:7
   push!(cases, (race(i), mod(i+rotation, 4), seed+i, opponent(i+rotation), cycles, 0,
                 (; size, workers, roads=0)))
  end
 end
 pressure = [(race(i), mod(i+1, 4), 17880+i, "classic", 15000, 0, STANDARD) for i in 0:7]
 return (; transfer=cases, pressure)
end

function refine(paths, prior)
 sources = replay_sources(prior)
 previous = realpath(joinpath(prior, "candidate.jls"))
 for (name, cases) in pairs(transfer_rounds())
  append!(sources, collect_round(paths, String(name), previous, cases))
 end
 return joint_fit(paths, sources)
end

# Fit all openings jointly from the original PPO checkpoint, rather than
# continuing to adapt a policy specialized to the three-worker start.
function joint_fit(paths, sources)
 rate = 0.0015f0
 return fit(paths, sources, "candidate", 16, rate, 7691; wait_stride=3, final_rate=rate/10f0)
end

const REPLAY = "training.w1replay.zst"

function replay(prior, refined, root)
 sources = [replay_sources(prior); replay_sources(refined, transfer_rounds())]
 mkdir(root)
 cache = joinpath(root, REPLAY)
 stats = War1gusAI.write_replay(sources, cache)
 manifest = obj(; stats..., sha256=checkpoint_digest(cache),
                sources=[obj(path=relpath(path, root), sha256=checkpoint_digest(path)) for path in sources])
 write_json(joinpath(root, "replay.json.zst"), manifest)
 return stats
end

function refit(base, dataset, root)
 cache = joinpath(dataset, REPLAY)
 manifest = C.read_json(joinpath(dataset, "replay.json.zst"))
 require_option(checkpoint_digest(cache) == manifest["sha256"], "training replay digest mismatch")
 return joint_fit((base=realpath(base), root=mkdir(root)), [cache])
end

function tournament(paths, launcher, name, checkpoint, snapshot, cycles)
 root = joinpath(paths.root, name)
 log = joinpath(root, "evaluate.jsonl")
 options = Rollouts.parse_options(["evaluate", "--headless", "--launcher", launcher, "--data-dir", paths.data,
   "--rollout-config", joinpath(C.PACKAGE, "rollout.lua"), "--state-root", root, "--output", log,
   "--held-out-map", OBSERVER, "--workers", "4", "--matches", "4", "--timeout-cycles", string(cycles),
   "--seed", "9040", "--checkpoint", checkpoint, "--league-snapshot", snapshot])
 withenv("WAR1GUS_AI_BINARY" => paths.binary) do
  Rollouts.run_orchestration(merge(options, (; compact=true)); runtime=paths.runtime)
 end
 return C.pack_log(log)
end

# Pair the two starts on each seed, seat and opponent. Both policies face
# exactly these fixtures; development and collection use different layouts.
evaluation_fixtures() = [(race(i), mod(i+2,4), 38060+i, opponent(i), label)
                         for i in 0:7 for label in keys(OPENINGS)]

# Short repeatable screen for choosing a recipe before touching the paired holdout.
function development_fixtures()
 return map(0:7) do i
  standard = iseven(i + i÷4)
  (race(i), mod(i+1,4), 19940+i, standard ? "classic" : "passive", standard ? :standard : :roadless)
 end
end

function games(paths, name, checkpoint, expected, fixtures, cycles)
 rows = asyncmap(fixtures; ntasks=8) do fixture
  side, seat, seed, ai, label = fixture
  game = play(paths, "evaluate", joinpath(name, String(label)), checkpoint,
              side, seat, seed, ai, cycles, 0, OPENINGS[label])
  require_option(game["checkpoint_sha256"] == expected, "policy changed between games")
  game
 end
 write_json(joinpath(paths.root, name, "results.json.zst"), rows)
 return rows
end

function evaluate(paths, candidate, launcher, cycles)
 base_hash, candidate_hash = checkpoint_digest(paths.base), checkpoint_digest(candidate)
 require_option(base_hash != candidate_hash, "evaluation requires distinct policies")
 fixtures = evaluation_fixtures()
 baseline = games(paths, "baseline", paths.base, base_hash, fixtures, cycles)
 learned = games(paths, "candidate", candidate, candidate_hash, fixtures, cycles)
 forward = tournament(paths, launcher, "forward", candidate, paths.base, cycles)
 reverse = tournament(paths, launcher, "reverse", paths.base, candidate, cycles)
 league = C.league_comparison(forward, reverse)
 require_option(league["candidate"]["checkpoint_sha256"] == candidate_hash &&
                league["baseline"]["checkpoint_sha256"] == base_hash, "tournament policy mismatch")
 result = obj(; cycles, baseline=summarize(baseline), candidate=summarize(learned), league)
 result["promotion_eligible"] = eligible(result["candidate"], league)
 write_json(joinpath(paths.root, "comparison.json.zst"), result)
 return result
end

eligible(candidate, league) = league["passed"] &&
 all(group -> group["complete_wins"] > 0, values(candidate["by_race_opponent"])) &&
 all(group -> group["complete_wins"] > 0, values(candidate["by_opening"]))

function summarize(rows)
 function score(selected)
  games = [r["progress"] for r in selected]
  complete(g) = all(skill -> g["gates"][skill], SKILLS)
  return obj(matches=length(games),
   combat=Dict(k => sum((r["combat"][k] for r in selected); init=0) for k in ("frontline_spawns", "kills", "razings")),
   skills=Dict(skill => count(g -> g["gates"][skill], games) for skill in SKILLS),
   complete=count(complete, games), complete_wins=count(g -> complete(g) && g["gates"]["victory"], games),
   outcomes=Dict(outcome => count(g -> g["outcome"] == outcome, games)
                 for outcome in ("victory", "defeat", "draw", "timeout")))
 end
 groups = Dict("$side-$ai" => score([r for r in rows if r["race"] == side && r["opponent"] == ai])
               for side in ("human", "orc") for ai in ("passive", "classic"))
 starts = Dict(String(label) => score([r for r in rows if r["opening"] == opening])
               for (label, opening) in pairs(OPENINGS))
 return obj(checkpoint_sha256=first(rows)["checkpoint_sha256"], by_race_opponent=groups, by_opening=starts)
end

function main(args)
 if length(args) == 4 && args[1] in ("replay", "refit")
  first, second, root = realpath(args[2]), realpath(args[3]), abspath(args[4])
  return args[1] == "replay" ? replay(first, second, root) : refit(first, second, root)
 end
 !isempty(args) && ((args[1] in ("train", "develop") && length(args) == 6) ||
                    (args[1] == "refine" && length(args) == 7) ||
                    (args[1] == "evaluate" && length(args) in (8, 9))) || throw(ArgumentError(USAGE))
 paths = (data=realpath(args[2]), engine=realpath(args[3]), binary=realpath(args[4]),
          base=realpath(args[5]), root=abspath(args[6]))
 require_option(isdir(paths.data) && all(isfile, (paths.engine, paths.binary, paths.base)), USAGE)
 if args[1] == "evaluate"
  candidate, launcher = realpath(args[7]), abspath(args[8])
  cycles = length(args) == 9 ? parse(Int, args[9]) : 32000
  require_option(isfile(candidate) && isfile(launcher) && cycles >= 256, USAGE)
 end
 mkdir(paths.root)
 return C.with_runtime(paths.data) do runtime
  run = merge(paths, (; runtime))
  args[1] == "train" && return train(run)
  args[1] == "refine" && return refine(run, args[7])
  if args[1] == "develop"
   return summarize(games(run, "development", run.base, checkpoint_digest(run.base), development_fixtures(), 10400))
  end
  evaluate(run, candidate, launcher, cycles)
 end
end
end

if abspath(PROGRAM_FILE) == @__FILE__
 if isempty(ARGS) || first(ARGS) in ("--help", "-h")
  print(Competence.USAGE)
  exit(isempty(ARGS) ? 2 : 0)
 end
 println(Competence.C.json_value(Competence.main(ARGS)))
end
