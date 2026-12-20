#!/usr/bin/env julia
# Train privately, then run identical unseen matches with both frozen policies.
module Competence
include("curriculum.jl")
module Rollouts
include("orchestrate.jl")
end
import .Curriculum as C
using .Curriculum: obj, write_json, checkpoint_digest, require_option
if abspath(PROGRAM_FILE) == (@__FILE__) && !isempty(ARGS) &&
   first(ARGS) in ("train", "refine", "replay", "refit", "skirmish", "finish", "recover", "profiles", "expand", "economy", "pressure", "siege", "deploy")
 import War1gusAI
end

const USAGE = """
Usage: julia --project=. competence.jl train DATA ENGINE AI_BINARY BASELINE NEW_DIR
       julia --project=. competence.jl refine DATA ENGINE AI_BINARY BASELINE NEW_DIR TRAIN_DIR
       julia --project=. competence.jl replay TRAIN_DIR REFINED_DIR NEW_DIR
       julia --project=. competence.jl refit BASELINE REPLAY_DIR [PRACTICE_DIR FINISHING_DIR] NEW_DIR
       julia --project=. competence.jl skirmish DATA ENGINE AI_BINARY BASELINE NEW_DIR REPLAY_DIR
       julia --project=. competence.jl finish DATA ENGINE AI_BINARY BASELINE NEW_DIR REPLAY_DIR PRACTICE_DIR
       julia --project=. competence.jl endgame DATA ENGINE AI_BINARY CANDIDATE NEW_DIR
       julia --project=. competence.jl towns DATA ENGINE AI_BINARY CANDIDATE NEW_DIR
       julia --project=. competence.jl recover DATA ENGINE AI_BINARY BASELINE NEW_DIR
       julia --project=. competence.jl profiles BASELINE REPLAY_DIR PRACTICE_DIR FINISHING_DIR RECOVERY_DIR NEW_DIR
       julia --project=. competence.jl expand DATA ENGINE AI_BINARY HARD NEW_DIR
       julia --project=. competence.jl economy PROFILES_DIR REPLAY_DIR PRACTICE_DIR FINISHING_DIR RECOVERY_DIR EXPANSION_DIR NEW_DIR
       julia --project=. competence.jl pressure DATA ENGINE AI_BINARY HARD NEW_DIR REPLAY_DIR [REPLAY_DIR ...]
       julia --project=. competence.jl siege DATA ENGINE AI_BINARY HARD NEW_DIR
       julia --project=. competence.jl deploy DATA ENGINE AI_BINARY HARD NEW_DIR REPLAY_DIR [REPLAY_DIR ...]
       julia --project=. competence.jl fronts DATA ENGINE AI_BINARY HARD NEW_DIR
       julia --project=. competence.jl classic DATA ENGINE AI_BINARY HARD NEW_DIR
       julia --project=. competence.jl calibrate DATA ENGINE AI_BINARY HARD NEW_DIR [CYCLES [EASY NORMAL]]
       julia --project=. competence.jl develop DATA ENGINE AI_BINARY CANDIDATE NEW_DIR
       julia --project=. competence.jl evaluate DATA ENGINE AI_BINARY BASELINE NEW_DIR CANDIDATE LAUNCHER [CYCLES]
Paths are explicit; no run writes to or automatically promotes a source checkpoint.
"""
const OBSERVER = "maps/4-middle-ground-AI-Observer(5).smp"
const SKILLS = ("gather", "workers", "construction", "military", "attack")

const STANDARD = (size=64, workers=3, roads=1)
const OPENINGS = (standard=STANDARD, roadless=(size=128, workers=5, roads=0))
# Solo Game's Forest, Peasants Only and low-resource worker starts have no depot.
const SOLO = (size=64, workers=1, roads=0, hall=0, gold=10000, wood=3000)
const SETTLERS = (size=128, workers=5, roads=0, hall=0, gold=5000, wood=3000)
const SKIRMISH_OPENINGS = (; OPENINGS..., solo=SOLO, settlers=SETTLERS)
game_name(race, seat, seed, opponent, rest...) = "$race-$seat-$seed-$opponent"

function play(paths, mode, group, checkpoint, race, seat, seed, opponent, cycles, prefix=0, opening=STANDARD; difficulty=nothing)
 name = game_name(race, seat, seed, opponent)
 dir = joinpath(paths.root, group, name)
 args = [mode, "--scenario", "match", "--runtime", paths.data, "--engine", paths.engine,
                      "--binary", paths.binary, "--output", dir, "--checkpoint", checkpoint,
                      "--race", race, "--seat", string(seat), "--seed", string(seed),
                      "--opponent-ai", opponent, "--cycles", string(cycles), "--prefix-cycles", string(prefix),
                      "--size", string(opening.size), "--starting-workers", string(opening.workers),
                      "--starting-roads", string(opening.roads)]
 if hasproperty(opening, :hall)
  append!(args, ["--starting-hall", string(opening.hall), "--gold", string(opening.gold), "--wood", string(opening.wood)])
 end
 isnothing(difficulty) || append!(args, ["--difficulty", difficulty])
 a = C.parse_options(args)
 result = C.run_scenario(a, C.scenario_inputs(a)...; runtime=paths.runtime)
 summary = obj(; race, seat, seed, opponent, opening, directory=relpath(dir, paths.root),
               checkpoint_sha256=result["model_identity"]["checkpoint_sha256"])
 if mode == "collect"
  summary["prefix_cycles"] = prefix
  summary["promoted_records"] = result["promoted_records"]
 else
  summary["progress"] = result["progress"]
  if !isnothing(difficulty)
   summary["difficulty"] = result["model_identity"]["difficulty"]
   summary["cooldown"] = result["model_identity"]["cooldown"]
  end
  play = result["match_play"]
  stats = only(s for s in play["end_stats"] if s["player"] == seat)
  summary["combat"] = obj(frontline_spawns=play["frontline_spawns"],
                          kills=stats["kills"], razings=stats["razings"],
                          enemy_units=sum(s["active_units"] for s in play["end_stats"] if s["player"] != seat))
 end
 println(group, " ", C.json_value(summary))
 return summary
end

function collect_game(paths, group, checkpoint, race, seat, seed, opponent, cycles, prefix=0, opening=STANDARD)
 try
  return play(paths, "collect", group, checkpoint, race, seat, seed, opponent, cycles, prefix, opening)
 catch err
  err isa C.PrefixEnded || rethrow()
  # The prefix already ended the game. Keep that evidence separate and
  # replay the identical opening once, handing off halfway to the terminal.
  dir = joinpath(paths.root, group, game_name(race, seat, seed, opponent))
  archived = dir * "-prefix-only"
  mv(dir, archived)
  row = play(paths, "collect", group, checkpoint, race, seat, seed, opponent, cycles, err.cycle ÷ 2, opening)
  row["prefix_only"] = obj(directory=relpath(archived, paths.root), prefix_cycles=prefix, terminal_cycle=err.cycle)
  return row
 end
end

# Rotate seats across cohorts so starting position is not a reliable proxy
# for the player's seat.
function collect_round(paths, group, checkpoint, cases)
 rows = asyncmap(cases; ntasks=4) do case
  collect_game(paths, group, checkpoint, case...)
 end
 sort!(rows; by=row -> row["directory"])
 write_json(joinpath(paths.root, group, "sources.json.zst"), rows)
 return [joinpath(paths.root, row["directory"], C.COMPACT_CORPUS) for row in rows]
end

function fit(paths, sources, name, epochs, rate, seed; normalize=true, wait_stride=1, wait_share=0.5, final_rate=rate,
             holdout_from=nothing, update_fraction=1f0)
 target = joinpath(paths.root, "$name.jls")
 result = War1gusAI.fit_demonstrations!(sources, paths.base, target; epochs, seed, batch_size=64,
                                        learning_rate=rate, final_learning_rate=final_rate,
                                        normalize_inputs=normalize, wait_stride, wait_share, holdout_from, update_fraction)
 write_json(joinpath(paths.root, "$name.json.zst"), obj(; source_sha256=checkpoint_digest(paths.base),
            checkpoint_sha256=checkpoint_digest(target), seed, epochs, learning_rate=rate,
            final_learning_rate=final_rate, wait_stride, wait_share,
            normalize_inputs=normalize, holdout_from, sources=relpath.(sources, paths.root), fit=result))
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
 return pack_games([replay_sources(prior); replay_sources(refined, transfer_rounds())], root)
end

function pack_games(sources, root)
 mkdir(root)
 cache = joinpath(root, REPLAY)
 stats = War1gusAI.write_replay(sources, cache)
 manifest = obj(; stats..., sha256=checkpoint_digest(cache),
                sources=[obj(path=relpath(path, root), sha256=checkpoint_digest(path)) for path in sources])
 write_json(joinpath(root, "replay.json.zst"), manifest)
 return stats
end

function verified_replay(dataset, seen=Set{String}())
 cache = joinpath(dataset, REPLAY)
 manifest = C.read_json(joinpath(dataset, "replay.json.zst"))
 require_option(checkpoint_digest(cache) == manifest["sha256"], "training replay digest mismatch")
 # Repacking a game into another shard must not put it on both sides of
 # whole-game validation, even if the two replay files differ.
 for source in manifest["sources"]
  digest = source["sha256"]
  require_option(digest ∉ seen, "duplicate game in training replays: $digest")
  push!(seen, digest)
 end
 return cache
end

function refit(base, datasets, root)
 seen = Set{String}()
 caches = [verified_replay(realpath(dir), seen) for dir in datasets]
 paths = (base=realpath(base), root=mkdir(root))
 return length(caches) == 1 ? joint_fit(paths, caches) : fit_finishing(paths, caches...)
end

function skirmish_rounds()
 settlement = Tuple[]
 for (rotation, (seed, opening)) in enumerate(((41224, SOLO), (43140, SETTLERS),
                                              (50204, merge(SOLO, (gold=1000, wood=1000)))))
  for i in 0:7
   push!(settlement, (race(i), mod(i+rotation,4), seed+i, opponent(i), 7400, 0, opening))
  end
 end
 # Put the teacher in positions actually reached by the policy; only
 # post-handoff, effect-backed decisions are used as labels.
 reinforce = [(race(i), mod(i+1,4), 55632+i, "classic", 18000,
               6500 + 1000 * (i%4), iseven(i+i÷4) ? STANDARD : OPENINGS.roadless) for i in 0:7]
 return (; settlement, reinforce)
end

function skirmish(paths, dataset)
 prior = verified_replay(dataset)
 sources = String[]
 for (group, cases) in pairs(skirmish_rounds())
  append!(sources, collect_round(paths, String(group), paths.base, cases))
 end
 # Keep the old replay immutable. The same two shards can be reused for tuning.
 shard = joinpath(paths.root, "practice")
 pack_games(sources, shard)
 rate = 0.00045f0
 return fit(paths, [prior, joinpath(shard, REPLAY)], "candidate", 10, rate, 7691;
            wait_stride=12, wait_share=0.125, final_rate=rate/10f0)
end

# Both races play each opening. Demonstrate sustained production from a
# clean start and how to finish positions reached by the previous policy.
function finishing_rounds()
 pressure = [(race(i), i % 4, 72304+i, "classic", 26000, 0, STANDARD) for i in (0, 2, 5, 7)]
 closing = [(race(i), mod(i+1,4), 73880+i, opponent(i), 28000, 10000 + 1500 * (i%4),
             (STANDARD, OPENINGS.roadless, SETTLERS, SOLO)[i%4+1]) for i in 0:7]
 return (; pressure, closing)
end

function finish(paths, replay_dir, practice_dir)
 seen = Set{String}()
 prior, practice = verified_replay(replay_dir, seen), verified_replay(practice_dir, seen)
 sources = String[]
 for (group, cases) in pairs(finishing_rounds())
  append!(sources, collect_round(paths, String(group), paths.base, cases))
 end
 shard = joinpath(paths.root, "finishing")
 pack_games(sources, shard)
 return fit_finishing(paths, prior, practice, joinpath(shard, REPLAY))
end

function fit_finishing(paths, prior, practice, finishing)
 rate = 0.00045f0
 return fit(paths, [prior, practice, finishing], "candidate", 10, rate, 7691;
            wait_stride=16, wait_share=0.2, final_rate=rate/10f0, holdout_from=3, update_fraction=0.5f0)
end

function recovery_rounds()
 roadless = [(race(i), mod(i+1,4), 82912+i, opponent(i), 11200,
              (180, 400, 1400, 2500)[i%4+1], OPENINGS.roadless) for i in 0:7]
 settlement = [(race(i), mod(i+2,4), 83824+i, opponent(i+1), 11800,
                (1800, 3800, 4600, 5600)[i%4+1], iseven(i) ? SOLO : SETTLERS) for i in 0:7]
 siege = [(race(i), mod(i+3,4), 85288+i, "classic", 21600, 8400 + 1600 * (i%4), STANDARD) for i in 0:7]
 return (; roadless, settlement, siege)
end

# The policy places the hall and starts harvesting before handoff. Include
# established economies under attack, not just the first construction job.
function expansion_rounds()
 settlers = [(race(i), mod(i+3,4), 90320+i, opponent(i), 12600,
              (3520, 4900, 6150, 7380)[i%4+1], SETTLERS) for i in 0:7]
 solo = [(race(i), mod(i+2,4), 91844+i, opponent(i+1), 13200,
          (3920, 4810, 5370, 6620)[i%4+1], SOLO) for i in 0:7]
 economy = [(race(i), mod(i+1,4), 93700+i, "classic", 16200, 4720 + 1380 * (i%4),
             iseven(i+i÷4) ? OPENINGS.roadless : STANDARD) for i in 0:7]
 return (; settlers, solo, economy)
end

# Let the incumbent reach its own midgame positions before teaching.
# Large maps give the armies more time to reach another settlement.
function siege_rounds()
 field = [(race(i), mod(i+i÷4,4), 151620+i, "classic", 38800, 16800+2800*(i%4), OPENINGS.roadless) for i in 0:7]
 basefight = [(i < 2 ? "human" : "orc", i, 151860+i, "classic", 33800, 15700+1800*i, STANDARD) for i in 0:3]
 return (; field, basefight)
end

function collect_replay(paths, rounds)
 sources = String[]
 for (group, cases) in pairs(rounds)
  append!(sources, collect_round(paths, String(group), paths.base, cases))
 end
 return pack_games(sources, joinpath(paths.root, "replay"))
end

function profiles(base, datasets, root; economy=false)
 seen = Set{String}()
 caches = [verified_replay(realpath(dir), seen) for dir in datasets]
 source = realpath(base)
 digests(dir) = Dict(level => checkpoint_digest(joinpath(dir, "$level.jls")) for level in War1gusAI.SKIRMISH_PROFILES)
 source_sha256 = economy ? digests(source) : checkpoint_digest(source)
 mkdir(root)
 fit = economy ? War1gusAI.fit_economy!(source, caches, root) : War1gusAI.fit_profiles!(source, caches, root)
 result = obj(; source_sha256, checkpoint_sha256=digests(root), sources=relpath.(caches, root), fit)
 write_json(joinpath(root, "profiles.json.zst"), result)
 return result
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
evaluation_fixtures() = [(race(i), mod(i+2,4), 47440+i, opponent(i), label)
                         for i in 0:7 for label in keys(OPENINGS)]

# Short repeatable screen for choosing a recipe before touching the paired holdout.
function development_fixtures()
 fixtures = map(0:7) do i
  standard = iseven(i + i÷4)
  (race(i), mod(i+1,4), 19940+i, standard ? "classic" : "passive", standard ? :standard : :roadless)
 end
 for i in 0:3
  push!(fixtures, (i < 2 ? "human" : "orc", i, 62376+i, "passive", iseven(i) ? :solo : :settlers))
 end
 return fixtures
end

# Test the closing phase without using any evaluation or calibration seed.
endgame_fixtures() = [(race(i), mod(i+3,4), 79520+i, opponent(i), i%4 < 2 ? :standard : :roadless)
                      for i in 0:7]

# Early pressure across all seats, then a separate full-length finish for
# each race from the development set. Neither schedule is a benchmark.
pressure_fixtures() = [(race(i), mod(i+i÷4+1,4), 102480+i, "classic", :standard) for i in (0,2,4,6)]
pressure_endgames(opening) = filter(f -> f[4] == "classic" && f[5] == opening, endgame_fixtures())

function deployment_fixtures()
 battles = [(race(i), mod(i+i÷4+2,4), 164380+i, "classic", iseven(i+i÷4) ? :standard : :roadless) for i in 0:7]
 return append!(battles, pressure_endgames(:standard))
end

# Held out from training and development, including the line search.
classic_fixtures() = [(i%4 < 2 ? "human" : "orc", mod(i+1+2*(i÷4),4), 115220+i, "classic", :standard) for i in 0:7]
deployment_checks() = [(race(i), mod(i+i÷4,4), 177720+i, "classic", iseven(i÷2+i÷4) ? :standard : :roadless) for i in 0:7]
front_fixtures() = [(race(i), mod(3-i+i÷4,4), 196940+i, "classic", iseven(i÷2+i÷4) ? :standard : :roadless) for i in 0:7]

# Independent worker-only benchmark: each race faces both opponents on
# both starts. These are not the layouts used to select economic weights.
town_fixtures() = [(race(i), mod(i+i÷4,4), 98408+i, opponent(i), iseven(i÷2) ? :solo : :settlers)
                   for i in 0:7]

# Every opening is paired across levels. Rotate the seat independently of
# the opening, and face each opponent type once per opening.
calibration_fixtures() = [(race(i), mod(i+i÷4,4), 61028+i, opponent(i), keys(SKIRMISH_OPENINGS)[i%4+1])
                          for i in 0:7]

function games(paths, name, checkpoint, expected, fixtures, cycles; difficulty=nothing)
 rows = asyncmap(fixtures; ntasks=8) do fixture
  side, seat, seed, ai, label = fixture
  game = play(paths, "evaluate", joinpath(name, String(label)), checkpoint,
              side, seat, seed, ai, cycles, 0, SKIRMISH_OPENINGS[label]; difficulty)
  require_option(game["checkpoint_sha256"] == expected, "policy changed between games")
  game
 end
 write_json(joinpath(paths.root, name, "results.json.zst"), rows)
 return rows
end

# Score actual play, not imitation accuracy, order volume or shaped reward.
# Never give a timeout win credit, or combine one game's skills with another's win.
complete_game(r) = all(skill -> r["progress"]["gates"][skill], SKILLS)
complete_win(r) = complete_game(r) && r["progress"]["gates"]["victory"]
defeat(r) = r["progress"]["outcome"] == "defeat"
churn(r) = r["progress"]["cancellations"] + r["progress"]["repeated_holds"]

function pressure_score(rows)
 return (wins=count(complete_win, rows), defeats=count(defeat, rows),
         complete=count(complete_game, rows), churn=sum(churn, rows),
         enemy_units=sum(r["combat"]["enemy_units"] for r in rows),
         winning_cycles=sum((r["progress"]["cycles"] for r in rows if complete_win(r)); init=0))
end

pressure_rank(s) = (s.wins, -s.defeats, s.complete, -s.churn, -s.enemy_units, -s.winning_cycles)

# games() preserves fixture order. Do not let a new victory hide a lost
# victory, a new defeat, or a broken opening on a different start.
function preserves_games(before, after)
 return all(eachindex(before, after)) do i
  a, b = before[i], after[i]
  (!complete_win(a) || complete_win(b)) && (!defeat(b) || defeat(a)) &&
   (!complete_game(a) || complete_game(b)) && churn(b) <= churn(a)
 end
end

function deployment_search(paths, files, steps)
 fixtures = deployment_fixtures()
 trials = NamedTuple[]
 local control
 for (i, step) in enumerate(steps)
  checkpoint = files[i]
  digest = checkpoint_digest(checkpoint)
  directory = "step-$step"
  rows = games(paths, joinpath(directory, "matches"), checkpoint, digest, fixtures, 48000; difficulty="hard")
  iszero(step) && (control = rows)
  score = pressure_score(rows)
  kept = preserves_games(control, rows)
  push!(trials, (; step, checkpoint_sha256=digest, directory, score, kept))
  kept && score.wins > first(trials).score.wins || continue

  # Stop at the smallest winning step. Screen it once, not once per
  # candidate: a failed screen must not tune the next update.
  screen(j) = games(paths, joinpath(trials[j].directory, "checks"), files[j],
                    trials[j].checkpoint_sha256, deployment_checks(), 48000; difficulty="hard")
  before, after = screen(1), screen(i)
  passed = preserves_games(before, after)
  validation = (; before=pressure_score(before), after=pressure_score(after), passed)
  return (; trials, selected=passed ? i : 1, validation)
 end
 return (; trials, selected=1, validation=nothing)
end

function pressure_search(paths, files, steps)
 # Two independent trials, up to four simultaneous engines apiece.
 trials = asyncmap(eachindex(steps); ntasks=2) do i
  checkpoint, step = files[i], steps[i]
  digest = checkpoint_digest(checkpoint)
  directory = "step-$step"
  function run(label, fixtures, cycles)
   games(paths, joinpath(directory, label), checkpoint, digest, fixtures, cycles; difficulty="hard")
  end
  early = run("early", pressure_fixtures(), 18000)
  roadless = run("roadless", pressure_endgames(:roadless), 24000)
  closing = run("closing", pressure_endgames(:standard), 48000)
  score = pressure_score(Iterators.flatten((early, roadless, closing)))
  (; step, checkpoint_sha256=digest, directory, score)
 end
 selected = argmax(i -> pressure_rank(trials[i].score), eachindex(trials))
 return (; trials, selected)
end

function combat_search(paths, datasets, command)
 seen = Set{String}()
 caches = [verified_replay(realpath(dir), seen) for dir in datasets]
 deploy = command == "deploy"
 steps = deploy ? (0, 1, 2, 4) : (0, 1, 2, 4, 8, 16)
 source = checkpoint_digest(paths.base)
 return mktempdir() do tmp
  fit = War1gusAI.combat_candidates(paths.base, caches, tmp, steps; deploy)
  search = deploy ? deployment_search : pressure_search
  outcome = search(paths, fit.files, steps)
  winner = outcome.trials[outcome.selected]
  require_option(source == first(outcome.trials).checkpoint_sha256 == checkpoint_digest(paths.base), "source policy changed")
  target = joinpath(paths.root, "hard.jls")
  cp(fit.files[outcome.selected], target)
  require_option(checkpoint_digest(target) == winner.checkpoint_sha256, "selected policy changed")
  result = (; source_sha256=source, sources=relpath.(caches, paths.root), fit.offers, outcome..., winner)
  write_json(joinpath(paths.root, "$command.json.zst"), result)
  result
 end
end

function calibrate(paths, cycles, easy, normal)
 fixtures = calibration_fixtures()
 profiles = Dict{String,Any}()
 for (difficulty, checkpoint) in (("easy", easy), ("normal", normal), ("hard", paths.base))
  expected = checkpoint_digest(checkpoint)
  rows = games(paths, difficulty, checkpoint, expected, fixtures, cycles; difficulty)
  elapsed = sum(r["progress"]["cycles"] for r in rows)
  orders = sum(r["progress"]["orders"] for r in rows)
  profiles[difficulty] = obj(checkpoint_sha256=expected, cooldown=only(unique(r["cooldown"] for r in rows)), orders=orders,
    orders_per_1000_cycles=1000 * orders / elapsed, cycles=elapsed,
    complete=count(r -> all(skill -> r["progress"]["gates"][skill], SKILLS), rows),
    military=sum(r["progress"]["military"] for r in rows),
    attacks=count(r -> r["progress"]["gates"]["attack"], rows),
    kills=sum(r["combat"]["kills"] for r in rows),
    razings=sum(r["combat"]["razings"] for r in rows),
    road_orders=sum(r["progress"]["road_orders"] for r in rows),
    cancellations=sum(r["progress"]["cancellations"] for r in rows),
    wins=count(r -> r["progress"]["gates"]["victory"], rows),
    results=joinpath(difficulty, "results.json.zst"))
 end
 result = obj(; cycles, matches_per_profile=length(fixtures), profiles)
 write_json(joinpath(paths.root, "calibration.json.zst"), result)
 return result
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

function summarize(rows; openings=OPENINGS)
 function score(selected)
  games = [r["progress"] for r in selected]
  complete(g) = all(skill -> g["gates"][skill], SKILLS)
  return obj(matches=length(games),
   combat=Dict(k => sum((r["combat"][k] for r in selected); init=0) for k in ("frontline_spawns", "kills", "razings")),
   orders=Dict(k => sum((g[k] for g in games); init=0) for k in ("orders", "road_orders", "cancellations")),
   skills=Dict(skill => count(g -> g["gates"][skill], games) for skill in SKILLS),
   complete=count(complete, games), complete_wins=count(g -> complete(g) && g["gates"]["victory"], games),
   outcomes=Dict(outcome => count(g -> g["outcome"] == outcome, games)
                 for outcome in ("victory", "defeat", "draw", "timeout")))
 end
 groups = Dict("$side-$ai" => score([r for r in rows if r["race"] == side && r["opponent"] == ai])
               for side in ("human", "orc") for ai in ("passive", "classic"))
 starts = Dict(String(label) => score([r for r in rows if r["opening"] == opening])
               for (label, opening) in pairs(openings))
 return obj(checkpoint_sha256=first(rows)["checkpoint_sha256"], by_race_opponent=groups, by_opening=starts)
end

function main(args)
 if length(args) == 4 && args[1] == "replay"
  return replay(realpath(args[2]), realpath(args[3]), abspath(args[4]))
 elseif length(args) in (4, 6) && args[1] == "refit"
  return refit(args[2], args[3:end-1], abspath(args[end]))
 elseif length(args) == 7 && args[1] == "profiles"
  return profiles(args[2], args[3:6], abspath(args[7]))
 elseif length(args) == 8 && args[1] == "economy"
  return profiles(args[2], args[3:7], abspath(args[8]); economy=true)
 end
 !isempty(args) && ((args[1] in ("train", "develop", "endgame", "classic", "fronts", "towns", "recover", "expand", "siege") && length(args) == 6) ||
                    (args[1] in ("pressure", "deploy") && length(args) >= 7) ||
                    (args[1] == "finish" && length(args) == 8) ||
                    (args[1] in ("refine", "skirmish") && length(args) == 7) ||
                    (args[1] == "calibrate" && length(args) in (6, 7, 9)) ||
                    (args[1] == "evaluate" && length(args) in (8, 9))) || throw(ArgumentError(USAGE))
 paths = (data=realpath(args[2]), engine=realpath(args[3]), binary=realpath(args[4]),
          base=realpath(args[5]), root=abspath(args[6]))
 require_option(isdir(paths.data) && all(isfile, (paths.engine, paths.binary, paths.base)), USAGE)
 if args[1] == "evaluate"
  candidate, launcher = realpath(args[7]), abspath(args[8])
  cycles = length(args) == 9 ? parse(Int, args[9]) : 32000
  require_option(isfile(candidate) && isfile(launcher) && cycles >= 256, USAGE)
 elseif args[1] == "calibrate"
  cycles = length(args) >= 7 ? parse(Int, args[7]) : 10400
  easy, normal = length(args) == 9 ? (realpath(args[8]), realpath(args[9])) : (paths.base, paths.base)
  require_option(cycles >= 256 && isfile(easy) && isfile(normal), USAGE)
 end
 mkdir(paths.root)
 return C.with_runtime(paths.data) do runtime
  run = merge(paths, (; runtime))
  args[1] == "train" && return train(run)
  args[1] == "refine" && return refine(run, args[7])
  args[1] == "skirmish" && return skirmish(run, realpath(args[7]))
  args[1] == "finish" && return finish(run, realpath(args[7]), realpath(args[8]))
  if args[1] == "towns"
   rows = games(run, "towns", run.base, checkpoint_digest(run.base), town_fixtures(), 18000)
   return summarize(rows; openings=(solo=SOLO, settlers=SETTLERS))
  end
  if args[1] == "endgame"
   return summarize(games(run, "endgame", run.base, checkpoint_digest(run.base), endgame_fixtures(), 24000))
  end
  args[1] in ("pressure", "deploy") && return combat_search(run, args[7:end], args[1])
  if args[1] in ("classic", "fronts")
   fixtures = args[1] == "classic" ? classic_fixtures() : front_fixtures()
   rows = games(run, args[1], run.base, checkpoint_digest(run.base), fixtures, 48000; difficulty="hard")
   return pressure_score(rows)
  end
  args[1] == "recover" && return collect_replay(run, recovery_rounds())
  args[1] == "expand" && return collect_replay(run, expansion_rounds())
  args[1] == "siege" && return collect_replay(run, siege_rounds())
  args[1] == "calibrate" && return calibrate(run, cycles, easy, normal)
  if args[1] == "develop"
   return summarize(games(run, "development", run.base, checkpoint_digest(run.base), development_fixtures(), 10400);
                    openings=SKIRMISH_OPENINGS)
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
