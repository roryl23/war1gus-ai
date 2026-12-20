#!/usr/bin/env julia
# Train privately, then run identical unseen matches with both frozen policies.
module Competence
include("curriculum.jl")
module Rollouts
include("orchestrate.jl")
end
import .Curriculum as C
using .Curriculum: obj, write_json, checkpoint_digest, require_option
if abspath(PROGRAM_FILE) == (@__FILE__) && !isempty(ARGS) && first(ARGS) == "train"
 import War1gusAI
end

const USAGE = """
Usage: julia --project=. competence.jl train DATA ENGINE AI_BINARY BASELINE NEW_DIR
       julia --project=. competence.jl evaluate DATA ENGINE AI_BINARY BASELINE NEW_DIR CANDIDATE LAUNCHER [CYCLES]
Paths are explicit; no run writes to or automatically promotes a source checkpoint.
"""
const OBSERVER = "maps/4-middle-ground-AI-Observer(5).smp"
const SKILLS = ("gather", "workers", "construction", "military", "attack")

function play(paths, mode, group, checkpoint, race, seat, seed, opponent, cycles, prefix=0)
 name = "$race-$seat-$seed-$opponent"
 dir = joinpath(paths.root, group, name)
 a = C.parse_options([mode, "--scenario", "match", "--runtime", paths.data, "--engine", paths.engine,
                      "--binary", paths.binary, "--output", dir, "--checkpoint", checkpoint,
                      "--race", race, "--seat", string(seat), "--seed", string(seed),
                      "--opponent-ai", opponent, "--cycles", string(cycles), "--prefix-cycles", string(prefix)])
 result = C.run_scenario(a, C.scenario_inputs(a)...)
 summary = obj(; race, seat, seed, opponent, directory=relpath(dir, paths.root),
               checkpoint_sha256=result["model_identity"]["checkpoint_sha256"])
 if mode == "collect"
  summary["prefix_cycles"] = prefix
  summary["promoted_records"] = result["promoted_records"]
 else
  summary["progress"] = result["progress"]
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
 write_json(joinpath(paths.root, group, "sources.json"), rows)
 return [joinpath(paths.root, row["directory"], "demonstrations.jsonl") for row in rows]
end

function fit(paths, sources, name, epochs, rate, seed; normalize=true)
 # Keep original per-match evidence. Stream a temporary concatenation in
 # deterministic order, independent of worker completion order.
 target = joinpath(paths.root, "$name.jls")
 mktemp() do corpus, io
  for path in sources
   open(input -> write(io, input), path)
  end
  close(io)
  result = War1gusAI.fit_demonstrations!(corpus, paths.base, target; epochs, seed, batch_size=64,
                                         learning_rate=rate, normalize_inputs=normalize)
  write_json(joinpath(paths.root, "$name.json"), obj(; source_sha256=checkpoint_digest(paths.base),
             checkpoint_sha256=checkpoint_digest(target), seed, epochs, learning_rate=rate,
             normalize_inputs=normalize, sources=relpath.(sources, paths.root), fit=result))
 end
 return target
end

race(i) = iseven(i ÷ 4) ? "human" : "orc"
opponent(i) = iseven(i + i ÷ 4) ? "passive" : "classic"

function train(paths)
 teacher = collect_round(paths, "teacher", paths.base,
  [(race(i), i % 4, 6712+i, iseven(i + i ÷ 4) ? "classic" : "passive", 9400) for i in 0:7])
 first = fit(paths, teacher, "first", 14, 0.003f0, 6881; normalize=false)
 recovery = collect_round(paths, "recovery", first,
  [(i < 2 ? "human" : "orc", i, 6824+i, iseven(i) ? "classic" : "passive", 7600, 3200) for i in 0:3])
 # Never label model decisions. Only post-handoff, effect-backed teacher
 # demonstrations on these independently generated training layouts qualify.
 handoff = (40, 340, 800, 1550, 1050, 780, 275, 45)
 openings = collect_round(paths, "openings", first,
  [(race(i), mod(i+1+i÷8, 4), 6960+i, opponent(i), 4600, i < 8 ? 0 : handoff[i-7]) for i in 0:15])
 diverse = collect_round(paths, "diverse", paths.base,
  [(race(i), mod(i+i÷8, 4), 7400+i, opponent(i), 3560) for i in 0:31])
 # Refit from the PPO baseline: the first policy generates recovery states,
 # not the initialization or labels of the final model.
 return fit(paths, [teacher; recovery; openings; diverse], "candidate", 11, 0.001f0, 7691)
end

function tournament(paths, launcher, name, checkpoint, snapshot, cycles)
 root = joinpath(paths.root, name)
 log = joinpath(root, "evaluate.jsonl")
 options = Rollouts.parse_options(["evaluate", "--headless", "--launcher", launcher, "--data-dir", paths.data,
   "--rollout-config", joinpath(C.PACKAGE, "rollout.lua"), "--state-root", root, "--output", log,
   "--held-out-map", OBSERVER, "--workers", "4", "--matches", "4", "--timeout-cycles", string(cycles),
   "--seed", "9040", "--checkpoint", checkpoint, "--league-snapshot", snapshot])
 withenv("WAR1GUS_AI_BINARY" => paths.binary) do
  Rollouts.run_orchestration(options)
 end
 return log
end

function evaluate(paths, candidate, launcher, cycles)
 base_hash, candidate_hash = checkpoint_digest(paths.base), checkpoint_digest(candidate)
 require_option(base_hash != candidate_hash, "evaluation requires distinct policies")
 # Each layout is played against each opponent type by the exact same seat,
 # before and after fitting. No teacher, exploration or policy updates.
 fixtures = [(race(i), mod(i+2,4), 8340+i, ai) for i in 0:7 for ai in ("passive", "classic")]
 function games(name, checkpoint, expected)
  rows = asyncmap(fixtures; ntasks=8) do fixture
   game = play(paths, "evaluate", name, checkpoint, fixture..., cycles)
   require_option(game["checkpoint_sha256"] == expected, "policy changed between games")
   game
  end
  write_json(joinpath(paths.root, name, "results.json"), rows)
  return rows
 end
 baseline = games("baseline", paths.base, base_hash)
 learned = games("candidate", candidate, candidate_hash)
 forward = tournament(paths, launcher, "forward", candidate, paths.base, cycles)
 reverse = tournament(paths, launcher, "reverse", paths.base, candidate, cycles)
 league = C.league_comparison(forward, reverse)
 require_option(league["candidate"]["checkpoint_sha256"] == candidate_hash &&
                league["baseline"]["checkpoint_sha256"] == base_hash, "tournament policy mismatch")
 result = obj(; cycles, baseline=summarize(baseline), candidate=summarize(learned), league)
 result["promotion_eligible"] = eligible(result["candidate"], league)
 write_json(joinpath(paths.root, "comparison.json"), result)
 return result
end

eligible(candidate, league) = league["passed"] &&
 all(group -> group["complete_wins"] > 0, values(candidate["by_race_opponent"]))

function summarize(rows)
 groups = Dict{String,Any}()
 for side in ("human", "orc"), ai in ("passive", "classic")
  games = [r["progress"] for r in rows if r["race"] == side && r["opponent"] == ai]
  complete(g) = all(skill -> g["gates"][skill], SKILLS)
  groups["$side-$ai"] = obj(matches=length(games),
   skills=Dict(skill => count(g -> g["gates"][skill], games) for skill in SKILLS),
   complete=count(complete, games), complete_wins=count(g -> complete(g) && g["gates"]["victory"], games),
   outcomes=Dict(outcome => count(g -> g["outcome"] == outcome, games)
                 for outcome in ("victory", "defeat", "draw", "timeout")))
 end
 return obj(checkpoint_sha256=first(rows)["checkpoint_sha256"], by_race_opponent=groups)
end

function main(args)
 length(args) >= 1 && ((args[1] == "train" && length(args) == 6) ||
                      (args[1] == "evaluate" && length(args) in (8, 9))) || throw(ArgumentError(USAGE))
 paths = (data=realpath(args[2]), engine=realpath(args[3]), binary=realpath(args[4]),
          base=realpath(args[5]), root=abspath(args[6]))
 require_option(isdir(paths.data) && all(isfile, (paths.engine, paths.binary, paths.base)), USAGE)
 if args[1] == "train"
  mkdir(paths.root)
  return train(paths)
 end
 candidate, launcher = realpath(args[7]), abspath(args[8])
 cycles = length(args) == 9 ? parse(Int, args[9]) : 32000
 require_option(isfile(candidate) && isfile(launcher) && cycles >= 256, USAGE)
 mkdir(paths.root)
 return evaluate(paths, candidate, launcher, cycles)
end
end

if abspath(PROGRAM_FILE) == @__FILE__
 if isempty(ARGS) || first(ARGS) in ("--help", "-h")
  print(Competence.USAGE)
  exit(isempty(ARGS) ? 2 : 0)
 end
 println(Competence.C.json_value(Competence.main(ARGS)))
end
