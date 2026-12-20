const SCENARIOS = ("economy", "economy-diverse", "match", "cargo", "opening", "magic", "combat",
                   "modes", "technology", "cancellation", "control")
const USAGE = """
Usage: julia --project=. curriculum.jl MODE --output NEW_PATH [options]
  collect     Run a teacher in Stratagus and record effect-backed demonstrations
  evaluate    Evaluate a read-only greedy checkpoint without a teacher
  combine     Combine completed model-only --reports FILE... into one JSON file
  repromote   Re-score original collection --reports FILE... in a new directory

Collect/evaluate require --race human|orc --seat 0..3 --seed N --runtime DIR --checkpoint FILE
  --engine FILE --binary FILE             Stratagus and War1gusAI executables
  --scenario NAME                         $(join(SCENARIOS, ", "))
  --size 64|128 --cycles N                Defaults: 64, 96000 (minimum 256 cycles)
  --gold N --wood N --starting-workers N   Workers: 1..16 (default 3)
  --starting-hall 0|1 --starting-roads 0|1 Match only (both default 1; no hall requires no roads)
  --opponent-ai classic|passive            Match opponents (default classic)
  --difficulty easy|normal|hard            Match evaluation only: pace the model seat (default off)
  Match reports and corpora use zstd (.zst); keep the files together.
  --prefix-cycles N                       Match collection: model before teacher handoff
  --magic-spell ID --magic-actor ID --magic-preference manual|auto
  --control-key KEY                       Exact owned-actor capability for control
"""

require_option(ok, message) = ok || throw(ArgumentError(message))
function parse_options(argv)
 defaults = (race=nothing, seat=nothing, seed=nothing, scenario="economy", size=64, gold=nothing,
             wood=nothing, starting_workers=3, starting_hall=nothing, starting_roads=1,
             opponent_ai="classic", difficulty=nothing, runtime=nothing,
             checkpoint=nothing, output=nothing, cycles=96000, prefix_cycles=0,
             engine=joinpath(ROOT, "stratagus", "result", "bin", "stratagus"),
             binary=get(ENV, "WAR1GUS_AI_BINARY", ""), reports=String[], magic_spell=nothing,
             magic_preference="manual", magic_actor=nothing, control_key=nothing)
 options = Dict{Symbol,Any}(pairs(defaults))
 isempty(options[:binary]) && (options[:binary] = joinpath(PACKAGE, "result", "bin", "War1gusAI"))
 mode = nothing
 i = 1
 while i <= length(argv)
  token = argv[i]
  i += 1
  if !startswith(token, "--")
   require_option(isnothing(mode) && token in ("collect", "evaluate", "combine", "repromote"),
                  "expected collect, evaluate, combine or repromote, got $token")
   mode = token
   continue
  end
  parts = split(token, '='; limit=2)
  flag = first(parts)
  key = Symbol(replace(flag[3:end], '-' => '_'))
  require_option(haskey(options, key), "unknown option $flag")
  if length(parts) == 2
   value = String(last(parts))
  else
   require_option(i <= length(argv) && !startswith(argv[i], "--"), "$flag requires a value")
   value = argv[i]
   i += 1
  end
  if key == :reports
   paths = [value]
   while i <= length(argv) && !startswith(argv[i], "--")
    push!(paths, argv[i])
    i += 1
   end
   options[key] = paths
  elseif key in (:seat, :seed, :size, :gold, :wood, :starting_workers, :starting_hall, :starting_roads, :cycles, :prefix_cycles)
   options[key] = tryparse(Int, value; base=10)
   require_option(!isnothing(options[key]), "$flag requires an integer")
  else
   options[key] = value
  end
 end
 require_option(!isnothing(mode) && !isnothing(options[:output]), "mode and --output are required")
 match_run = mode in ("collect", "evaluate") && options[:scenario] == "match"
 require_option(isnothing(options[:starting_hall]) || match_run, "--starting-hall requires collect or evaluate --scenario match")
 options[:starting_hall] = something(options[:starting_hall], 1)
 a = (; mode, (k => options[k] for k in keys(defaults))...)
 require_option(a.scenario in SCENARIOS, "unknown scenario: $(a.scenario)")
 require_option(a.race in (nothing, "human", "orc"), "--race must be human or orc")
 require_option(isnothing(a.seat) || a.seat in 0:3, "--seat must be between 0 and 3")
 require_option(a.size in (64, 128), "--size must be 64 or 128")
 require_option(a.starting_roads in (0, 1), "--starting-roads must be 0 or 1")
 require_option(a.starting_hall in (0, 1), "--starting-hall must be 0 or 1")
 require_option(a.starting_hall == 1 || a.starting_roads == 0, "--starting-hall 0 requires --starting-roads 0")
 if !isnothing(a.difficulty)
  require_option(mode == "evaluate" && match_run, "--difficulty requires evaluate --scenario match")
  require_option(haskey(DIFFICULTY_COOLDOWNS, a.difficulty), "--difficulty must be easy, normal or hard")
 end
 require_option(a.opponent_ai in ("classic", "passive"), "unknown --opponent-ai")
 require_option(a.magic_preference in ("manual", "auto"), "unknown --magic-preference")
 match_collection = mode == "collect" && a.scenario == "match"
 require_option(a.opponent_ai != "passive" || match_run,
                "--opponent-ai passive requires collect or evaluate --scenario match")
 require_option(a.prefix_cycles == 0 || a.prefix_cycles > 0 && match_collection,
                "--prefix-cycles must be >=0; positive values require collect --scenario match")
 if mode in ("combine", "repromote")
  require_option(!isempty(a.reports) && !ispath(a.output), "$mode requires --reports and a new --output path")
  return a
 end
 require_option(!any(isnothing, (a.race, a.seat, a.seed, a.runtime, a.checkpoint)),
                "collect/evaluate require --race --seat --seed --runtime --checkpoint")
 require_option(a.cycles >= 256 && !ispath(a.output), "cycles must be >=256 and output must not already exist")
 require_option(a.prefix_cycles < a.cycles, "--prefix-cycles must be below --cycles to allow a teacher handoff")
 gold = something(a.gold, a.scenario == "match" ? 2000 : 12000)
 wood = something(a.wood, a.scenario == "match" ? 1000 : 10000)
 require_option(gold >= 0 && wood >= 0, "initial gold and wood must be nonnegative")
 require_option(a.starting_workers in 1:16, "starting workers must be between 1 and 16")
 require_option(a.scenario == "match" || a.starting_roads == 1, "--starting-roads 0 requires --scenario match")
 require_option((isnothing(a.magic_spell) || a.scenario == "magic") &&
                (isnothing(a.magic_actor) || !isnothing(a.magic_spell)),
                "magic focus/actor requires --scenario magic and --magic-spell")
 require_option((a.scenario == "control") == !isnothing(a.control_key), "--control-key is required exactly for --scenario control")
 for path in (a.runtime, a.checkpoint, a.engine, a.binary)
  require_option(ispath(path), "required path missing: $path")
 end
 if mode == "collect" && any(name -> occursin(name, lowercase(a.runtime)), ("4-middle-ground-ai-observer", "goldrush", "heldout"))
  throw(ArgumentError("heldout evaluation maps must not be used for demonstrations"))
 end
 require_option(isfile(a.checkpoint), "a readable checkpoint file is required: $(a.checkpoint)")
 return merge(a, (; gold, wood, output=abspath(a.output), checkpoint=realpath(a.checkpoint),
                  runtime=realpath(a.runtime), engine=realpath(a.engine), binary=realpath(a.binary)))
end

function control_config(key, specs)
 index = findfirst(s -> s["key"] == key && s["kind"] == "owned_actor", specs)
 require_option(!isnothing(index), "--control-key must be an exact owned capability of --race")
 spec = specs[index]
 category = split(key, ':')[2]
 control = obj(; key, category, unit=spec["id"], verb=spec["verb"])
 if category in ("owned-summon", "owned-hero-summon")
  spell = SUMMON_SPELLS[spec["id"]]
  for research in values(MANIFEST["shared"]["spell_research"]), (upgrade, entry) in research
   entry["spell"] == spell || continue
   caster = category == "owned-hero-summon" ? "unit-medivh" : entry["actor"]
   return merge!(control, obj(; spell, upgrade, caster))
  end
  throw(ArgumentError("summoned actor has no native spell research"))
 end
 return control
end

function configure_magic!(config, a, specs)
 spell = a.magic_spell
 status = spell == "spell-slow" || (a.race == "human" && spell == "spell-poison")
 hero = a.race == "human" && spell in ("spell-summon-spiders", "spell-summon-daemon")
 require_option(spell in config["spells"] || status || hero, "focused spell is not available to this race")
 require_option(a.magic_preference != "auto" || any(s -> s["verb"] == "cast-auto" && s["id"] == spell, specs),
                "focused spell has no native cast-auto capability")
 config["magicSpell"] = spell
 config["magicPreference"] = a.magic_preference
 if status
  spider = spell == "spell-slow"
  actor = spider ? "unit-spider" : "unit-scorpion"
  require_option(isnothing(a.magic_actor) || a.magic_actor == actor, "summoned status focus requires its actual summoned actor")
  config["magicActor"] = actor
  config["magicSourceSpell"] = SUMMON_SPELLS[actor]
  config["magicSourceActor"] = !spider ? "unit-conjurer" : a.race == "human" ? "unit-medivh" : "unit-warlock"
 else
  actors = Dict(e["spell"] => e["actor"] for e in values(config["spell_research"]))
  config["magicActor"] = something(a.magic_actor, get(actors, spell, "unit-medivh"))
 end
end

function scenario_config(a)
 config = obj(mode=a.mode, race=a.race, scenario=a.scenario, player=a.seat, enemy=mod(a.seat + 2, 4),
              timeout=a.cycles, effectTimeout=3000, savedCargoPrecondition=a.scenario == "cargo",
              initialGold=a.gold, initialWood=a.wood, startingWorkers=a.starting_workers,
              size=a.size, simulationSeed=mod(a.seed, 2^31))
 merge!(config, MANIFEST["normal_races"][a.race])
 if a.scenario == "match"
  config["startingHall"] = a.starting_hall
  config["startingRoads"] = a.starting_roads
  config["opponentAiType"] = a.opponent_ai
 end
 a.prefix_cycles > 0 && (config["prefixCycles"] = a.prefix_cycles)
 config["research"] = vcat(config["research"], MANIFEST["shared"]["dynamic_research"][a.race])
 config["spell_research"] = MANIFEST["shared"]["spell_research"][a.race]
 specs = capabilities(a.race)
 isnothing(a.control_key) || (config["control"] = control_config(a.control_key, specs))
 isnothing(a.magic_spell) || configure_magic!(config, a, specs)
 filter!(s -> !(s["kind"] in ("actor_order", "owned_actor")), specs)
 for spec in specs
  if startswith(field(spec, "effect_kind", spec["kind"]), "enemy_")
   spec["owner"] = config["enemy"]
  end
 end
 config["capabilities"] = specs
 return config
end

function scenario_inputs(a)
 config = scenario_config(a)
 before = checkpoint_digest(a.checkpoint)
 mkpath(dirname(a.output))
 mkdir(a.output)
 mkdir(joinpath(a.output, "state"))
 return config, before
end

function dispatch(a)
 if a.mode == "combine"
  result = combine(a.reports, a.output)
  println(json_value(delete!(result, "capabilities")))
  return isempty(result["uncovered"]) ? 0 : 1
 elseif a.mode == "repromote"
  println(json_value(repromote(a.reports, a.output)))
  return 0
 end
 config, before = scenario_inputs(a)
 a.scenario == "cancellation" && return run_cancellation(a, config, a.checkpoint, before)
 a.scenario == "control" && return run_control(a, config, a.checkpoint, before)
 println(json_value(run_scenario(a, config, before)))
 return 0
end

function main(argv=ARGS)
 if "--help" in argv || "-h" in argv
  print(USAGE)
  return 0
 end
 try
  return dispatch(parse_options(argv))
 catch err
  err isa Union{ArgumentError,SystemError,Base.IOError,ProcessFailedException} || rethrow()
  println(stderr, "curriculum: ", sprint(showerror, err))
  return 2
 end
end
