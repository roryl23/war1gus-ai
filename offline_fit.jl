#!/usr/bin/env julia
using War1gusAI

function main(args)
 length(args) >= 3 || throw(ArgumentError(
  "usage: julia --project=. offline_fit.jl DEMONSTRATIONS.jsonl[.zst]|CACHE.w1replay.zst CURRENT_CHECKPOINT.jls NEW_OUTPUT_CHECKPOINT.jls [--epochs N] [--batch-size N] [--seed N] [--learning-rate FLOAT] [--final-learning-rate FLOAT] [--heldout-fraction FLOAT] [--normalize-inputs true|false] [--wait-stride N] [--wait-share FLOAT] [--game-split true|false] [--position-only true|false] [--update-fraction FLOAT]"))
 options = Dict{String,String}()
 length(args) % 2 == 1 || throw(ArgumentError("options require a value"))
 for index in 4:2:length(args)
  name = args[index]
  name in ("--epochs", "--batch-size", "--seed", "--learning-rate", "--final-learning-rate",
           "--heldout-fraction", "--normalize-inputs", "--wait-stride", "--wait-share",
           "--game-split", "--position-only", "--update-fraction") ||
   throw(ArgumentError("unknown option $name"))
  haskey(options, name) && throw(ArgumentError("duplicate option $name"))
  options[name] = args[index+1]
 end
 initial_rate = get(options, "--learning-rate", "0.001")
 result = War1gusAI.fit_demonstrations!(args[1], args[2], args[3];
  epochs=parse(Int, get(options, "--epochs", "3")),
  batch_size=parse(Int, get(options, "--batch-size", "32")),
  seed=parse(Int, get(options, "--seed", string(War1gusAI.DEFAULT_RANDOM_SEED))),
  learning_rate=parse(Float32, initial_rate),
  final_learning_rate=parse(Float32, get(options, "--final-learning-rate", initial_rate)),
  normalize_inputs=parse(Bool, get(options, "--normalize-inputs", "false")),
  holdout_from=parse(Bool, get(options, "--game-split", "false")) ? 1 : nothing,
  position_only=parse(Bool, get(options, "--position-only", "false")),
  update_fraction=parse(Float32, get(options, "--update-fraction", "1")),
  wait_stride=parse(Int, get(options, "--wait-stride", "1")),
  wait_share=parse(Float64, get(options, "--wait-share", "0.5")),
  heldout_fraction=parse(Float64, get(options, "--heldout-fraction", "0.1")))
 println("Training examples=$(result.train_count) heldout=$(result.heldout_count) source_ppo_updates=$(result.source_update_count)")
 println("Initial heldout loss=$(result.before.loss) accuracy=$(result.before.accuracy)")
 for epoch in result.epochs
  println("Epoch $(epoch.epoch) train loss=$(epoch.train.loss) accuracy=$(epoch.train.accuracy) heldout loss=$(epoch.heldout.loss) accuracy=$(epoch.heldout.accuracy)")
 end
 if result.update_fraction != 1f0
  println("Saved fraction=$(result.update_fraction) heldout loss=$(result.output_heldout.loss) accuracy=$(result.output_heldout.accuracy)")
 end
 println("Saved unpromoted learned policy: $(result.output)")
end

main(ARGS)
