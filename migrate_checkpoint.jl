#!/usr/bin/env julia
using War1gusAI

function main(args)
 length(args) == 2 || throw(ArgumentError("usage: julia --project=. migrate_checkpoint.jl SOURCE_V4_V5_V6_OR_V7.jls OUTPUT_V8.jls"))
 result = War1gusAI.migrate_checkpoint!(args[1], args[2])
 println("Migrated v$(result.source_version) source (PPO updates $(result.source_update_count)) to $(result.destination); source untouched")
 if !result.inference_parity
  println(stderr, "Warning: migration is a weight warm-start, not inference-preserving: numeric entity IDs/references and changed goal encoding are discarded.")
 end
end

main(ARGS)
