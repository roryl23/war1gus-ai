#!/usr/bin/env julia
using War1gusAI

function main(args)
 length(args) in (2, 4) || throw(ArgumentError("usage: julia --project=. export_skirmish.jl HARD.jls NEW_FILE [EASY.jls NORMAL.jls]"))
 easy, normal = length(args) == 4 ? (args[3], args[4]) : (args[1], args[1])
 War1gusAI.export_skirmish!(args[1], args[2]; easy, normal)
 println("Exported skirmish policy to $(args[2])")
end

main(ARGS)
