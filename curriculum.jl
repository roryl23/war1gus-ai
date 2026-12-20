#!/usr/bin/env julia
# Standalone tooling: collecting and auditing observations needs no Flux or CUDA.
module Curriculum
using Random, SHA, Sockets

const PACKAGE = @__DIR__
const ROOT = abspath(joinpath(PACKAGE, "..", "..", ".."))
const NATIVE_INIT_SEED = Int(0x87654321) # Stratagus InitSyncRand
const RESEARCH_SNAPSHOT_CADENCE = 128 # curriculum.lua research observations

include("tools/json.jl")
include("tools/process.jl")
const MANIFEST = read_json(joinpath(PACKAGE, "capabilities.json"))
obj(; kwargs...) = Dict{String,Any}(String(k) => v for (k, v) in kwargs)
field(d, k, default=nothing) = isnothing(d) ? default : get(d, k, default)

include("tools/curriculum/capabilities.jl")
include("tools/curriculum/maps.jl")
include("tools/curriculum/evidence.jl")
include("tools/curriculum/promotion.jl")
include("tools/curriculum/runtime.jl")
include("tools/curriculum/prepared.jl")
include("tools/curriculum/cli.jl")
include("tools/curriculum/progress.jl")
include("tools/curriculum/league.jl")
end

if abspath(PROGRAM_FILE) == @__FILE__
 exit(Curriculum.main())
end
