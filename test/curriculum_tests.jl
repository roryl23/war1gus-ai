include(joinpath(@__DIR__, "..", "competence.jl"))

module CurriculumTests
using Test
using Sockets
import ..Competence
import ..Competence.Curriculum as C
using ..Competence.Curriculum: obj, field, read_json, write_json, json_value, parse_json_object, MANIFEST

function demonstration(cycle, identity; selected=1, stage=nothing, verb=nothing, actor=28)
 header = [5; zeros(Int, 7); 64; 64; 1; 2; zeros(Int, 10)]
 kind = Dict("actor" => 13, "action" => 14, "entity" => 15, "x" => 16, "y" => 17)
 choice = [get(kind, stage, 13); 1; zeros(Int, 10); Int(stage in (nothing, "actor"))]
 state = [header; zeros(Int, 19 + 13); choice]
 record = obj(; type="war1gus-ai.demonstration", cycle, demonstration_id=identity, state, selected)
 if !isnothing(stage)
  record["stage"] = stage
  record["command"] = obj(; actor, verb)
 end
 return record
end

@testset "Curriculum" begin
 include("curriculum/cli.jl")
 include("curriculum/maps.jl")
 include("curriculum/evidence.jl")
 include("curriculum/promotion.jl")
 include("curriculum/prepared.jl")
 include("curriculum/teacher.jl")
 include("curriculum/progress.jl")
 include("curriculum/league.jl")
end
end
