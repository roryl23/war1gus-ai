@testset "Reject invalid collection options before launching or creating output" begin
 mktempdir() do dir
  output = joinpath(dir, "unused")
  readable = joinpath(dir, "checkpoint.bin")
  write(readable, "private test input")
  function reject(args, reason)
   diagnostic = joinpath(dir, "stderr")
   status = open(diagnostic, "w") do log
    redirect_stderr(log) do
     C.main([args; "--output"; output])
    end
   end
   @test status == 2
   @test occursin(reason, read(diagnostic, String))
   @test !ispath(output)
  end
  for (mode, scenario) in (("evaluate", "economy"), ("collect", "economy"), ("repromote", "match"), ("combine", "match"))
   reject([mode, "--scenario", scenario, "--opponent-ai", "passive"], "passive requires collect or evaluate --scenario match")
   reject([mode, "--scenario", scenario, "--starting-hall=0", "--starting-roads=0"], "--starting-hall requires collect or evaluate --scenario match")
   reject([mode, "--scenario", scenario, "--difficulty=easy"], "--difficulty requires evaluate --scenario match")
  end
  reject(["collect", "--scenario=match", "--difficulty=normal"], "--difficulty requires evaluate --scenario match")
  reject(["evaluate", "--scenario=match", "--difficulty=fast"], "--difficulty must be easy, normal or hard")
  reject(["collect", "--scenario=match", "--starting-hall=2"], "--starting-hall must be 0 or 1")
  reject(["evaluate", "--scenario=match", "--starting-hall=0"], "--starting-hall 0 requires --starting-roads 0")
  common = ["--cycles", "256", "--race", "human", "--seat", "0", "--seed", "5301", "--runtime", dir,
            "--engine", readable, "--binary", readable, "--reports", readable]
  for (mode, scenario, threshold, reason) in (
    ("evaluate", "match", "8", "positive values require collect --scenario match"),
    ("collect", "economy", "8", "positive values require collect --scenario match"),
    ("collect", "match", "-1", "--prefix-cycles must be >=0"),
    ("collect", "match", "256", "--prefix-cycles must be below --cycles"),
    ("combine", "match", "8", "positive values require collect --scenario match"),
    ("repromote", "match", "8", "positive values require collect --scenario match"))
   reject([mode; "--scenario"; scenario; "--prefix-cycles"; threshold; common; "--checkpoint"; readable], reason)
  end
  for (path, reason) in ((joinpath(dir, "missing.bin"), "required path missing"), (dir, "readable checkpoint file"))
   reject(["collect"; "--scenario"; "match"; "--prefix-cycles"; "8"; common; "--checkpoint"; path], reason)
  end
  args = ["collect"; common; "--checkpoint"; readable; "--output"; output]
  passive = C.parse_options(["evaluate"; args[2:end]; "--scenario=match"; "--opponent-ai=passive"])
  @test C.scenario_config(passive)["opponentAiType"] == "passive"
  @test passive.prefix_cycles == 0
  @test isnothing(passive.difficulty)
  @test C.scenario_config(passive)["startingHall"] == 1
  workers = [args[2:end]; "--scenario=match"; "--starting-workers=1"; "--starting-hall"; "0"; "--starting-roads=0"]
  @test C.scenario_config(C.parse_options(["collect"; workers]))["startingHall"] == 0
  for level in ("easy", "normal", "hard")
   paced = C.parse_options(["evaluate"; workers; "--difficulty"; level])
   @test paced.difficulty == level
   config = C.scenario_config(paced)
   @test config["startingHall"] == config["startingRoads"] == 0
   @test config["startingWorkers"] == 1
   @test config["opponentAiType"] == "classic"
  end
  magic = C.scenario_config(C.parse_options([args; "--scenario=magic"; "--magic-spell"; "spell-slow"]))
  @test magic["magicActor"] == "unit-spider"
  @test magic["magicSourceActor"] == "unit-medivh"
  control = C.scenario_config(C.parse_options([args; "--scenario"; "control"; "--control-key"; "human:owned-hero-summon:unit-daemon:move"]))
  @test control["control"]["caster"] == "unit-medivh"
  @test control["control"]["upgrade"] == "upgrade-daemon"
 end
end

@testset "Interrupted compression cannot replace an existing log or publish a partial report" begin
 mktempdir() do root
  log = joinpath(root, "engine.log")
  archive = log * ".zst"
  write(log, "native receipt\n")
  @test_throws ArgumentError C.write_artifact(archive) do io
   write(io, "incomplete")
   throw(ArgumentError("invalid final event"))
  end
  @test readdir(root) == ["engine.log"]
  C.pack_log(log)
  @test C.read_artifact(io -> read(io, String), archive) == "native receipt\n"
  write(log, "another game\n")
  @test_throws ArgumentError C.pack_log(log)
  @test read(log, String) == "another game\n"
  @test C.read_artifact(io -> read(io, String), archive) == "native receipt\n"
 end
end

@testset "Historical reports and mixed diagnostics" begin
 events = C.parse_events(["engine starting", "{truncated", "{}", raw"""{"type":"step","path":"caf\u00e9/\ud834\udd1e","words":[4294967295,0,true,null]}"""])
 @test only(events)["path"] == "café/\U0001d11e"
 @test parse_json_object(json_value(only(events))) == only(events)
 @test_throws ArgumentError parse_json_object(raw"""{"invalid":"\ud800"}""")
 @test parse_json_object(raw"""{"a":["","λ\u03bc\nz",0,4294967295,0.5,12e-2,-3]}""")["a"] ==
       Any["", "λμ\nz", 0, 4294967295, 0.5, 0.12, -3]
 for invalid in ("00", "01", "2x", "3.", "4e", "5e+")
  @test_throws ArgumentError parse_json_object("{\"number\":$invalid}")
 end
 @test_throws OverflowError parse_json_object("{\"number\":$(big(typemax(Int)) + 1)}")
 @test json_value([typemin(Int), typemax(Int)]) == "[$(typemin(Int)),$(typemax(Int))]"
end
