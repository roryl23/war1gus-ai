@testset "Packed training replay preserves labels, states and game boundaries" begin
 mktempdir() do root
  raw = joinpath(root, "first.jsonl")
  compressed = joinpath(root, "second.jsonl.zst")
  replay = joinpath(root, "both.w1replay.zst")
  function row(cycle, kind, selected)
   state = v5_state(; cycle, own_loss=-50, candidates=[v5_candidate(),
    v5_candidate(; kind, actor=1, auxiliary=0x80000001, actor_mask=kind == 13 ? 1 : 0)])
   command = kind == 13 && selected == 0 ? nothing :
    (verb="build-at", argument=(type="unit-atelier-é", x=20, y=40))
   War1gusAI._event_line("war1gus-ai.demonstration", 0.0, (; state, selected, command))
  end
  compress(path, data) = run(pipeline(`zstd -q --check -c`; stdin=IOBuffer(data), stdout=path))
  write(raw, join([row(10, 13, 0), row(15, 13, 0), row(20, 13, 1), row(25, 14, 1),
                   row(30, 16, 0), row(35, 17, 1)], '\n'))
  compress(compressed, join([row(40, 13, 0), row(45, 13, 0), row(50, 15, 1)], '\n'))
  sources = [raw, compressed]
  report = War1gusAI.write_replay(sources, replay)
  @test (report.games, report.samples) == (2, 9)
  @test_throws ArgumentError War1gusAI.write_replay([raw], replay)
  fields(s) = (s.observation.header, s.observation.entities, s.observation.candidates,
   s.selected, s.stage, s.command_verb, s.command_identity)
  @test fields.(War1gusAI.read_demonstrations(replay)) == fields.(War1gusAI.read_demonstrations(sources))
  cycles(paths) = [s.observation.header[4] for s in War1gusAI.read_demonstrations(paths; wait_stride=3)]
  @test cycles([replay, compressed]) == [10, 20, 25, 30, 35, 40, 50, 40, 50]
  # A historical shard must never be held out, nor may successive stages
  # from a held-out game appear in training after Wait thinning.
  old = joinpath(root, "previous.jsonl")
  write(old, row(1, 13, 1))
  starts = Int[]
  samples = War1gusAI._read_demonstrations([old, replay], 3, starts, 2)
  for seed in (1, 8, 12)
   train, validation, heldout = War1gusAI._game_partition(samples, starts, MersenneTwister(seed), 0.5)
   expected = ([10, 20, 25, 30, 35], [40, 50])
   @test [s.observation.header[4] for s in validation] == expected[only(heldout)]
   @test [s.observation.header[4] for s in train] == [1; expected[3-only(heldout)]]
  end
  @test_throws ArgumentError War1gusAI._game_partition(samples, [1], MersenneTwister(8), 0.2)

  bad = joinpath(root, "bad.w1replay.zst")
  @test_throws ArgumentError War1gusAI.write_replay(String[], bad)
  write(raw, "{}\n")
  @test_throws ArgumentError War1gusAI.write_replay([compressed, raw], bad)
  write(raw, row(20, 13, 2))
  @test_throws ArgumentError War1gusAI.write_replay([compressed, raw], bad)
  @test !ispath(bad)

  # A truncated frame must fail even if all the records reached the reader.
  write(bad, read(replay)[1:end-1])
  @test_throws Union{EOFError,ProcessFailedException} War1gusAI.read_demonstrations(bad)
  # Recompress malformed logical records with a valid zstd checksum.
  payload = War1gusAI.read_artifact(read, replay)
  compress(bad, payload[1:end-1])
  @test_throws EOFError War1gusAI.read_demonstrations(bad)
  compress(bad, vcat(payload, UInt8(0)))
  @test_throws ArgumentError War1gusAI.read_demonstrations(bad)
  # Version, first state length, selection and final non-actor verb mask.
  for bytes in (5:8, 22:25, 26:27, length(payload)-4:length(payload)-1)
   broken = copy(payload)
   broken[bytes] .= 0xff
   compress(bad, broken)
   @test_throws ArgumentError War1gusAI.read_demonstrations(bad)
  end
 end
end
