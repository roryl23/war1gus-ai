using Sockets
using Flux
using Serialization

function append_u32_be!(bytes::Vector{UInt8}, value::UInt32)
 append!(bytes, UInt8[(value>>24)&0xff, (value>>16)&0xff, (value>>8)&0xff, value&0xff])
 return bytes
end

function v5_entity(; slot=1, relation=1, role=1, x=20, y=20, hp=60, max_hp=60, gold_cost=400, wood_cost=0,
 resource=0, argument=0, goal=0, target_x=0, target_y=0)
 return UInt32[slot, 0x1234+slot, relation, role, x, y, hp, max_hp, gold_cost, wood_cost, 0, 0, 1, 4,
  resource, argument, goal, target_x, target_y]
end

function v5_candidate(; kind=0, actor=0, target=0, auxiliary=0, x=0, y=0, group_size=0, verb=0, gold=0, wood=0, ready=0, bootstrap=0, actor_mask=0)
 return UInt32[kind, actor, target, auxiliary, x, y, group_size, verb, gold, wood, ready, reinterpret(UInt32, Int32(bootstrap)), actor_mask]
end

function v5_state(
 ;
 player=0,
 cycle=100,
 entities=Vector{UInt32}[v5_entity()],
 candidates=Vector{UInt32}[v5_candidate()],
 enemy_progress=0,
 own_loss=0,
 time_reward=0,
 terminal_reward=0,
)
 entity_records = isempty(entities) ? UInt32[] : reduce(vcat, entities)
 candidate_records = isempty(candidates) ? UInt32[] : reduce(vcat, candidates)
 header = UInt32[
  5, player, 0, cycle, 500, 500, 20, 4, 128, 128, length(entities), length(candidates),
  1_000, 1_000, 500, 500, 0, 0,
  reinterpret(UInt32, Int32(enemy_progress)), reinterpret(UInt32, Int32(own_loss)),
  reinterpret(UInt32, Int32(time_reward)), reinterpret(UInt32, Int32(terminal_reward)),
 ]
 return vcat(header, entity_records, candidate_records)
end

function processor_frame(
 prefix::Char,
 sequence::UInt32,
 reward::Int32,
 state::Vector{UInt32};
 candidate_count=Int(state[12]),
)
 bytes = UInt8[prefix]
 append_u32_be!(bytes, sequence)
 append_u32_be!(bytes, reinterpret(UInt32, reward))
 append_u32_be!(bytes, UInt32(length(state)))
 append_u32_be!(bytes, UInt32(candidate_count))
 foreach(value -> append_u32_be!(bytes, value), state)
 return bytes
end

@testset "v5 variable binary framing" begin
 @test isnothing(War1gusAI.validate_init_frame(UInt8['I', 5]))
 @test_throws ArgumentError War1gusAI.validate_init_frame(UInt8['I', 4])
 @test_throws ArgumentError War1gusAI.validate_init_frame(UInt8['I', 5, 0])
 @test_throws ArgumentError War1gusAI.validate_init_frame(UInt8['S', 5])

 entities = Vector{UInt32}[v5_entity(slot=1), v5_entity(slot=2, relation=2, role=3, hp=45)]
 candidates = Vector{UInt32}[v5_candidate(), v5_candidate(kind=6, actor=1, target=2, gold=12, bootstrap=250)]
 state = v5_state(player=2, cycle=0x01020304, entities=entities, candidates=candidates, enemy_progress=90, own_loss=-20, time_reward=-1)
 bytes = processor_frame('S', UInt32(0x01020304), Int32(-100), state)[2:end]
 frame = War1gusAI.decode_step_frame(IOBuffer(bytes), UInt8('S'))
 @test frame.sequence == UInt32(0x01020304)
 @test frame.reward == Int32(-100)
 @test frame.state == state
 @test frame.candidate_count == 2
 @test length(state) == War1gusAI.STATE_HEADER_WORDS + 2 * War1gusAI.ENTITY_WORDS + 2 * War1gusAI.CANDIDATE_WORDS
 @test Tuple(state[23:41]) == Tuple(entities[1])
 @test Tuple(state[42:60]) == Tuple(entities[2])
 @test War1gusAI.parse_state(state).entities[2].words == Tuple(entities[2])
 output = IOBuffer()
 War1gusAI.write_u32_be(output, UInt32(0x0102abff))
 @test take!(output) == UInt8[0x01, 0x02, 0xab, 0xff]
 @test War1gusAI.reward_components(state) == (enemy_progress=90.0f0, own_loss=-20.0f0, time=-1.0f0, terminal_component=0.0f0)

 many_candidates = Vector{UInt32}[v5_candidate()]
 append!(many_candidates, [v5_candidate(kind=7, actor=1, x=index, bootstrap=index) for index in 1:299])
 many = v5_state(entities=Vector{UInt32}[v5_entity()], candidates=many_candidates)
 @test War1gusAI.decode_step_frame(IOBuffer(processor_frame('S', UInt32(1), Int32(0), many)[2:end]), UInt8('S')).candidate_count == 300
 large_entities = Vector{UInt32}[v5_entity(slot=index) for index in 1:5_000]
 large_state = v5_state(entities=large_entities, candidates=Vector{UInt32}[v5_candidate()])
 @test War1gusAI.decode_step_frame(IOBuffer(processor_frame('S', UInt32(2), Int32(0), large_state)[2:end]), UInt8('S')).candidate_count == 1

 terminal = v5_state(entities=entities, candidates=Vector{UInt32}[], terminal_reward=1_000)
 terminal_frame = War1gusAI.decode_step_frame(IOBuffer(processor_frame('E', UInt32(2), Int32(1_000), terminal)[2:end]), UInt8('E'))
 @test terminal_frame.candidate_count == 0
 @test War1gusAI.parse_state(terminal; terminal=true).candidates == War1gusAI.CandidateObservation[]

 @test_throws ArgumentError War1gusAI.decode_step_frame(IOBuffer(processor_frame('S', UInt32(0), Int32(0), state; candidate_count=1)[2:end]), UInt8('S'))
 @test_throws ArgumentError War1gusAI.decode_step_frame(IOBuffer(processor_frame('S', UInt32(0), Int32(0), terminal)[2:end]), UInt8('S'))
 @test_throws ArgumentError War1gusAI.decode_step_frame(IOBuffer(processor_frame('E', UInt32(0), Int32(0), state)[2:end]), UInt8('E'))
 @test War1gusAI.decode_step_frame(IOBuffer(bytes[1:end-1]), UInt8('S')) === nothing
 @test_throws ArgumentError War1gusAI.decode_step_frame(IOBuffer(bytes), UInt8('X'))

 malformed = copy(state)
 malformed[1] = 4
 @test_throws ArgumentError War1gusAI.decode_step_frame(IOBuffer(processor_frame('S', UInt32(0), Int32(0), malformed)[2:end]), UInt8('S'))
 oversized = copy(state)
 oversized[12] = UInt32(513)
 @test_throws ArgumentError War1gusAI.parse_state(oversized)

 stale = copy(state)
 stale[1] = UInt32(4)
 @test_throws ArgumentError War1gusAI.parse_state(stale)
 @test_throws ArgumentError War1gusAI.decode_step_frame(
  IOBuffer(processor_frame('S', UInt32(0), Int32(0), stale)[2:end]), UInt8('S'))
 @test_throws ArgumentError War1gusAI.parse_state(state[1:end-1])
 malformed_mask = copy(state)
 malformed_mask[end] = UInt32(1)
 @test_throws ArgumentError War1gusAI.parse_state(malformed_mask)
end

@testset "v5 malformed semantic intent" begin
 valid = v5_state(entities=[v5_entity(resource=2, argument=0x80000001, goal=1, target_x=128, target_y=128)])
 @test length(War1gusAI.parse_state(valid).entities) == 1
 for entity in (
  v5_entity(resource=3),
  v5_entity(goal=2),
  v5_entity(target_x=1),
  v5_entity(target_y=1),
  v5_entity(target_x=1025, target_y=1),
  v5_entity(target_x=1, target_y=1025),
 )
  @test_throws ArgumentError War1gusAI.parse_state(v5_state(entities=[entity]))
 end
 @test_throws ArgumentError War1gusAI.parse_state(valid[1:end-1])
 malformed = copy(valid)
 malformed[23+14] = UInt32(3)
 @test_throws ArgumentError War1gusAI.decode_step_frame(
  IOBuffer(processor_frame('S', UInt32(0), Int32(0), malformed)[2:end]), UInt8('S'))
end

@testset "fragmented and truncated TCP state payloads" begin
 server = listen(ip"127.0.0.1", 0)
 port = Int(getsockname(server)[2])
 state = v5_state(player=0x01020304,
  entities=Vector{UInt32}[v5_entity(slot=1), v5_entity(slot=2)],
  candidates=Vector{UInt32}[v5_candidate(), v5_candidate(kind=7, actor=1, x=300)],)
 bytes = processor_frame('S', UInt32(0x12345678), Int32(-100), state)[2:end]
 try
  for truncated in (false, true)
   client = connect(ip"127.0.0.1", port)
   receiver = accept(server)
   decoding = @async War1gusAI.decode_step_frame(receiver, UInt8('S'))
   try
    end_index = truncated ? length(bytes) - 3 : length(bytes)
    for part in (1:3, 4:17, 18:26, 27:65, 66:end_index)
     write(client, @view bytes[part])
     flush(client)
     yield()
    end
    if truncated
     close(client)
     @test fetch(decoding) === nothing
    else
     frame = fetch(decoding)
     @test frame.sequence == UInt32(0x12345678)
     @test frame.reward == Int32(-100)
     @test frame.state == state
    end
   finally
    isopen(client) && close(client)
    isopen(receiver) && close(receiver)
    wait(decoding)
   end
  end
 finally
  isopen(server) && close(server)
 end
end

@testset "v5 server emits a u32 candidate index" begin
 server = listen(ip"127.0.0.1", 0)
 port = Int(getsockname(server)[2])
 trainer = War1gusAI.create_trainer(checkpoint_path=tempname(), seed=7)
 sessions = Dict{UInt32,War1gusAI.ClientSession}()
 sessions_lock = ReentrantLock()
 completed = Set{UInt32}()
 handler = @async War1gusAI.handle_client(accept(server), trainer, sessions, sessions_lock, completed)
 client = connect(ip"127.0.0.1", port)
 candidates = Vector{UInt32}[v5_candidate()]
 append!(candidates, [v5_candidate(kind=7, actor=1, x=index, bootstrap=index == 299 ? 1_000_000 : 0) for index in 1:299])
 state = v5_state(player=5, candidates=candidates)
 try
  write(client, UInt8['I', 5])
  write(client, processor_frame('S', UInt32(0), Int32(0), state))
  flush(client)
  response = War1gusAI.decode_u32_be(War1gusAI.read_exact(client, 4)::Vector{UInt8}, 1)
  @test response == UInt32(299)
  @test response > UInt32(255)

  terminal = v5_state(player=5, candidates=Vector{UInt32}[], terminal_reward=1_000)
  write(client, processor_frame('E', UInt32(1), Int32(1_000), terminal))
  flush(client)
  wait(handler)
  @test UInt32(5) in completed

  bad_handler = @async War1gusAI.handle_client(accept(server), trainer, sessions, sessions_lock, completed)
  bad_client = connect(ip"127.0.0.1", port)
  try
   malformed = processor_frame('S', UInt32(0), Int32(0), state; candidate_count=1)
   write(bad_client, UInt8['I', 5])
   write(bad_client, @view malformed[1:1+16+4*War1gusAI.STATE_HEADER_WORDS])
   flush(bad_client)
   closed_promptly = timedwait(() -> istaskdone(bad_handler), 2) == :ok
   @test closed_promptly
   if closed_promptly
    @test eof(bad_client)
   end
  finally
   isopen(bad_client) && close(bad_client)
   wait(bad_handler)
  end
 finally
  isopen(client) && close(client)
  isopen(server) && close(server)
 end
end

@testset "A teacher wait only labels cancellation-only actor menus" begin
 observation = War1gusAI.parse_state(v5_state(entities=[v5_entity(), v5_entity(slot=3)],
  candidates=[v5_candidate(), v5_candidate(kind=13, actor=1, actor_mask=0x42),
              v5_candidate(kind=13, actor=2, actor_mask=0x40),
              v5_candidate(kind=13, actor=1, actor_mask=0x02)]))
 sample = (; observation, stage="actor", selected=0)
 example = only(War1gusAI._backout_examples([sample]))
 @test example.selected == 0
 menu = example.observation
 @test menu.entities == observation.entities
 @test menu.header[12] == length(menu.candidates) == 2
 @test first(menu.candidates) == first(observation.candidates)
 @test only(menu.candidates[2:end]).words[[1, 2, 8]] == (14, 2, 7)
 @test isempty(War1gusAI._backout_examples([merge(sample, (selected=1,)), merge(sample, (stage="action",))]))
end

@testset "server modes include launcher league environment" begin
 @test War1gusAI.parse_server_args(["--host", "0.0.0.0", "--port", "49100", "--train"]) ==
       ("0.0.0.0", 49100, War1gusAI.MODE_TRAIN, nothing)
 @test War1gusAI.parse_server_args(["--league-train"]) ==
       (War1gusAI.DEFAULT_HOST, War1gusAI.DEFAULT_PORT, War1gusAI.MODE_LEAGUE, nothing)
 @test War1gusAI.parse_server_args(["--league-evaluate"]) ==
       (War1gusAI.DEFAULT_HOST, War1gusAI.DEFAULT_PORT, War1gusAI.MODE_LEAGUE_EVALUATE, nothing)
 configured = withenv("WAR1GUS_AI_MODE" => "league-train") do
  War1gusAI.parse_server_args(String[])
 end
 evaluation = withenv("WAR1GUS_AI_MODE" => "league-evaluate") do
  War1gusAI.parse_server_args(String[])
 end
 command_override = withenv("WAR1GUS_AI_MODE" => "league-train") do
  War1gusAI.parse_server_args(["--league-evaluate"])
 end
 restart_override = withenv("WAR1GUS_AI_MODE" => "reset-train") do
  War1gusAI.parse_server_args(["--train"])
 end
 selected_seed = withenv("WAR1GUS_AI_SEED" => "73") do
  War1gusAI.training_seed_from_environment()
 end
 checkpoint_path = joinpath(tempdir(), "shared-ppo.jls")
 configured_checkpoint = withenv("WAR1GUS_AI_CHECKPOINT" => checkpoint_path) do
  War1gusAI.default_checkpoint_path()
 end
 @test selected_seed == 73
 @test configured == (War1gusAI.DEFAULT_HOST, War1gusAI.DEFAULT_PORT, War1gusAI.MODE_LEAGUE, nothing)
 @test evaluation == (War1gusAI.DEFAULT_HOST, War1gusAI.DEFAULT_PORT, War1gusAI.MODE_LEAGUE_EVALUATE, nothing)
 @test configured_checkpoint == checkpoint_path
 @test command_override == evaluation
 @test restart_override == (War1gusAI.DEFAULT_HOST, War1gusAI.DEFAULT_PORT, War1gusAI.MODE_TRAIN, nothing)
end

@testset "skirmish is an exclusive server mode" begin
 withenv("WAR1GUS_AI_MODE" => nothing, "WAR1GUS_AI_EVAL_TRAINING_MIXTURE" => nothing) do
  @test War1gusAI.parse_server_args(["--port=49300", "--skirmish", "--host", "localhost"]) ==
        ("localhost", 49300, War1gusAI.MODE_SKIRMISH, "hard")
  for level in ("easy", "normal", "hard")
   @test War1gusAI.parse_server_args(["--skirmish=$level"])[3:4] == (War1gusAI.MODE_SKIRMISH, level)
  end
  @test_throws ArgumentError War1gusAI.parse_server_args(["--skirmish", "--skirmish=easy"])
  @test_throws ArgumentError War1gusAI.parse_server_args(["--skirmish="])
  @test_throws ArgumentError War1gusAI.parse_server_args(["--skirmish=expert"])
  @test_throws ArgumentError War1gusAI.create_trainer(mode=War1gusAI.MODE_TRAIN, profile="easy")
  @test_throws ArgumentError War1gusAI.parse_server_args(["--reset-train", "--host", "--skirmish"])
  for mode in ("train", "reset-train", "league-train", "league-evaluate")
   @test_throws ArgumentError War1gusAI.parse_server_args(["--skirmish", "--$mode"])
   @test_throws ArgumentError War1gusAI.parse_server_args(["--$mode", "--skirmish"])
   withenv("WAR1GUS_AI_MODE" => mode) do
    @test_throws ArgumentError War1gusAI.parse_server_args(["--skirmish"])
   end
  end
  withenv("WAR1GUS_AI_EVAL_TRAINING_MIXTURE" => "1") do
   @test_throws ArgumentError War1gusAI.parse_server_args(["--skirmish"])
  end
 end
end

@testset "checked model-only skirmish export and gameplay" begin
 mktempdir() do directory
  withenv("XDG_STATE_HOME" => directory, "WAR1GUS_AI_CHECKPOINT" => nothing,
          "WAR1GUS_AI_READ_ONLY" => "0", "WAR1GUS_AI_MODE" => nothing) do
   # Place a different, valid policy exactly where ordinary inference would look.
   source = War1gusAI.default_checkpoint_path()
   original = War1gusAI.create_trainer(checkpoint_path=source, seed=19)
   policy = original.policy
   policy.value_head.layers[2].bias[1] = 1.0f0
   War1gusAI.save_policy_checkpoint!(source, policy, original.optimizer_state, 42)
   snapshot = read(source)
   state = v5_state(entities=[v5_entity(), v5_entity(slot=2, relation=2, role=3)],
    candidates=[v5_candidate(), v5_candidate(kind=6, actor=1, target=2), v5_candidate(kind=7, actor=1, x=49)])
   destination = joinpath(directory, "policy.w1policy")
   second = joinpath(directory, "second.w1policy")
   War1gusAI.export_skirmish!(source, destination)
   War1gusAI.export_skirmish!(source, second)
   bytes = read(destination)
   @test bytes == read(second)
   hard_end = length(War1gusAI.SKIRMISH_HEADER) + sum(sizeof, Flux.trainables(policy))
   @test length(bytes) == hard_end + 2 * (sizeof(policy.score_head.layers[2].weight) + 7 * sizeof(policy.candidate_encoder.bias))
   @test bytes[hard_end-3:hard_end] == UInt8[0, 0, 0x80, 0x3f] # last bias, Float32(1), little endian
   @test_throws ArgumentError War1gusAI.export_skirmish!(source, source)
   @test_throws ArgumentError War1gusAI.export_skirmish!(source, destination)

   restored = War1gusAI.create_policy(seed=51)
   War1gusAI._read_skirmish_policy!(restored, bytes)
   @test Flux.state(restored) == Flux.state(policy)
   @test War1gusAI.candidate_scores(restored, state) == War1gusAI.candidate_scores(policy, state)
   @test War1gusAI.value_estimate(restored, state) == War1gusAI.value_estimate(policy, state)
   for invalid in (UInt8[], bytes[1:end-1], [bytes; 0x00])
    @test_throws ArgumentError War1gusAI._read_skirmish_policy!(restored, invalid)
   end
   for index in (1, 9, 13) # magic, format, checkpoint version
    invalid = copy(bytes)
    invalid[index] ⊻= 0x01
    @test_throws ArgumentError War1gusAI._read_skirmish_policy!(restored, invalid)
   end
   invalid = copy(bytes)
   invalid[end-3:end] = UInt8[0, 0, 0x80, 0x7f]
   @test_throws ArgumentError War1gusAI._read_skirmish_policy!(restored, invalid)

   profiles = joinpath(directory, "profiles.w1policy")
   easy, normal = joinpath(directory, "easy.jls"), joinpath(directory, "normal.jls")
   alternate = deepcopy(policy)
   for (i, path) in enumerate((easy, normal))
    alternate.score_head.layers[2].weight .= Float32(i)
    for (j, column) in enumerate(War1gusAI._input_weights(alternate, War1gusAI._PROFILE_COLUMNS))
     column .= -Float32(10i + j)
    end
    War1gusAI.save_policy_checkpoint!(path, alternate, original.optimizer_state, 42)
   end
   War1gusAI.export_skirmish!(source, profiles; easy, normal)
   for (profile, file) in (("easy", easy), ("normal", normal), ("hard", source))
    War1gusAI._read_skirmish_policy!(restored, read(profiles), profile)
    @test Flux.state(restored) == open(deserialize, file).model_state
   end
   bad = joinpath(directory, "bad-bundle")
   for shared in (alternate.entity_encoder.bias, view(alternate.candidate_encoder.weight, :, War1gusAI.ECONOMY_COLUMNS[1]))
    previous = shared[1]
    shared[1] += 1f0
    War1gusAI.save_policy_checkpoint!(easy, alternate, original.optimizer_state, 42)
    @test_throws ArgumentError War1gusAI.export_skirmish!(source, bad; easy, normal)
    @test !ispath(bad)
    shared[1] = previous
   end

   ordinary = War1gusAI.create_trainer()
   @test Flux.state(ordinary.policy) == Flux.state(policy)
   bundled = cd(directory) do
    War1gusAI.create_trainer(mode=War1gusAI.MODE_SKIRMISH)
   end
   asset = read(joinpath(@__DIR__, "..", "src", "skirmish.w1policy"))
   War1gusAI._read_skirmish_policy!(restored, asset)
   @test Flux.state(bundled.policy) == Flux.state(restored)
   @test Flux.state(bundled.policy) != Flux.state(policy)
   @test Flux.state(bundled.policy) != Flux.state(War1gusAI.create_policy())
   override = withenv("WAR1GUS_AI_CHECKPOINT" => source) do
    War1gusAI.create_trainer(mode=War1gusAI.MODE_SKIRMISH)
   end
   @test override.update_count == 42
   @test Flux.state(override.policy) == Flux.state(policy)
   for trainer in (bundled, override)
    @test trainer.read_only && !War1gusAI.is_training(trainer)
    @test isnothing(trainer.optimizer_state)
    session = War1gusAI.ClientSession()
    expected = War1gusAI.select_action(trainer.policy, state)
    for sequence in 0:2
     @test War1gusAI.process_step!(trainer, session, UInt32(sequence), Int32(100), state) == expected
    end
    terminal = v5_state(candidates=Vector{UInt32}[], terminal_reward=1_000)
    @test War1gusAI.process_terminal!(trainer, session, UInt32(3), Int32(1_000), terminal)
    @test session.submitted_steps == 0 && isempty(trainer.pending_fragments)
    War1gusAI.save_checkpoint!(trainer)
   end
   @test read(source) == snapshot
   @test readdir(dirname(source)) == [basename(source)]

   stale = joinpath(directory, "old.jls")
   serialize(stale, merge(deserialize(source), (version=7,)))
   corrupt = joinpath(directory, "corrupt.jls")
   write(corrupt, UInt8[])
   nonfinite = joinpath(directory, "nonfinite.jls")
   policy.entity_encoder.weight[1] = NaN32
   War1gusAI.save_policy_checkpoint!(nonfinite, policy, original.optimizer_state, 42)
   output = joinpath(directory, "rejected.w1policy")
   for path in ("", joinpath(directory, "missing.jls"), directory, stale, corrupt, nonfinite)
    withenv("WAR1GUS_AI_CHECKPOINT" => path) do
     @test_throws ArgumentError War1gusAI.create_trainer(mode=War1gusAI.MODE_SKIRMISH)
    end
    @test_throws ArgumentError War1gusAI.export_skirmish!(path, output)
    @test !ispath(output)
   end
  end
 end
end
