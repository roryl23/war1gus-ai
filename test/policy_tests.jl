using Flux
using Random
using Serialization
using Statistics
using ChainRulesCore

model_state_snapshot(policy) = deepcopy(Flux.state(policy))

# The pre-packing PPO objective, kept here as an independent scalar oracle.
function scalar_ppo_reference(
 policy, steps, targets, advantages, clip_epsilon, value_coefficient, entropy_coefficient;
 temperature=nothing,
)
 total_loss = 0.0f0
 for index in eachindex(steps)
  step = steps[index]
  scores, value = War1gusAI._policy_forward(policy, step.observation)
  log_probabilities = War1gusAI.training_action_log_probabilities(
   scores, step.observation.candidates; temperature,
  )
  log_probability = log_probabilities[step.action+1]
  entropy = -sum(exp.(log_probabilities) .* log_probabilities)
  ratio = exp(log_probability - step.old_log_probability)
  actor_loss = -min(
   ratio * advantages[index],
   clamp(ratio, 1.0f0 - clip_epsilon, 1.0f0 + clip_epsilon) * advantages[index],
  )
  unclipped_value_loss = (value - targets[index])^2
  clipped_value = step.old_value + clamp(value - step.old_value, -clip_epsilon, clip_epsilon)
  clipped_value_loss = (clipped_value - targets[index])^2
  total_loss += actor_loss +
                value_coefficient * 0.5f0 * max(unclipped_value_loss, clipped_value_loss) -
                entropy_coefficient * entropy
 end
 return total_loss / Float32(length(steps))
end

function policy_gradient_arrays(gradient)
 return (
  gradient.header_encoder.weight, gradient.header_encoder.bias,
  gradient.entity_encoder.weight, gradient.entity_encoder.bias,
  gradient.candidate_encoder.weight, gradient.candidate_encoder.bias,
  gradient.score_head.layers[1].weight, gradient.score_head.layers[1].bias,
  gradient.score_head.layers[2].weight, gradient.score_head.layers[2].bias,
  gradient.value_head.layers[1].weight, gradient.value_head.layers[1].bias,
  gradient.value_head.layers[2].weight, gradient.value_head.layers[2].bias,
 )
end

function representative_ppo_observations()
 return [
  War1gusAI.parse_state(v5_state(cycle=101,
   entities=[v5_entity(slot=1, hp=20, resource=1, argument=0x80000001, goal=2, target_x=1, target_y=128),
    v5_entity(slot=2, role=3, resource=2, argument=0x40010000, goal=1, target_x=128, target_y=1),
    v5_entity(slot=3, relation=2, argument=0xffffffff)],
   candidates=[
    v5_candidate(),
    v5_candidate(kind=6, actor=3, target=1, verb=13, auxiliary=0x80010001, gold=400, wood=100, ready=3, bootstrap=400),
    v5_candidate(kind=7, actor=0, target=2, verb=8, auxiliary=0x00010001, x=40, group_size=2),
    v5_candidate(kind=6, actor=1, target=3, bootstrap=-300, group_size=1),
    v5_candidate(kind=8, actor=3, target=3, bootstrap=200),
   ],)),
  War1gusAI.parse_state(v5_state(cycle=202, entities=[v5_entity(slot=9, role=2, hp=37,
    resource=2, argument=0x00010002, goal=1, target_x=64, target_y=70)],
   candidates=[
    v5_candidate(),
    v5_candidate(kind=8, actor=1, target=1, verb=23, gold=800, wood=200, ready=1, bootstrap=-450),
    v5_candidate(kind=7, actor=0, target=1, x=85),
   ],)),
  War1gusAI.parse_state(v5_state(cycle=303, entities=Vector{UInt32}[],
   candidates=[
    v5_candidate(),
    v5_candidate(kind=7, x=14),
    v5_candidate(kind=0, bootstrap=12_000),
    v5_candidate(kind=7, x=90, bootstrap=-100),
   ],)),
  War1gusAI.parse_state(v5_state(cycle=404, entities=[
    v5_entity(slot=4, hp=53, resource=1, argument=0x55555555, goal=2),
    v5_entity(slot=5, relation=3, role=2, resource=2, argument=0xaaaaaaaa, goal=1, target_x=33, target_y=81)],
   candidates=[
    v5_candidate(),
    v5_candidate(kind=6, actor=2, target=1),
    v5_candidate(kind=6, actor=1, target=2, bootstrap=550),
   ],)),
 ]
end

@testset "packed PPO matches scalar objective and every trainable gradient" begin
 for temperature in (nothing, 20.0f0)
  policy = War1gusAI.create_policy(seed=43)
  observations = representative_ppo_observations()
  actions = [3, 2, 2, 1] # Zero-based catalog indices, including the concentrated logit.
  ratios = Float32[1.6, 0.5, 1.05, 0.95]
  advantages = Float32[1.0, -0.8, 0.6, -0.7]
  targets = Float32[]
  steps = War1gusAI.TrajectoryStep[]
  for index in eachindex(observations)
   scores, value = War1gusAI._policy_forward(policy, observations[index])
   log_probability = War1gusAI.training_action_log_probabilities(
    scores, observations[index].candidates; temperature,
   )[actions[index]+1]
   old_value = value - 1.0f0
   # Both max branches: target above the current value selects the clipped
   # critic; target at the old value selects the unclipped critic.
   push!(targets, index in (1, 3) ? value + 1.0f0 : old_value)
   push!(steps, War1gusAI.TrajectoryStep(
    observations[index], actions[index], 0.0f0,
    log_probability - log(ratios[index]), old_value, false, UInt32(index),
   ))
  end
  clip_epsilon, value_coefficient, entropy_coefficient = 0.2f0, 0.5f0, 0.01f0
  batch = War1gusAI._pack_ppo_batch(steps, targets, advantages)
  @test size(batch.entities, 1) == War1gusAI.ENTITY_FEATURE_COUNT == 64
  @test any(!iszero, @view batch.entities[14:64, :])
  scalar = Flux.withgradient(policy) do trained_policy
   scalar_ppo_reference(
    trained_policy, steps, targets, advantages, clip_epsilon,
    value_coefficient, entropy_coefficient; temperature,
   )
  end
  packed = Flux.withgradient(policy) do trained_policy
   War1gusAI._ppo_loss(
    trained_policy, batch, clip_epsilon, value_coefficient, entropy_coefficient, temperature,
   )
  end
  @test packed.val ≈ scalar.val atol = 2f-5 rtol = 2f-5
  @test any(!iszero, @view packed.grad[1].entity_encoder.weight[:, 52:64])
  for (actual, expected) in zip(policy_gradient_arrays(packed.grad[1]), policy_gradient_arrays(scalar.grad[1]))
   # Matmul over packed columns changes Float32 reduction order from the
   # scalar path, particularly through the segmented entity mean.
   @test actual ≈ expected atol = 3f-5 rtol = 3f-4
  end
 end
end

@testset "portable PPO kernels match CPU loss and gradients on ragged catalogs" begin
 # Force the device layout and actual kernels even on machines without a GPU.
 policy = War1gusAI.create_policy(seed=41)
 wait = War1gusAI.parse_state(v5_state(entities=Vector{UInt32}[]))
 full = War1gusAI.parse_state(v5_state(
  entities=[v5_entity(slot=i) for i in 1:5],
  candidates=[i == 1 ? v5_candidate() : v5_candidate(
   kind=6, actor=1, target=isodd(i) ? 1 : 3, x=i%128, group_size=i%3,
  ) for i in 1:War1gusAI.MAX_CANDIDATES],
 ))
 ragged = [wait; representative_ppo_observations(); full; wait]
 for temperature in (nothing, 20.0f0), observations in (ragged, [wait, ragged[4]])
  steps = War1gusAI.TrajectoryStep[]
  for (i, observation) in enumerate(observations)
   scores, value = War1gusAI._policy_forward(policy, observation)
   action = i == 2 ? 0 : length(scores) - 1
   logp = War1gusAI.training_action_log_probabilities(scores, observation.candidates; temperature)
   push!(steps, War1gusAI.TrajectoryStep(
    observation, action, 0.0f0, logp[action+1], value, false, UInt32(i),
   ))
  end
  packed = War1gusAI._pack_ppo_batch(
   steps, Float32[s.old_value+0.3f0 for s in steps], fill(0.7f0, length(steps)),
  )
  function objective(p, batch)
   War1gusAI._ppo_loss(p, batch, 0.2f0, 0.5f0, 0.01f0, temperature)
  end
  device_batch = War1gusAI._ppo_batch_on_device(packed, Flux.cpu_device())
  expected = Flux.withgradient(p -> objective(p, packed), policy)
  actual = Flux.withgradient(p -> objective(p, device_batch), policy)
  @test actual.val ≈ expected.val atol = 2f-5 rtol = 2f-5
  if isempty(packed.entities)
   @test isnothing(actual.grad[1].entity_encoder)
   @test actual.grad[1].candidate_encoder.weight ≈ expected.grad[1].candidate_encoder.weight atol = 3f-5
  else
   for (a, b) in zip(policy_gradient_arrays(actual.grad[1]), policy_gradient_arrays(expected.grad[1]))
    @test a ≈ b atol = 3f-5 rtol = 3f-4
   end
  end
 end
end

function representative_ppo_fragments(policy)
 observations = representative_ppo_observations()
 actions = (3, 2, 2, 1)
 rewards = (1.0f0, -0.4f0, 0.8f0, 2.0f0)
 steps = War1gusAI.TrajectoryStep[]
 for (index, observation) in enumerate(observations)
  scores, value = War1gusAI._policy_forward(policy, observation)
  log_probability = War1gusAI.training_action_log_probabilities(scores, observation.candidates)[actions[index]+1]
  push!(steps, War1gusAI.TrajectoryStep(
   observation, actions[index], rewards[index], log_probability, value, index == length(observations), UInt32(index),
  ))
 end
 return [War1gusAI.TrajectoryFragment(steps, 0.0f0, true)]
end

function all_optimizer_arrays_on_cpu(state)
 state isa AbstractArray && return state isa Array
 return all(index -> all_optimizer_arrays_on_cpu(getfield(state, index)), 1:fieldcount(typeof(state)))
end

function same_optimizer_state(actual, expected)
 typeof(actual) == typeof(expected) || return false
 actual isa AbstractArray && return actual == expected
 (actual isa Number || actual isa Symbol || actual isa AbstractString ||
  fieldcount(typeof(actual)) == 0) && return actual == expected
 return all(
  index -> same_optimizer_state(getfield(actual, index), getfield(expected, index)),
  1:fieldcount(typeof(actual)),
 )
end

function check_fused_ppo_update(device)
 reference = War1gusAI.create_policy(seed=14)
 optimizer = Flux.setup(War1gusAI._ppo_optimizer(), reference)
 optimizer.candidate_encoder.bias.frozen = true
 policy, state = device(deepcopy((reference, optimizer)))
 gradient = Flux.state(War1gusAI.create_policy(seed=15))
 # Cover clipped matrices, unclipped biases, overflowing squared norms and
 # zero gradients with existing momentum. An absent gradient must skip Adam.
 for step in 1:3
  for (i, array) in enumerate(policy_gradient_arrays(gradient))
   fill!(array, step == 3 ? 0.0f0 : isodd(i) ? -0.5f0 : 0.01f0)
  end
  if step == 2
   gradient.header_encoder.weight[1] = 1.0f20
   gradient.score_head.layers[2].bias[1] = -4.0f0
  end
  dx = step == 2 ? merge(gradient, (entity_encoder=nothing,)) : gradient
  Flux.update!(optimizer, reference, dx)
  War1gusAI._gpu_ppo_update!(state, policy, device(dx))
  for (actual, expected) in zip(Flux.trainables((policy, state)), Flux.trainables((reference, optimizer)))
   @test Array(actual) ≈ expected atol = 2f-6 rtol = 2f-5
  end
  @test state.entity_encoder.weight.state[2][3] == optimizer.entity_encoder.weight.state[2][3]
  @test state.candidate_encoder.bias.state[2][3] == optimizer.candidate_encoder.bias.state[2][3]
 end
 for bad in (Inf32, NaN32)
  gradient.header_encoder.weight[end] = bad
  @test_throws DomainError War1gusAI._gpu_ppo_update!(state, policy, device(gradient))
 end
end

@testset "fused per-tensor ClipNorm and Adam match Flux" begin
 check_fused_ppo_update(Flux.cpu_device())
end

@testset "first GPU request can train and save without preloading oneAPI" begin
 mktempdir() do directory
  checkpoint = joinpath(directory, "cold.jls")
  trainer = War1gusAI.create_trainer(
   mode=War1gusAI.MODE_TRAIN, training_device=:oneapi, checkpoint_path=checkpoint,
   read_only=false, ppo_epochs=1, checkpoint_every=100,
  )
  if trainer.training_backend == :oneapi
   push!(trainer.pending_fragments, only(representative_ppo_fragments(trainer.policy)))
   lock(trainer.lock) do
    @test War1gusAI._schedule_pending_update_locked!(trainer; force=true)
   end
   War1gusAI.save_checkpoint!(trainer)
   saved = open(deserialize, checkpoint)
   @test saved.update_count == 1
   @test saved.model_state == Flux.state(trainer.policy)
   @test all_optimizer_arrays_on_cpu(saved.optimizer_state)
   War1gusAI._stop_gpu_worker!(trainer)
  end
 end
end

import oneAPI

@testset "selected training device updates CPU inference and portable checkpoints" begin
 for requested_device in (:cpu, :auto, :amdgpu, :oneapi)
  mktempdir() do directory
   checkpoint = joinpath(directory, "device-ppo.jls")
   trainer = War1gusAI.create_trainer(
    mode=War1gusAI.MODE_TRAIN, checkpoint_path=checkpoint, seed=43, read_only=false,
    batch_size=4, ppo_epochs=2, checkpoint_every=1, training_device=requested_device,
   )
   if requested_device == :cpu
    @test trainer.training_backend == :cpu
   elseif requested_device == :oneapi
    @test trainer.training_backend == (oneAPI.functional() ? :oneapi : :cpu)
   elseif requested_device == :amdgpu
    @test trainer.training_backend in (:cpu, :amdgpu)
    if Base.find_package("AMDGPU") === nothing
     @test trainer.training_backend == :cpu
    end
   else
    @test trainer.training_backend in (:cpu, :cuda, :amdgpu)
    if War1gusAI.CUDA.functional()
     @test trainer.training_backend == :cuda
    end
   end
   gpu = trainer.training_backend != :cpu
   @test trainer.policy.header_encoder.weight isa Matrix{Float32}
   @test isnothing(trainer.device_policy) == !gpu
   @test all_optimizer_arrays_on_cpu(trainer.optimizer_state) == !gpu
   observation = first(representative_ppo_observations())
   before_scores = War1gusAI.candidate_scores(trainer.policy, observation)
   before_value = War1gusAI.value_estimate(trainer.policy, observation)
   before_state = model_state_snapshot(trainer.policy)
   before_optimizer = gpu ? Flux.cpu_device()(trainer.optimizer_state) : deepcopy(trainer.optimizer_state)
   fragments = representative_ppo_fragments(trainer.policy)
   if gpu
    check_fused_ppo_update(trainer.training_device)
    steps, targets, advantages = War1gusAI.trajectory_targets_and_advantages(trainer, fragments)
    packed = War1gusAI._pack_ppo_batch(steps, targets, advantages)
    gpu_batch = War1gusAI._ppo_batch_on_device(packed, trainer.training_device)
    gpu_policy = trainer.device_policy
    @test !(gpu_batch.headers isa Matrix)
    @test !(gpu_policy.header_encoder.weight isa Matrix)
    gpu_result = Flux.withgradient(gpu_policy) do policy
     War1gusAI._ppo_loss(
      policy, gpu_batch, trainer.clip_epsilon, trainer.value_coefficient,
      trainer.entropy_coefficient,
     )
    end
    @test isfinite(Float32(gpu_result.val))
    @test !(gpu_result.grad[1].header_encoder.weight isa Matrix)
    @test !(gpu_result.grad[1].entity_encoder.weight isa Matrix)
    cpu_result = Flux.withgradient(trainer.policy) do policy
     War1gusAI._ppo_loss(
      policy, packed, trainer.clip_epsilon, trainer.value_coefficient,
      trainer.entropy_coefficient,
     )
    end
    @test Float32(gpu_result.val) ≈ cpu_result.val atol = 2f-4 rtol = 2f-4
    for (actual, expected) in zip(
     policy_gradient_arrays(gpu_result.grad[1]), policy_gradient_arrays(cpu_result.grad[1]),
    )
     @test Array(actual) ≈ expected atol = 4f-4 rtol = 3f-3
    end
    temperature_steps = [War1gusAI.TrajectoryStep(
     step.observation, step.action, step.reward,
     War1gusAI.training_action_log_probabilities(
      War1gusAI.candidate_scores(trainer.policy, step.observation),
      step.observation.candidates; temperature=20.0f0,
     )[step.action+1],
     step.old_value, step.terminal, step.sequence,
    ) for step in steps]
    tempered_batch = War1gusAI._pack_ppo_batch(temperature_steps, targets, advantages)
    tempered_gpu_batch = War1gusAI._ppo_batch_on_device(tempered_batch, trainer.training_device)
    tempered_gpu = Flux.withgradient(gpu_policy) do policy
     War1gusAI._ppo_loss(
      policy, tempered_gpu_batch, trainer.clip_epsilon, trainer.value_coefficient,
      trainer.entropy_coefficient, 20.0f0,
     )
    end
    tempered_cpu = Flux.withgradient(trainer.policy) do policy
     War1gusAI._ppo_loss(
      policy, tempered_batch, trainer.clip_epsilon, trainer.value_coefficient,
      trainer.entropy_coefficient, 20.0f0,
     )
    end
    @test Float32(tempered_gpu.val) ≈ tempered_cpu.val atol = 2f-4 rtol = 2f-4
    for (actual, expected) in zip(
     policy_gradient_arrays(tempered_gpu.grad[1]), policy_gradient_arrays(tempered_cpu.grad[1]),
    )
     @test Array(actual) ≈ expected atol = 4f-4 rtol = 3f-3
    end
    empty_observation = representative_ppo_observations()[3]
    empty_scores, empty_value = War1gusAI._policy_forward(trainer.policy, empty_observation)
    empty_step = War1gusAI.TrajectoryStep(
     empty_observation, 2, 1.0f0,
     War1gusAI.training_action_log_probabilities(
      empty_scores, empty_observation.candidates,
     )[3],
     empty_value, true, UInt32(0),
    )
    empty_batch = War1gusAI._pack_ppo_batch(
     [empty_step], Float32[empty_value+1.0f0], Float32[1.0f0],
    )
    empty_gpu_batch = War1gusAI._ppo_batch_on_device(empty_batch, trainer.training_device)
    empty_gpu = Flux.withgradient(gpu_policy) do policy
     War1gusAI._ppo_loss(
      policy, empty_gpu_batch, trainer.clip_epsilon, trainer.value_coefficient,
      trainer.entropy_coefficient,
     )
    end
    empty_cpu = Flux.withgradient(trainer.policy) do policy
     War1gusAI._ppo_loss(
      policy, empty_batch, trainer.clip_epsilon, trainer.value_coefficient,
      trainer.entropy_coefficient,
     )
    end
    @test isnothing(empty_gpu.grad[1].entity_encoder)
    @test Float32(empty_gpu.val) ≈ empty_cpu.val atol = 2f-4 rtol = 2f-4
    @test Array(empty_gpu.grad[1].candidate_encoder.weight) ≈
          empty_cpu.grad[1].candidate_encoder.weight atol = 4f-4 rtol = 3f-3
   end
   push!(trainer.pending_fragments, only(fragments))
   @test isfinite(War1gusAI.flush_trajectories!(trainer))
   @test trainer.update_count == trainer.policy_generation == 1
   @test Flux.state(trainer.policy) != before_state
   @test War1gusAI.candidate_scores(trainer.policy, observation) != before_scores
   @test War1gusAI.value_estimate(trainer.policy, observation) != before_value
   @test trainer.policy.header_encoder.weight isa Matrix{Float32}
   trained_optimizer = gpu ? Flux.cpu_device()(trainer.optimizer_state) : trainer.optimizer_state
   @test !same_optimizer_state(trained_optimizer, before_optimizer)
   trained_scores = War1gusAI.candidate_scores(trainer.policy, observation)
   @test War1gusAI.select_action(trainer.policy, observation) == argmax(trained_scores) - 1

   payload = open(deserialize, checkpoint)
   @test payload.update_count == 1
   @test payload.model_state == Flux.state(trainer.policy)
   @test all_optimizer_arrays_on_cpu(payload.optimizer_state)
   @test same_optimizer_state(payload.optimizer_state, trained_optimizer)
   restored = War1gusAI.create_trainer(
    mode=War1gusAI.MODE_TRAIN, checkpoint_path=checkpoint, seed=43, read_only=false,
    batch_size=4, ppo_epochs=1, checkpoint_every=1, training_device=:cpu,
   )
   @test restored.update_count == 1
   @test Flux.state(restored.policy) == Flux.state(trainer.policy)
   @test same_optimizer_state(restored.optimizer_state, trained_optimizer)
   @test War1gusAI.candidate_scores(restored.policy, observation) == trained_scores
   @test War1gusAI.select_action(restored.policy, observation) ==
         War1gusAI.select_action(trainer.policy, observation)
   inference_checkpoint = War1gusAI.create_trainer(
    mode=War1gusAI.MODE_INFERENCE, checkpoint_path=checkpoint, seed=43,
    training_device=requested_device,
   )
   @test inference_checkpoint.training_backend == :cpu
   @test Flux.state(inference_checkpoint.policy) == Flux.state(trainer.policy)
   @test War1gusAI.candidate_scores(inference_checkpoint.policy, observation) == trained_scores
   if gpu
    # Resume on the GPU and cross an update with no persistence, then a
    # league-only save. Neither should replace the live parameter or Adam buffers.
    league = War1gusAI.create_trainer(
     mode=War1gusAI.MODE_LEAGUE, checkpoint_path=checkpoint, training_device=trainer.training_backend,
     seed=43, read_only=false, ppo_epochs=2, checkpoint_every=4, league_snapshot_every=3,
     league_path=joinpath(directory, "league"), league_snapshot_override=nothing,
    )
    @test Flux.state(Flux.cpu_device()(league.device_policy)) == payload.model_state
    @test same_optimizer_state(Flux.cpu_device()(league.optimizer_state), payload.optimizer_state)
    initial = open(deserialize, only(league.league_snapshots))
    @test same_optimizer_state(initial.optimizer_state, payload.optimizer_state)
    buffers = Flux.trainables((league.device_policy, league.optimizer_state))
    @test length(buffers) > length(Flux.trainables(league.device_policy))
    @test all(buffer -> !(buffer isa Array), buffers)
    worker = nothing
    for generation in 2:3
     previous = league.policy
     previous_state = model_state_snapshot(previous)
     push!(league.pending_fragments, only(representative_ppo_fragments(previous)))
     @test isfinite(War1gusAI.flush_trajectories!(league))
     @test league.update_count == generation
     generation == 2 && (worker = league.worker_task)
     @test league.worker_task === worker
     @test !istaskdone(worker::Task)
     @test isnothing(War1gusAI.flush_trajectories!(league))
     @test Flux.state(previous) == previous_state
     @test Flux.state(league.policy) != previous_state
     @test Flux.state(league.policy) == Flux.state(Flux.cpu_device()(league.device_policy))
     @test all(map(===, buffers, Flux.trainables((league.device_policy, league.optimizer_state))))
    end
    @test open(deserialize, checkpoint).update_count == 1
    snapshot = open(deserialize, last(league.league_snapshots))
    @test snapshot.update_count == 3
    @test snapshot.model_state == Flux.state(league.policy)
    @test same_optimizer_state(snapshot.optimizer_state, Flux.cpu_device()(league.optimizer_state))
    @test !same_optimizer_state(snapshot.optimizer_state, initial.optimizer_state)
    War1gusAI.save_checkpoint!(league)
    saved = open(deserialize, checkpoint)
    @test saved.update_count == snapshot.update_count
    @test saved.model_state == snapshot.model_state
    @test same_optimizer_state(saved.optimizer_state, snapshot.optimizer_state)
    # The manual save may race the worker's own checkpoint. Both must
    # persist the same generation without waiting on each other's locks.
    push!(league.pending_fragments, only(representative_ppo_fragments(league.policy)))
    lock(league.lock) do
     @test War1gusAI._schedule_pending_update_locked!(league; force=true)
    end
    War1gusAI.save_checkpoint!(league)
    War1gusAI.flush_trajectories!(league)
    concurrent = open(deserialize, checkpoint)
    @test concurrent.update_count == 4
    @test concurrent.model_state == Flux.state(league.policy)
    @test same_optimizer_state(concurrent.optimizer_state, Flux.cpu_device()(league.optimizer_state))
    War1gusAI._stop_gpu_worker!(league)
    @test istaskdone(worker)
    @test isnothing(league.worker_task)

    # Change all three packed dimensions, skip entity Adam once, then reuse
    # the original shape. Compare against fresh, uncached GPU temporaries.
    reference, optimizer = trainer.training_device((trainer.policy, trained_optimizer))
    for empty in (true, false)
     fragment = only(representative_ppo_fragments(trainer.policy))
     if empty
      fragment = War1gusAI.TrajectoryFragment(fragment.steps[3:3], 0.0f0, false)
     end
     batch = War1gusAI._pack_ppo_batch(
      War1gusAI.trajectory_targets_and_advantages(trainer, [fragment])...,
     )
     expected_loss = War1gusAI._train_ppo_epochs!(
      trainer, reference, optimizer, War1gusAI._ppo_batch_on_device(batch, trainer.training_device),
     )
     push!(trainer.pending_fragments, fragment)
     @test War1gusAI.flush_trajectories!(trainer) ≈ expected_loss atol = 2f-5
     # The final actor bias is a common logit shift. Adam can amplify
     # roundoff in its zero-sum gradient without changing the policy.
     expected_policy = Flux.cpu_device()(reference)
     for observation in representative_ppo_observations()
      scores, value = War1gusAI._policy_forward(trainer.policy, observation)
      expected_scores, expected_value = War1gusAI._policy_forward(expected_policy, observation)
      @test value ≈ expected_value atol = 2f-5
      @test War1gusAI.training_action_log_probabilities(scores, observation.candidates) ≈
            War1gusAI.training_action_log_probabilities(expected_scores, observation.candidates) atol = 2f-5
     end
     for (actual, expected) in zip(Flux.trainables(trainer.optimizer_state), Flux.trainables(optimizer))
      @test Array(actual) ≈ Array(expected) atol = 2f-5 rtol = 3f-4
     end
    end

    # A failure on a reused worker must wake waiters without publishing another generation.
    trainer.entropy_coefficient = Float32(NaN)
    push!(trainer.pending_fragments, only(representative_ppo_fragments(trainer.policy)))
    @test_throws ArgumentError War1gusAI.flush_trajectories!(trainer)
    @test_throws ArgumentError War1gusAI.save_checkpoint!(trainer)
    @test trainer.update_count == 3
    War1gusAI._stop_gpu_worker!(trainer)
   end
   restored_before = model_state_snapshot(restored.policy)
   push!(restored.pending_fragments, only(representative_ppo_fragments(restored.policy)))
   @test isfinite(War1gusAI.flush_trajectories!(restored))
   @test restored.update_count == 2
   @test Flux.state(restored.policy) != restored_before
   @test all_optimizer_arrays_on_cpu(restored.optimizer_state)
   @test !same_optimizer_state(restored.optimizer_state, payload.optimizer_state)
  end
 end
 withenv("WAR1GUS_AI_TRAIN_DEVICE" => "cpu") do
  configured = War1gusAI.create_trainer(
   mode=War1gusAI.MODE_TRAIN, checkpoint_path=tempname(), seed=43, read_only=false,
  )
  @test configured.training_backend == :cpu
 end
 inference = War1gusAI.create_trainer(
  mode=War1gusAI.MODE_INFERENCE, checkpoint_path=tempname(), seed=43,
  training_device=:cuda,
 )
 @test inference.training_backend == :cpu
 observation = first(representative_ppo_observations())
 @test War1gusAI.select_action(inference.policy, observation) ==
       argmax(War1gusAI.candidate_scores(inference.policy, observation)) - 1
end

@testset "opening hints bias exploration without removing other choices" begin
 candidates = [
  v5_candidate(),
  v5_candidate(kind=14, group_size=1),
  v5_candidate(kind=14, group_size=2),
  v5_candidate(kind=14),
 ]
 observation = War1gusAI.parse_state(v5_state(candidates=candidates))
 scores = zeros(Float32, length(candidates))
 log_probabilities = War1gusAI.training_action_log_probabilities(scores, observation.candidates)
 probabilities = exp.(log_probabilities)
 @test all(>(0), probabilities)
 @test sum(probabilities) ≈ 1.0f0 atol = 1f-6
 @test probabilities ≈ Float32[0.05, 0.05+0.8*8/41, 0.05+0.8*32/41, 0.05+0.8/41] atol = 1f-6
 @test probabilities[3] > probabilities[2] > probabilities[4] > probabilities[1]

 plain = War1gusAI.parse_state(v5_state(candidates=[
  v5_candidate(), v5_candidate(kind=14), v5_candidate(kind=14), v5_candidate(kind=14),
 ]))
 plain_probabilities = exp.(War1gusAI.training_action_log_probabilities(scores, plain.candidates))
 @test plain_probabilities ≈ Float32[0.05, 0.05+0.8/3, 0.05+0.8/3, 0.05+0.8/3] atol = 1f-6
 @test probabilities[3] > plain_probabilities[3]

 step = War1gusAI.TrajectoryStep(observation, 2, 0.0f0, log_probabilities[3], 0.0f0, false, UInt32(0))
 batch = War1gusAI._pack_ppo_batch([step], Float32[0], Float32[1])
 packed_statistics = War1gusAI._segmented_policy_statistics(
  scores, batch.candidate_offsets, batch.actions, batch.first_waits,
  batch.exploration_weights, batch.exploration_weight_sums,
 )
 @test packed_statistics[1, 1] ≈ log_probabilities[3] atol = 1f-6
 @test packed_statistics[2, 1] ≈ -sum(probabilities .* log_probabilities) atol = 1f-6
end

@testset "temperature sampler and saturated PPO actor derivatives" begin
 observation = War1gusAI.parse_state(v5_state(candidates=[
  v5_candidate(bootstrap=38_000), v5_candidate(kind=7, bootstrap=0),
 ]))
 scores = Float32[38, 0]
 temperature = 20.0f0
 log_probabilities = War1gusAI.training_action_log_probabilities(
  scores, observation.candidates; temperature,
 )
 probabilities = exp.(log_probabilities)
 @test probabilities ≈ exp.(Flux.logsoftmax(scores ./ temperature)) atol = 1f-6
 @test sum(probabilities) ≈ 1.0f0 atol = 1f-6
 @test probabilities[2] ≈ 0.130108f0 atol = 1f-5
 rng = MersenneTwister(730)
 choices = [War1gusAI.sample_candidate(scores, observation.candidates, rng; temperature) for _ in 1:4000]
 @test abs(count(==(1), choices) / length(choices) - probabilities[2]) < 0.025
 mixture_log = War1gusAI.training_action_log_probabilities(scores, observation.candidates)
 @test exp(mixture_log[2]) > 0.79f0

 offsets, actions = [1, 3], [2]
 statistics, pullback = ChainRulesCore.rrule(
  War1gusAI._segmented_temperature_statistics, scores, offsets, actions, temperature,
 )
 @test statistics[1, 1] ≈ log_probabilities[2] atol = 1f-6
 @test statistics[2, 1] ≈ -sum(probabilities .* log_probabilities) atol = 1f-6
 for output in 1:2
  cotangent = zeros(Float32, 2, 1)
  cotangent[output, 1] = 1.0f0
  analytical = pullback(cotangent)[2]
  numerical = [
   begin
    plus, minus = copy(scores), copy(scores)
    plus[index] += 0.01f0
    minus[index] -= 0.01f0
    (War1gusAI._segmented_temperature_statistics(plus, offsets, actions, temperature)[output, 1] -
     War1gusAI._segmented_temperature_statistics(minus, offsets, actions, temperature)[output, 1]) / 0.02f0
   end for index in eachindex(scores)
  ]
  @test analytical ≈ numerical atol = 3f-4 rtol = 0.02
 end
 # On-policy positive advantage: a PPO score-gradient step raises the non-wait gap.
 objective = score -> begin
  stats = War1gusAI._segmented_temperature_statistics(score, offsets, actions, temperature)
  ratio = exp(stats[1, 1] - log_probabilities[2])
  -min(ratio, clamp(ratio, 0.8f0, 1.2f0))
 end
 gradient = Flux.gradient(objective, scores)[1]
 @test gradient[2] < -0.01f0
 @test gradient[1] > 0.01f0
 updated = scores .- gradient
 @test updated[2] - updated[1] > scores[2] - scores[1]
 policy = War1gusAI.create_policy(seed=730)
 fill!(policy.score_head.layers[2].weight, 0.0f0)
 fill!(policy.score_head.layers[2].bias, 0.0f0)
 @test War1gusAI.candidate_scores(policy, observation) ≈ scores atol = 1f-6
 value = War1gusAI.value_estimate(policy, observation)
 step = War1gusAI.TrajectoryStep(
  observation, 1, 0.0f0, log_probabilities[2], value, true, UInt32(0),
 )
 batch = War1gusAI._pack_ppo_batch([step], Float32[value], Float32[1])
 result = Flux.withgradient(policy) do trained_policy
  War1gusAI._ppo_loss(trained_policy, batch, 0.2f0, 0.0f0, 0.0f0, temperature)
 end
 @test isfinite(result.val)
 @test maximum(abs, result.grad[1].score_head.layers[2].weight) > 1f-5
 before_gap = scores[2] - scores[1]
 Flux.update!(Flux.setup(Flux.Adam(0.01f0), policy), policy, result.grad[1])
 after_scores = War1gusAI.candidate_scores(policy, observation)
 @test after_scores[2] - after_scores[1] > before_gap + 1f-5
 # Entropy rewards flattening a wait-biased tempered policy.
 entropy_gradient = pullback(reshape(Float32[0, -1], 2, 1))[2]
 @test entropy_gradient[2] < 0.0f0
 @test entropy_gradient[1] > 0.0f0
end

@testset "training temperature option is validated and frozen" begin
 withenv("WAR1GUS_AI_TRAIN_TEMPERATURE" => nothing) do
  @test isnothing(War1gusAI.training_temperature_from_environment())
  trainer = War1gusAI.create_trainer(
   mode=War1gusAI.MODE_TRAIN, checkpoint_path=tempname(), training_device=:cpu,
  )
  @test isnothing(trainer.training_temperature)
 end
 for invalid in ("", "0", "-20", "NaN", "Inf", "1e300", "not-a-number")
  withenv("WAR1GUS_AI_TRAIN_TEMPERATURE" => invalid) do
   @test_throws ArgumentError War1gusAI.training_temperature_from_environment()
   @test_throws ArgumentError War1gusAI.create_trainer(
    mode=War1gusAI.MODE_TRAIN, checkpoint_path=tempname(), training_device=:cpu,
   )
   inference = War1gusAI.create_trainer(
    mode=War1gusAI.MODE_INFERENCE, checkpoint_path=tempname(), training_device=:cpu,
   )
   readonly = War1gusAI.create_trainer(
    mode=War1gusAI.MODE_TRAIN, read_only=true, checkpoint_path=tempname(), training_device=:cpu,
   )
   @test isnothing(inference.training_temperature)
   @test isnothing(readonly.training_temperature)
  end
 end
 withenv("WAR1GUS_AI_TRAIN_TEMPERATURE" => "20") do
  training = War1gusAI.create_trainer(
   mode=War1gusAI.MODE_TRAIN, checkpoint_path=tempname(), training_device=:cpu,
  )
  inference = War1gusAI.create_trainer(
   mode=War1gusAI.MODE_INFERENCE, checkpoint_path=tempname(), training_device=:cpu,
  )
  readonly = War1gusAI.create_trainer(
   mode=War1gusAI.MODE_TRAIN, checkpoint_path=tempname(), training_device=:cpu, read_only=true,
  )
  @test training.training_temperature == 20.0f0
  @test isnothing(inference.training_temperature)
  @test isnothing(readonly.training_temperature)
  withenv("WAR1GUS_AI_TRAIN_TEMPERATURE" => "5") do
   @test training.training_temperature == 20.0f0
  end
  observation = first(representative_ppo_observations())
  @test War1gusAI.select_action(inference.policy, observation; temperature=20.0f0) ==
        War1gusAI.select_action(inference.policy, observation)
 end
end

@testset "entity-free PPO does not advance Adam's entity momentum" begin
 policy = War1gusAI.create_policy(seed=47)
 optimizer_state = Flux.setup(Flux.Adam(1.0f-3), policy)
 with_entity = War1gusAI.parse_state(v5_state(entities=[v5_entity(slot=1, hp=35)],
  candidates=[v5_candidate(), v5_candidate(kind=7, actor=1, x=51)],))
 without_entity = War1gusAI.parse_state(v5_state(entities=Vector{UInt32}[],
  candidates=[v5_candidate(), v5_candidate(kind=7, x=51)],))
 for observation in (with_entity, without_entity)
  scores, value = War1gusAI._policy_forward(policy, observation)
  step = War1gusAI.TrajectoryStep(
   observation, 1, 0.0f0, War1gusAI.training_action_log_probabilities(scores, observation.candidates)[2], value, false, UInt32(0),
  )
  batch = War1gusAI._pack_ppo_batch([step], Float32[value+1], Float32[0.7])
  result = Flux.withgradient(policy) do trained_policy
   War1gusAI._ppo_loss(trained_policy, batch, 0.2f0, 0.5f0, 0.01f0)
  end
  if observation === without_entity
   @test isnothing(result.grad[1].entity_encoder)
   before = deepcopy(Flux.state(policy).entity_encoder)
   Flux.update!(optimizer_state, policy, result.grad[1])
   @test Flux.state(policy).entity_encoder == before
  else
   Flux.update!(optimizer_state, policy, result.grad[1])
  end
 end
end

@testset "variable entity and candidate policy" begin
 entities = Vector{UInt32}[v5_entity(slot=1, relation=1, role=1), v5_entity(slot=2, relation=2, role=3, hp=45)]
 candidates = Vector{UInt32}[
  v5_candidate(),
  v5_candidate(kind=6, actor=1, target=2, gold=10, bootstrap=50),
  v5_candidate(kind=10, actor=1, group_size=1, verb=2, bootstrap=100),
 ]
 state = v5_state(entities=entities, candidates=candidates)
 observation = War1gusAI.parse_state(state)
 @test length(observation.entities) == 2
 @test length(observation.candidates) == 3
 @test [War1gusAI.candidate_name(kind) for kind in 12:18] == [
  "cast-spell", "actor-choice", "action-choice", "entity-choice",
  "x-choice", "y-choice", "page-choice",
 ]
 @test_throws ArgumentError War1gusAI.candidate_name(19)
 far_edge = War1gusAI.parse_state(v5_state(candidates=[
  v5_candidate(), v5_candidate(kind=16, x=1022, y=1022),
  v5_candidate(kind=16, x=1023, y=1023),
 ]))
 near_edge_features = War1gusAI.encode_candidate(far_edge.candidates[2])
 far_edge_features = War1gusAI.encode_candidate(far_edge.candidates[3])
 @test near_edge_features[3] < far_edge_features[3] < 4
 @test near_edge_features[4] < far_edge_features[4] < 4

 policy = War1gusAI.create_policy(seed=17)
 scores = War1gusAI.candidate_scores(policy, observation)
 @test length(scores) == 3
 @test all(isfinite, scores)
 @test isfinite(War1gusAI.value_estimate(policy, observation))
 peaked = War1gusAI.parse_state(v5_state(candidates=Vector{UInt32}[v5_candidate(), v5_candidate(kind=7, actor=1, bootstrap=1_000_000)]))
 peaked_log_probability, peaked_entropy = War1gusAI.candidate_log_probability_and_entropy(policy, peaked, 1)
 @test isfinite(peaked_log_probability)
 @test isfinite(peaked_entropy)
 @test War1gusAI.select_action(policy, observation) in 0:2
 @test War1gusAI.select_action(policy, observation; training=false, rng=MersenneTwister(1)) ==
       War1gusAI.select_action(policy, observation; training=false, rng=MersenneTwister(2))
 @test all(
  War1gusAI.select_action(policy, observation; training=true, rng=MersenneTwister(seed)) in 0:2
  for seed in 1:32
 )

 bad_wait = copy(state)
 bad_wait[War1gusAI.STATE_HEADER_WORDS+War1gusAI.ENTITY_WORDS*2+1] = 7
 @test_throws ArgumentError War1gusAI.parse_state(bad_wait)
 bad_actor = copy(state)
 bad_actor[War1gusAI.STATE_HEADER_WORDS+War1gusAI.ENTITY_WORDS*2+War1gusAI.CANDIDATE_WORDS+2] = 3
 @test_throws ArgumentError War1gusAI.parse_state(bad_actor)
 bad_verb = copy(state)
 bad_verb[War1gusAI.STATE_HEADER_WORDS+War1gusAI.ENTITY_WORDS*2+War1gusAI.CANDIDATE_WORDS+8] = 28
 @test_throws ArgumentError War1gusAI.parse_state(bad_verb)
 @test_throws ArgumentError War1gusAI.parse_state(v5_state(candidates=Vector{UInt32}[]))
end

@testset "legacy worker cargo and v5 semantic intent features" begin
 function worker_features(; action=1, phase=0, flags=0, sight=4, carried_kind=0, held=0)
  worker = v5_entity(role=1, relation=0)
  worker[11] = UInt32(16 * action + flags)
  worker[12] = UInt32(2 + 16 * carried_kind)
  worker[13] = UInt32(3 + 256 * held)
  worker[14] = UInt32(256 * phase + sight)
  observation = War1gusAI.parse_state(v5_state(entities=[worker]))
  return War1gusAI.encode_entity(only(observation.entities))
 end

 idle = worker_features(action=1)
 move = worker_features(action=5)
 build = worker_features(action=17)
 repair = worker_features(action=19)
 travel = worker_features(action=20, phase=5)
 gather = worker_features(action=20, phase=60)
 returning = worker_features(action=20, phase=70)
 @test length(idle) == War1gusAI.ENTITY_FEATURE_COUNT == 64
 @test War1gusAI.ENTITY_WORDS == 19
 @test [features[10] for features in (idle, move, build, repair, travel)] ==
       Float32[1, 5, 17, 19, 20] ./ 32
 @test idle[10] < move[10] < build[10] < repair[10] < travel[10]
 @test [features[13] for features in (travel, gather, returning)] ==
       Float32[5, 60, 70] ./ 128 .+ 4f0 / 32_768
 @test travel[13] < gather[13] < returning[13]
 @test worker_features(action=20, phase=59, sight=255)[13] <
       worker_features(action=20, phase=60, sight=0)[13]
 @test worker_features(action=19, flags=15)[10] < travel[10]
 @test worker_features(action=20, flags=15)[10] < worker_features(action=21)[10]
 @test worker_features(action=20, flags=5)[10] == 20f0 / 32 + 5f0 / 512
 @test worker_features(action=20, phase=120, sight=255)[13] ==
       120f0 / 128 + 255f0 / 32_768
 @test idle[11] == move[11] == gather[11] == 2f0 / 256
 @test idle[12] == move[12] == gather[12] == 3f0 / 32

 gold = worker_features(action=20, phase=60, carried_kind=1, held=50)
 wood = worker_features(action=20, phase=60, carried_kind=2, held=50)
 oil = worker_features(action=20, phase=60, carried_kind=3, held=50)
 full = worker_features(carried_kind=1, held=600)
 @test gold[11] < wood[11] < oil[11]
 @test gold[12] == 3f0 / 32 + 50f0 / 100
 @test full[12] == 3f0 / 32 + 4f0
 @test gold[10] == gather[10]
 @test all(index -> gold[index] == gather[index], 1:9)
 @test gold[13] == gather[13]

 non_worker = v5_entity(role=3)
 non_worker[11] = 16 * 20
 non_worker[13] = 300
 non_worker[14] = 256 * 60 + 4
 observation = War1gusAI.parse_state(v5_state(entities=[non_worker]))
 decoded = War1gusAI.encode_entity(only(observation.entities))
 @test decoded[10] == Float32((16 * 20) % 65_537) / 65_537f0
 @test decoded[12] == 4f0
 @test decoded[13] == 4f0

 enemy_worker = v5_entity(role=1, relation=1)
 enemy_worker[11] = 9
 enemy_worker[14] = 4
 enemy_observation = War1gusAI.parse_state(v5_state(entities=[enemy_worker]))
 enemy_features = War1gusAI.encode_entity(only(enemy_observation.entities))
 @test enemy_features[10] == 9f0 / 65_537
 @test enemy_features[13] == 4f0 / 32

 @test size(War1gusAI.create_policy(seed=17).entity_encoder.weight, 2) == 64
 bare = War1gusAI.encode_entity(only(War1gusAI.parse_state(v5_state()).entities))
 @test all(iszero, bare[14:64])
 intent = v5_entity(resource=1, argument=0x80010003, goal=2, target_x=1, target_y=128)
 goal = v5_entity(slot=3, relation=2, role=3, resource=2)
 intent_state = War1gusAI.parse_state(v5_state(entities=[intent, goal]))
 features = War1gusAI.encode_entity(intent_state.entities[1])
 @test features[1:13] == War1gusAI.encode_entity(only(War1gusAI.parse_state(v5_state()).entities))[1:13]
 @test features[14:15] == Float32[1, 0]
 @test War1gusAI.encode_entity(intent_state.entities[2])[14:15] == Float32[0, 1]
 @test features[16:19] == Float32[1, 1, 0, 0]
 @test features[16+16] == features[16+31] == 1f0
 @test sum(features[16:47]) == 4f0
 @test features[48:51] == Float32[1, 1, 0, 127/256]
 @test all(iszero, features[52:64]) # An isolated entity has no goal lookup context.
 policy = War1gusAI.create_policy(seed=17)
 workspace = War1gusAI.InferenceWorkspace()
 War1gusAI._inference_forward!(workspace, policy, intent_state)
 @test workspace.entity_input[52:64, 1] == War1gusAI.encode_entity(intent_state.entities[2])[1:13]
 @test all(iszero, workspace.entity_input[52:64, 2])
 @test workspace.entity_input[52:64, 1] != workspace.entity_input[1:13, 1]
 for (field, value, changed) in ((15, 2, 14:15), (16, 0x40000000, 16:47),
  (17, 0, 48:48), (18, 65, 49:50), (19, 64, 49:51))
  variant = copy(intent)
  variant[field] = UInt32(value)
  variant[18] == 0 && (variant[19] = 0)
  variant[19] == 0 && (variant[18] = 0)
  encoded = War1gusAI.encode_entity(War1gusAI.parse_state(v5_state(entities=[variant, goal])).entities[1])
  @test encoded[changed] != features[changed]
  @test encoded[1:13] == features[1:13]
 end
end

@testset "reused inference storage preserves catalogs and current weights" begin
 policy = War1gusAI.create_policy(seed=29)
 workspace = War1gusAI.InferenceWorkspace()
 entities = [v5_entity(slot=index, relation=index % 3 + 1, hp=index * 7) for index in 1:48]
 candidates = Vector{UInt32}[v5_candidate()]
 append!(candidates, [
  v5_candidate(kind=index % 18 + 1, actor=index % 49, target=(index * 7) % 49,
   x=index % 128, bootstrap=index - 256, actor_mask=index % 18 + 1 == 13 ? 1 : 0) for index in 1:511
 ])
 large = War1gusAI.parse_state(v5_state(; entities, candidates))
 small = War1gusAI.parse_state(v5_state(candidates=[
  v5_candidate(), v5_candidate(kind=6, actor=1, target=1, bootstrap=100),
 ]))
 cargo_worker = v5_entity(relation=0)
 cargo_worker[11] = 16 * 20
 cargo_worker[12] = 18
 cargo_worker[13] = 3 + 256 * 50
 cargo_worker[14] = 256 * 60 + 4
 cargo = War1gusAI.parse_state(v5_state(entities=[cargo_worker], candidates=[
  v5_candidate(), v5_candidate(kind=6, actor=1, target=1),
 ]))
 empty = War1gusAI.parse_state(v5_state(entities=Vector{UInt32}[], candidates=[v5_candidate(), v5_candidate()],))
 # Grow, shrink, clear entity references, then grow again without stale columns.
 for observation in (large, small, cargo, empty, large)
  expected_scores, expected_value = War1gusAI._policy_forward(policy, observation)
  scores, value = War1gusAI._inference_forward!(workspace, policy, observation)
  @test scores ≈ expected_scores atol = 2f-5 rtol = 2f-5
  @test value ≈ expected_value atol = 2f-5 rtol = 2f-5
  @test argmax(scores) == argmax(expected_scores)
 end
 @test War1gusAI.select_action(policy, empty) == 0
 tied = War1gusAI.parse_state(v5_state(entities=Vector{UInt32}[], candidates=[v5_candidate() for _ in 1:511],))
 tie_policy = War1gusAI.create_policy(seed=29)
 fill!(tie_policy.score_head.layers[2].weight, 0.0f0)
 @test War1gusAI.select_action(tie_policy, tied) == 0

 # PPO publication and frozen opponents must use their current weights.
 replacement = War1gusAI.create_policy(seed=41)
 for active_policy in (replacement, policy)
  expected_scores, expected_value = War1gusAI._policy_forward(active_policy, small)
  scores, value = War1gusAI._inference_forward!(workspace, active_policy, small)
  @test scores ≈ expected_scores atol = 2f-5 rtol = 2f-5
  @test value ≈ expected_value atol = 2f-5 rtol = 2f-5
 end
end

@testset "GAE targets and normalized trajectory PPO" begin
 state = v5_state(candidates=Vector{UInt32}[v5_candidate(), v5_candidate(kind=7, actor=1)])
 observation = War1gusAI.parse_state(state)
 trainer = War1gusAI.create_trainer(
  mode=War1gusAI.MODE_TRAIN,
  checkpoint_path=tempname(),
  seed=19,
  gamma=0.5f0,
  gae_lambda=0.5f0,
  batch_size=8,
  ppo_epochs=1,
 )
 fragment = War1gusAI.TrajectoryFragment(
  War1gusAI.TrajectoryStep[
   War1gusAI.TrajectoryStep(observation, 0, 1.0f0, 0.0f0, 0.1f0, false, UInt32(1)),
   War1gusAI.TrajectoryStep(observation, 1, 2.0f0, 0.0f0, 0.2f0, true, UInt32(2)),
  ],
  0.0f0,
  true,
 )
 targets, advantages = War1gusAI._fragment_gae(trainer, fragment)
 @test targets ≈ Float32[1.55, 2.0]
 @test advantages ≈ Float32[1.45, 1.8]
 steps, normalized_targets, normalized_advantages =
  War1gusAI.trajectory_targets_and_advantages(trainer, War1gusAI.TrajectoryFragment[fragment])
 @test length(steps) == 2
 @test normalized_targets == targets
 @test isapprox(mean(normalized_advantages), 0.0f0; atol=1f-6)
 @test all(isfinite, normalized_advantages)

 # Logging follows the flattened PPO batch, including a bootstrapped fragment.
 bootstrapped = War1gusAI.TrajectoryFragment(
  [War1gusAI.TrajectoryStep(observation, 1, -1.0f0, 0.0f0, 0.3f0, false, UInt32(3))],
  0.7f0, false,
 )
 fragments = [fragment, bootstrapped]
 raw_advantages = vcat(advantages, War1gusAI._fragment_gae(trainer, bootstrapped)[2])
 mktempdir() do directory
  log_path = joinpath(directory, "credits.jsonl")
  withenv("WAR1GUS_AI_VERBOSE_LOG" => "1") do
   War1gusAI.start_event_logger!(path=log_path, stdout_io=devnull, mirror_to_stdout=false)
   try
    logged_steps, logged_targets, logged_advantages =
     War1gusAI.trajectory_targets_and_advantages(trainer, fragments)
    @test logged_steps == vcat(fragment.steps, bootstrapped.steps)
    @test logged_targets == vcat(targets, War1gusAI._fragment_gae(trainer, bootstrapped)[1])
    @test length(logged_advantages) == 3
    @test isapprox(mean(logged_advantages), 0.0f0; atol=1f-6)
   finally
    War1gusAI.stop_event_logger!()
   end
  end
  credits = filter(record -> occursin("\"type\":\"credit_assignment\"", record), readlines(log_path))
  @test length(credits) == 3
  _, _, expected_normalized = War1gusAI.trajectory_targets_and_advantages(trainer, fragments)
  for (index, record) in enumerate(credits)
   step = index <= 2 ? fragment.steps[index] : only(bootstrapped.steps)
   @test occursin("\"game_cycle\":100", record)
   @test occursin("\"player\":0", record)
   @test occursin("\"sequence\":$(step.sequence)", record)
   @test occursin("\"action\":$(step.action)", record)
   @test occursin("\"raw_gae\":$(raw_advantages[index])", record)
   @test occursin("\"normalized_gae\":$(expected_normalized[index])", record)
   @test occursin("\"old_value\":$(step.old_value)", record)
   @test occursin("\"terminal\":$(step.terminal)", record)
   @test occursin("\"fragment_index\":$(index <= 2 ? 1 : 2)", record)
   @test occursin("\"step_index\":$(index <= 2 ? index : 1)", record)
   @test occursin("\"fragment_length\":$(index <= 2 ? 2 : 1)", record)
   @test occursin("\"bootstrap_value\":$(index <= 2 ? 0.0f0 : 0.7f0)", record)
  end
 end

 mktempdir() do directory
  checkpoint = joinpath(directory, "ppo.jls")
  learner = War1gusAI.create_trainer(
   mode=War1gusAI.MODE_TRAIN,
   checkpoint_path=checkpoint,
   seed=23,
   batch_size=6,
   rollout_fragment=16,
   ppo_epochs=2,
   checkpoint_every=1,
  )
  stages = [
   v5_state(player=4, cycle=100, candidates=[v5_candidate(),
    v5_candidate(kind=kind, actor=1, target=1, x=30, y=60, actor_mask=kind == 13 ? 1 : 0)])
   for kind in 13:18
  ]
  terminal = v5_state(player=4, cycle=100, candidates=Vector{UInt32}[], terminal_reward=1_000)
  before = model_state_snapshot(learner.policy)

  session = War1gusAI.ClientSession()
  for (index, stage) in enumerate(stages)
   War1gusAI.process_step!(learner, session, UInt32(index - 1), Int32(0), stage)
  end
  @test length(session.fragment) == 5
  @test all(step -> step.reward == 0.0f0, session.fragment)
  @test War1gusAI.process_terminal!(learner, session, UInt32(6), Int32(1_000), terminal)
  task = learner.worker_task
  @test !isnothing(task)
  War1gusAI.flush_trajectories!(learner)
  @test istaskdone(task::Task) == (learner.training_backend == :cpu)
  @test learner.update_count == 1
  @test learner.policy_generation == 1
  @test isempty(learner.pending_fragments)
  @test Flux.state(learner.policy) != before
  payload = open(deserialize, checkpoint)
  @test payload.update_count == 1
  @test payload.model_state == Flux.state(learner.policy)
  restored = War1gusAI.create_trainer(checkpoint_path=checkpoint, seed=99)
  @test restored.update_count == learner.update_count
  @test Flux.state(restored.policy) == Flux.state(learner.policy)
  legacy = joinpath(directory, "legacy.jls")
  open(legacy, "w") do io
   serialize(io, merge(payload, (catalog_version=4, reward_version=3)))
  end
  @test_throws ArgumentError War1gusAI.create_trainer(checkpoint_path=legacy, seed=99)
  incompatible = joinpath(directory, "incompatible.jls")
  open(incompatible, "w") do io
   serialize(io, merge(payload, (catalog_version=3,)))
  end
  failure = try
   War1gusAI.create_trainer(checkpoint_path=incompatible)
   nothing
  catch error
   error
  end
  @test failure isa ArgumentError
  War1gusAI.flush_trajectories!(learner)
  @test learner.update_count == 1
 end
end

@testset "terminal finalization only submits trajectory work" begin
 mktempdir() do directory
  trainer = War1gusAI.create_trainer(
   mode=War1gusAI.MODE_TRAIN,
   checkpoint_path=joinpath(directory, "terminal.jls"),
   seed=31,
   batch_size=32,
   rollout_fragment=32,
   ppo_epochs=1,
   checkpoint_every=100,
  )
  session = War1gusAI.ClientSession()
  live = v5_state(player=9, candidates=Vector{UInt32}[v5_candidate(), v5_candidate(kind=7, actor=1)])
  terminal = v5_state(player=9, candidates=Vector{UInt32}[], terminal_reward=-1_000)
  War1gusAI.process_step!(trainer, session, UInt32(0), Int32(0), live)
  @test_throws ArgumentError War1gusAI.process_terminal!(trainer, session, UInt32(1), Int32(-1_000), live)
  @test_throws ArgumentError War1gusAI.process_terminal!(trainer, session, UInt32(1), Int32(-1_000), terminal[1:end-1])
  @test !session.finalized
  @test !isnothing(session.previous)
  @test session.last_sequence == UInt32(0)
  @test isempty(trainer.pending_fragments)
  @test War1gusAI.process_terminal!(trainer, session, UInt32(1), Int32(-1_000), terminal)
  @test trainer.update_count == 0
  @test length(trainer.pending_fragments) == 1
  @test isnothing(trainer.worker_task)
  @test !War1gusAI._worker_busy_locked(trainer)
  @test !War1gusAI.process_terminal!(trainer, session, UInt32(1), Int32(-1_000), terminal)
  @test_throws ArgumentError War1gusAI.process_step!(trainer, session, UInt32(2), Int32(0), live)
  @test !isnothing(War1gusAI.flush_trajectories!(trainer))
  @test trainer.update_count == 1
 end
end

@testset "single-flight PPO preserves request servicing and generations" begin
 mktempdir() do directory
  checkpoint = joinpath(directory, "single-flight.jls")
  trainer = War1gusAI.create_trainer(
   mode=War1gusAI.MODE_TRAIN,
   checkpoint_path=checkpoint,
   seed=33,
   batch_size=1,
   rollout_fragment=32,
   ppo_epochs=1,
   checkpoint_every=1,
  )
  training = War1gusAI.ClientSession()
  partial = War1gusAI.ClientSession()
  during_update = War1gusAI.ClientSession()
  live = v5_state(player=13, candidates=Vector{UInt32}[v5_candidate(), v5_candidate(kind=7, actor=1)])
  terminal = v5_state(player=13, candidates=Vector{UInt32}[], terminal_reward=99)
  partial_live = v5_state(player=14, candidates=Vector{UInt32}[v5_candidate(), v5_candidate(kind=1, actor=1)])
  partial_terminal = v5_state(player=14, candidates=Vector{UInt32}[], terminal_reward=7)
  concurrent_live = v5_state(player=15, candidates=Vector{UInt32}[v5_candidate(), v5_candidate(kind=1, actor=1)])
  concurrent_terminal = v5_state(player=15, candidates=Vector{UInt32}[], terminal_reward=8)

  War1gusAI.process_step!(trainer, partial, UInt32(0), Int32(0), partial_live)
  War1gusAI.process_step!(trainer, partial, UInt32(1), Int32(1), partial_live)
  @test length(partial.fragment) == 1
  @test partial.fragment_generation == 0

  actor_policy = trainer.policy
  actor_optimizer = trainer.optimizer_state
  actor_state = model_state_snapshot(actor_policy)
  task = lock(trainer.lock) do
   War1gusAI.process_step!(trainer, training, UInt32(0), Int32(0), live)
   @test War1gusAI.process_terminal!(trainer, training, UInt32(1), Int32(99), terminal)
   scheduled = trainer.worker_task
   @test !isnothing(scheduled)
   @test War1gusAI._worker_busy_locked(trainer)
   @test !istaskdone(scheduled::Task)
   @test trainer.update_count == 0
   @test trainer.policy === actor_policy
   @test trainer.optimizer_state === actor_optimizer
   @test Flux.state(trainer.policy) == actor_state
   @test War1gusAI.process_step!(trainer, during_update, UInt32(0), Int32(0), concurrent_live) in 0:1
   @test !(during_update.previous::War1gusAI.Decision).collectable
   return scheduled
  end

  War1gusAI.flush_trajectories!(trainer)
  @test istaskdone(task::Task) == (trainer.training_backend == :cpu)
  @test trainer.update_count == 1
  @test trainer.policy !== actor_policy
  @test (trainer.optimizer_state === actor_optimizer) == (trainer.training_backend != :cpu)
  @test War1gusAI.process_terminal!(trainer, partial, UInt32(2), Int32(7), partial_terminal)
  @test isempty(partial.fragment)
  @test isnothing(partial.fragment_generation)
  @test War1gusAI.process_terminal!(trainer, during_update, UInt32(1), Int32(8), concurrent_terminal)
  @test (training.decisions, training.submitted_steps) == (1, 1)
  @test (partial.decisions, partial.submitted_steps) == (2, 0)
  @test (during_update.decisions, during_update.submitted_steps) == (1, 0)
  War1gusAI.flush_trajectories!(trainer)
  @test trainer.update_count == 1
  @test trainer.policy_generation == 1
  @test !War1gusAI._worker_busy_locked(trainer)
  payload = open(deserialize, checkpoint)
  @test payload.update_count == 1
 end
end

@testset "PPO worker failures reach flushes and later requests" begin
 mktempdir() do directory
  log_path = joinpath(directory, "failed-update.jsonl")
  trainer = War1gusAI.create_trainer(
   mode=War1gusAI.MODE_TRAIN,
   checkpoint_path=joinpath(directory, "failed-update.jls"),
   seed=34,
   batch_size=1,
   rollout_fragment=1,
   ppo_epochs=1,
  )
  trainer.entropy_coefficient = Float32(NaN)
  session = War1gusAI.ClientSession()
  live = v5_state(player=15, candidates=Vector{UInt32}[v5_candidate(), v5_candidate(kind=7, actor=1)])
  terminal = v5_state(player=15, candidates=Vector{UInt32}[], terminal_reward=-5)

  War1gusAI.start_event_logger!(path=log_path, stdout_io=devnull, mirror_to_stdout=false)
  try
   War1gusAI.process_step!(trainer, session, UInt32(0), Int32(0), live)
   @test War1gusAI.process_terminal!(trainer, session, UInt32(1), Int32(-5), terminal)
   task = trainer.worker_task
   @test !isnothing(task)
   @test_throws ArgumentError War1gusAI.flush_trajectories!(trainer)
   War1gusAI._stop_gpu_worker!(trainer)
   @test istaskdone(task::Task)
   @test !isnothing(trainer.worker_failure)
   @test_throws ArgumentError War1gusAI.save_checkpoint!(trainer)
   @test !isfile(trainer.checkpoint_path)
   @test_throws ArgumentError War1gusAI.process_step!(
    trainer, War1gusAI.ClientSession(), UInt32(0), Int32(0), live,
   )
  finally
   War1gusAI.stop_event_logger!()
  end
  @test any(record -> occursin("\"type\":\"ppo_update_failed\"", record), readlines(log_path))
 end
end

@testset "interleaved players finalize independently" begin
 mktempdir() do directory
  path = joinpath(directory, "interleaved.jls")
  log_path = joinpath(directory, "events.jsonl")
  trainer = War1gusAI.create_trainer(
   mode=War1gusAI.MODE_TRAIN,
   checkpoint_path=path,
   seed=35,
   batch_size=32,
   rollout_fragment=32,
   ppo_epochs=1,
   checkpoint_every=100,
  )
  first = War1gusAI.ClientSession()
  second = War1gusAI.ClientSession()
  first_live = v5_state(player=10, candidates=Vector{UInt32}[v5_candidate(), v5_candidate(kind=7, actor=1)])
  second_live = v5_state(player=11, candidates=Vector{UInt32}[v5_candidate(), v5_candidate(kind=1, actor=1)])
  first_terminal = v5_state(player=10, candidates=Vector{UInt32}[], terminal_reward=101)
  second_terminal = v5_state(player=11, candidates=Vector{UInt32}[], terminal_reward=202)

  withenv("WAR1GUS_AI_VERBOSE_LOG" => "1") do
   War1gusAI.start_event_logger!(; path=log_path, stdout_io=devnull)
   try
    War1gusAI.process_step!(trainer, first, UInt32(0), Int32(0), first_live)
    War1gusAI.process_step!(trainer, second, UInt32(0), Int32(0), second_live)
    @test War1gusAI.process_terminal!(trainer, first, UInt32(1), Int32(101), first_terminal)
    @test !War1gusAI.process_terminal!(trainer, first, UInt32(1), Int32(101), first_terminal)
    @test !second.finalized
    War1gusAI.process_step!(trainer, second, UInt32(1), Int32(31), second_live)
    @test only(second.fragment).reward == 31.0f0
    @test War1gusAI.process_terminal!(trainer, second, UInt32(2), Int32(202), second_terminal)
    @test !isnothing(War1gusAI.flush_trajectories!(trainer))
   finally
    War1gusAI.stop_event_logger!()
   end

   samples = filter(record -> occursin("\"type\":\"training_sample\"", record), readlines(log_path))
   @test count(record -> occursin("\"session_id\":10", record) && occursin("\"reward\":101", record) && occursin("\"terminal\":true", record), samples) == 1
   @test count(record -> occursin("\"session_id\":11", record) && occursin("\"reward\":202", record) && occursin("\"terminal\":true", record), samples) == 1
   @test count(record -> occursin("\"session_id\":11", record), samples) == 2
   @test all(record -> occursin("\"state\":[", record), samples)
   @test any(record -> occursin("\"next_state\":[", record), samples)
   @test all(record -> occursin("\"old_value\":", record) &&
     occursin("\"policy_generation\":0", record), samples)
   decisions = filter(record -> occursin("\"type\":\"decision_scores\"", record), readlines(log_path))
   @test length(decisions) == 3
   @test all(record -> occursin("\"policy_generation\":0", record) &&
     occursin("\"collectable\":true", record), decisions)
   credits = filter(record -> occursin("\"type\":\"credit_assignment\"", record), readlines(log_path))
   @test length(credits) == length(samples)
  end
 end
end

@testset "training samples are verbose-only diagnostics" begin
 mktempdir() do directory
  checkpoint_path = joinpath(directory, "compact.jls")
  log_path = joinpath(directory, "events.jsonl")
  trainer = War1gusAI.create_trainer(
   mode=War1gusAI.MODE_TRAIN,
   checkpoint_path=checkpoint_path,
   seed=41,
   batch_size=32,
   rollout_fragment=32,
   ppo_epochs=1,
   checkpoint_every=100,
  )
  session = War1gusAI.ClientSession()
  live = v5_state(player=12, candidates=Vector{UInt32}[v5_candidate(), v5_candidate(kind=7, actor=1)])
  terminal = v5_state(player=12, candidates=Vector{UInt32}[], terminal_reward=17)

  withenv("WAR1GUS_AI_VERBOSE_LOG" => nothing) do
   War1gusAI.start_event_logger!(path=log_path, stdout_io=devnull, mirror_to_stdout=false)
   try
    War1gusAI.process_step!(trainer, session, UInt32(0), Int32(0), live)
    @test War1gusAI.process_terminal!(trainer, session, UInt32(1), Int32(17), terminal)
    @test !isnothing(War1gusAI.flush_trajectories!(trainer))
   finally
    War1gusAI.stop_event_logger!()
   end
  end

  records = readlines(log_path)
  @test !any(record -> occursin("\"type\":\"training_sample\"", record), records)
  @test !any(record -> occursin("\"type\":\"reward_decomposition\"", record), records)
  @test !any(record -> occursin("\"type\":\"credit_assignment\"", record), records)
  @test !any(record -> occursin("\"type\":\"decision_scores\"", record), records)
  @test !any(record -> occursin("\"state\":[", record), records)
  episode = War1gusAI.parse_json_object(only(filter(record -> occursin("\"type\":\"episode_finalized\"", record), records)))
  @test episode["trained"] && episode["terminal_collected"]
  @test (episode["decisions"], episode["collected_steps"], episode["discarded_steps"]) == (1, 1, 0)
 end
end

@testset "league assigns only the configured seat to PPO" begin
 mktempdir() do directory
  checkpoint = joinpath(directory, "checkpoint.jls")
  trainer = War1gusAI.create_trainer(
   mode=War1gusAI.MODE_LEAGUE,
   checkpoint_path=checkpoint,
   seed=37,
   train_player=UInt32(0),
   batch_size=32,
   league_snapshot_every=1,
   league_max_snapshots=2,
  )
  @test length(trainer.league_snapshots) == 1
  @test dirname(only(trainer.league_snapshots)) == joinpath(directory, "league")

  train_session = War1gusAI.ClientSession()
  opponent_session = War1gusAI.ClientSession()
  train_state = v5_state(player=0, candidates=Vector{UInt32}[v5_candidate(), v5_candidate(kind=1, actor=1)])
  opponent_state = v5_state(player=1, candidates=Vector{UInt32}[v5_candidate(), v5_candidate(kind=7, actor=1)])
  @test War1gusAI.process_step!(trainer, train_session, UInt32(0), Int32(0), train_state) in 0:1
  @test War1gusAI.process_step!(trainer, opponent_session, UInt32(0), Int32(0), opponent_state) in 0:1
  @test train_session.trainable
  @test !opponent_session.trainable
  @test !isnothing(opponent_session.frozen_policy)
  @test opponent_session.frozen_policy !== trainer.policy
  # Frozen league opponents still sample actions, but never contribute PPO data.
  frozen = opponent_session.frozen_policy::War1gusAI.AiPolicy
  fill!(frozen.score_head.layers[2].weight, 0.0f0)
  fill!(frozen.score_head.layers[2].bias, 0.0f0)
  actor_state = v5_state(player=1, entities=[v5_entity(slot=1)],
   candidates=[v5_candidate(), v5_candidate(kind=13, actor=1, actor_mask=1)],)
  choices = Set(War1gusAI.process_step!(
   trainer, opponent_session, UInt32(sequence), Int32(0), actor_state,
  ) for sequence in 1:32)
  @test choices == Set(0:1)
  @test isempty(opponent_session.fragment)
 end
end

@testset "league training explores despite a wait-biased checkpoint" begin
 mktempdir() do directory
  checkpoint = joinpath(directory, "wait-biased.jls")
  policy = War1gusAI.create_policy(seed=61)
  fill!(policy.score_head.layers[2].weight, 0.0f0)
  fill!(policy.score_head.layers[2].bias, 0.0f0)
  trainer = War1gusAI.create_trainer(
   mode=War1gusAI.MODE_LEAGUE,
   checkpoint_path=checkpoint,
   policy=policy,
   seed=61,
   train_player=UInt32(0),
   batch_size=128,
   rollout_fragment=128,
  )
  War1gusAI.save_checkpoint!(trainer)
  snapshot = only(trainer.league_snapshots)
  train_session = War1gusAI.ClientSession()
  opponent_session = War1gusAI.ClientSession()
  biased_state = player -> v5_state(player=player, entities=[v5_entity(slot=1)],
   candidates=[v5_candidate(bootstrap=12_000), v5_candidate(kind=13, actor=1, actor_mask=1)],)
  train_state, opponent_state = biased_state(0), biased_state(1)
  @test War1gusAI.candidate_scores(policy, War1gusAI.parse_state(train_state))[1] -
        War1gusAI.candidate_scores(policy, War1gusAI.parse_state(train_state))[2] ≈ 12.0f0
  train_choices = Int[]
  opponent_choices = Int[]
  for sequence in 0:31
   push!(train_choices, War1gusAI.process_step!(
    trainer, train_session, UInt32(sequence), Int32(0), train_state,
   ))
   push!(opponent_choices, War1gusAI.process_step!(
    trainer, opponent_session, UInt32(sequence), Int32(0), opponent_state,
   ))
  end
  @test 1 in train_choices
  @test 1 in opponent_choices
  scores = War1gusAI.candidate_scores(policy, War1gusAI.parse_state(train_state))
  log_probabilities = War1gusAI.training_action_log_probabilities(
   scores, War1gusAI.parse_state(train_state).candidates,
  )
  @test exp(log_probabilities[1]) ≈ 0.2f0 atol = 1f-4
  @test exp(log_probabilities[2]) ≈ 0.8f0 atol = 1f-4
  @test train_session.previous.log_probability ≈ log_probabilities[last(train_choices)+1] atol = 1f-6
  @test !isempty(train_session.fragment)
  @test isempty(opponent_session.fragment)

  # The opt-in applies only to the mutable training seat. Frozen opponents
  # retain the original behavior distribution, even in the same league game.
  tempered = withenv("WAR1GUS_AI_TRAIN_TEMPERATURE" => "20") do
   War1gusAI.create_trainer(
    mode=War1gusAI.MODE_LEAGUE, checkpoint_path=checkpoint,
    league_snapshot_override=snapshot, seed=61, train_player=UInt32(0),
    batch_size=128, rollout_fragment=128, training_device=:cpu,
   )
  end
  @test tempered.training_temperature == 20.0f0
  frozen = War1gusAI._load_frozen_policy(tempered, snapshot)
  expected_rng = MersenneTwister(61)
  tempered_train = War1gusAI.ClientSession()
  tempered_opponent = War1gusAI.ClientSession()
  withenv("WAR1GUS_AI_TRAIN_TEMPERATURE" => "2") do
   for sequence in 0:15
    for (session, state, temperature) in (
     (tempered_train, train_state, 20.0f0),
     (tempered_opponent, opponent_state, nothing),
    )
     observation = War1gusAI.parse_state(state)
     active_policy = session === tempered_train ? tempered.policy : frozen
     log_probs = War1gusAI.training_action_log_probabilities(
      War1gusAI.candidate_scores(active_policy, observation), observation.candidates; temperature,
     )
     expected = War1gusAI._sample_from_log_probabilities(log_probs, expected_rng)
     actual = War1gusAI.process_step!(tempered, session, UInt32(sequence), Int32(0), state)
     @test actual == expected
     @test session.previous.log_probability ≈ log_probs[actual+1] atol = 1f-6
    end
   end
  end
  @test !isempty(tempered_train.fragment)
  @test isempty(tempered_opponent.fragment)

  single_wait = player -> v5_state(player=player, candidates=[v5_candidate(bootstrap=12_000)])
  @test War1gusAI.process_step!(
   trainer, train_session, UInt32(32), Int32(0), single_wait(0),
  ) == 0
  @test War1gusAI.process_step!(
   trainer, opponent_session, UInt32(32), Int32(0), single_wait(1),
  ) == 0
  @test isempty(opponent_session.fragment)

  evaluation = withenv(
   "WAR1GUS_AI_EVAL_TRAINING_MIXTURE" => nothing,
   "WAR1GUS_AI_TRAIN_TEMPERATURE" => "20",
  ) do
   War1gusAI.create_trainer(
    mode=War1gusAI.MODE_LEAGUE_EVALUATE,
    checkpoint_path=checkpoint,
    league_snapshot_override=snapshot,
    seed=67,
    train_player=UInt32(0),
   )
  end
  for state in (train_state, opponent_state)
   session = War1gusAI.ClientSession()
   @test all(
    War1gusAI.process_step!(evaluation, session, UInt32(sequence), Int32(0), state) == 0
    for sequence in 0:15
   )
   @test isempty(session.fragment)
  end
  @test !evaluation.eval_training_mixture
  @test isnothing(evaluation.training_temperature)
  original_checkpoint, original_snapshot = read(checkpoint), read(snapshot)
  exploratory = withenv(
   "WAR1GUS_AI_EVAL_TRAINING_MIXTURE" => "1",
   "WAR1GUS_AI_TRAIN_TEMPERATURE" => "20",
  ) do
   War1gusAI.create_trainer(
    mode=War1gusAI.MODE_LEAGUE_EVALUATE,
    checkpoint_path=checkpoint,
    league_snapshot_override=snapshot,
    seed=67,
    train_player=UInt32(0),
   )
  end
  @test exploratory.eval_training_mixture
  @test !War1gusAI.is_training(exploratory)
  @test isnothing(exploratory.training_temperature)
  expected_rng = MersenneTwister(67)
  exploratory_sessions = (War1gusAI.ClientSession(), War1gusAI.ClientSession())
  exploratory_choices = (Int[], Int[])
  for sequence in 0:31
   for (session, state, choices) in zip(
    exploratory_sessions, (train_state, opponent_state), exploratory_choices,
   )
    actual = War1gusAI.process_step!(
     exploratory, session, UInt32(sequence), Int32(0), state,
    )
    active_policy = session.trainable ? exploratory.policy : session.frozen_policy::War1gusAI.AiPolicy
    observation = War1gusAI.parse_state(state)
    expected = War1gusAI._sample_from_log_probabilities(
     War1gusAI.training_action_log_probabilities(
      War1gusAI.candidate_scores(active_policy, observation), observation.candidates,
     ),
     expected_rng,
    )
    @test actual == expected
    push!(choices, actual)
    @test isempty(session.fragment)
    @test !(session.previous::War1gusAI.Decision).collectable
   end
  end
  @test 1 in exploratory_choices[1]
  @test 1 in exploratory_choices[2]
  @test exploratory_sessions[1].trainable
  @test !exploratory_sessions[2].trainable
  @test exploratory.update_count == trainer.update_count
  @test isempty(exploratory.pending_fragments)
  @test isnothing(exploratory.worker_task)
  @test isnothing(War1gusAI.flush_trajectories!(exploratory))
  War1gusAI.save_checkpoint!(exploratory)
  @test read(checkpoint) == original_checkpoint
  @test read(snapshot) == original_snapshot
  @test exploratory.league_snapshots == [snapshot]
 end
end

@testset "league evaluation and read-only guard never update or save" begin
 mktempdir() do directory
  checkpoint = joinpath(directory, "current.jls")
  league_pool = joinpath(directory, "heldout-league")
  trainer = War1gusAI.create_trainer(
   mode=War1gusAI.MODE_LEAGUE,
   checkpoint_path=checkpoint,
   league_path=league_pool,
   seed=47,
   train_player=UInt32(0),
  )
  War1gusAI.save_checkpoint!(trainer)
  snapshot = only(trainer.league_snapshots)
  forced = War1gusAI.create_trainer(
   mode=War1gusAI.MODE_LEAGUE,
   checkpoint_path=checkpoint,
   league_path=league_pool,
   league_snapshot_override=snapshot,
   league_max_snapshots=1,
   seed=49,
   train_player=UInt32(0),
  )
  original = read(snapshot)
  @test_throws ArgumentError War1gusAI._save_league_snapshot_locked!(forced)
  @test read(snapshot) == original
  forced.update_count = 1
  lock(forced.lock) do
   War1gusAI._save_league_snapshot_locked!(forced)
  end
  @test ispath(snapshot)
  @test forced.league_snapshots == [snapshot]

  evaluation = withenv(
   "WAR1GUS_AI_LEAGUE_DIR" => league_pool,
   "WAR1GUS_AI_SNAPSHOT" => snapshot,
  ) do
   War1gusAI.create_trainer(
    mode=War1gusAI.MODE_LEAGUE_EVALUATE,
    checkpoint_path=checkpoint,
    seed=53,
    train_player=UInt32(0),
   )
  end
  @test War1gusAI.is_league(evaluation)
  @test War1gusAI.is_league_evaluation(evaluation)
  @test !War1gusAI.is_training(evaluation)
  @test War1gusAI.league_directory(evaluation) == league_pool
  @test evaluation.league_snapshot_override == snapshot
  @test Flux.state(evaluation.policy) == Flux.state(trainer.policy)

  train_session = War1gusAI.ClientSession()
  opponent_session = War1gusAI.ClientSession()
  train_state = v5_state(player=0, candidates=Vector{UInt32}[v5_candidate(), v5_candidate(kind=1, actor=1)])
  opponent_state = v5_state(player=1, candidates=Vector{UInt32}[v5_candidate(), v5_candidate(kind=7, actor=1)])
  terminal = v5_state(player=0, candidates=Vector{UInt32}[], terminal_reward=1_000)
  @test War1gusAI.process_step!(evaluation, train_session, UInt32(0), Int32(0), train_state) in 0:1
  @test War1gusAI.process_step!(evaluation, opponent_session, UInt32(0), Int32(0), opponent_state) in 0:1
  @test train_session.trainable
  @test !opponent_session.trainable
  @test !isnothing(opponent_session.frozen_policy)
  @test War1gusAI.process_terminal!(evaluation, train_session, UInt32(1), Int32(1_000), terminal)
  @test evaluation.update_count == 0
  @test isempty(evaluation.pending_fragments)
  @test !War1gusAI._worker_busy_locked(evaluation)
  @test isnothing(evaluation.worker_task)

  read_only_path = joinpath(directory, "read-only.jls")
  readonly = withenv("WAR1GUS_AI_READ_ONLY" => "true") do
   War1gusAI.create_trainer(mode=War1gusAI.MODE_TRAIN, checkpoint_path=read_only_path, seed=59)
  end
  @test !War1gusAI.is_training(readonly)
  War1gusAI.save_checkpoint!(readonly)
  @test !ispath(read_only_path)
  readonly_session = War1gusAI.ClientSession()
  readonly_live = v5_state(player=8, candidates=Vector{UInt32}[v5_candidate(), v5_candidate(kind=7, actor=1)])
  readonly_terminal = v5_state(player=8, candidates=Vector{UInt32}[], terminal_reward=-1_000)
  War1gusAI.process_step!(readonly, readonly_session, UInt32(0), Int32(0), readonly_live)
  War1gusAI.process_terminal!(readonly, readonly_session, UInt32(1), Int32(-1_000), readonly_terminal)
  @test readonly.update_count == 0
  @test !ispath(read_only_path)
  @test !War1gusAI._worker_busy_locked(readonly)
  @test isnothing(readonly.worker_task)
 end
end

@testset "v10 checkpoints and explicit v4 through v9 migrations" begin
 mktempdir() do directory
  path = joinpath(directory, "trajectory.jls")
  trainer = War1gusAI.create_trainer(mode=War1gusAI.MODE_TRAIN, checkpoint_path=path, seed=41)
  War1gusAI.save_checkpoint!(trainer)
  payload = open(deserialize, path)
  @test (payload.version, payload.protocol_version, payload.policy_version) == (10, 5, 8)
  @test (payload.header_words, payload.entity_words, payload.candidate_words) == (22, 19, 13)
  @test (payload.header_features, payload.entity_features, payload.candidate_features) == (38, 64, 136)
  for incompatible in ((version=8,), (protocol_version=4,), (header_features=22,), (entity_words=14,),
   (entity_features=52,), (catalog_version=9,), (policy_version=6,),
   (candidate_words=12,), (candidate_features=131,))
   open(path, "w") do io
    serialize(io, merge(payload, incompatible))
   end
   @test_throws ArgumentError War1gusAI.create_trainer(mode=War1gusAI.MODE_INFERENCE, checkpoint_path=path)
  end
  legacy_metadata = Base.structdiff(payload, (header_features=38,))
  open(path, "w") do io
   serialize(io, legacy_metadata)
  end
  @test_throws ArgumentError War1gusAI.create_trainer(mode=War1gusAI.MODE_INFERENCE, checkpoint_path=path)

  # Nonzero biases and Adam moments distinguish a weight import from a fresh policy
  # or a continuation with the legacy optimizer.
  function warmed_legacy_optimizer!(legacy)
   optimizer = Flux.setup(War1gusAI._ppo_optimizer(), legacy)
   warmup = Flux.withgradient(legacy) do policy
    sum(policy.header_encoder.bias) + sum(policy.entity_encoder.bias) +
    sum(policy.candidate_encoder.bias) + sum(policy.score_head.layers[2].bias) +
    sum(policy.value_head.layers[2].bias)
   end
   Flux.update!(optimizer, legacy, warmup.grad[1])
   return optimizer
  end
  old_policy = War1gusAI.create_policy(seed=41)
  v9 = War1gusAI.AiPolicy(old_policy.header_encoder, old_policy.entity_encoder,
   Flux.Dense(old_policy.candidate_encoder.weight[:, 1:135], true, tanh),
   old_policy.score_head, old_policy.value_head)
  opt9 = warmed_legacy_optimizer!(v9)
  p9 = merge(payload, (version=9, policy_version=7, candidate_features=135,
                       model_state=Flux.state(v9), optimizer_state=opt9))
  src9, dst9 = joinpath(directory, "v9.jls"), joinpath(directory, "from-v9.jls")
  for bad in (merge(p9, (candidate_features=136,)), merge(p9, (policy_version=8,)))
   serialize(src9, bad)
   @test_throws ArgumentError War1gusAI.migrate_checkpoint!(src9, dst9)
   @test !ispath(dst9)
  end
  serialize(src9, p9)
  @test_throws ArgumentError War1gusAI.create_trainer(mode=War1gusAI.MODE_INFERENCE, checkpoint_path=src9)
  @test War1gusAI.migrate_checkpoint!(src9, dst9).inference_parity
  migrated9 = deserialize(dst9).model_state
  @test migrated9.candidate_encoder.weight[:, 1:135] == v9.candidate_encoder.weight
  @test all(iszero, migrated9.candidate_encoder.weight[:, War1gusAI.RESERVE_COLUMN])
  @test migrated9.score_head == p9.model_state.score_head
  v8 = War1gusAI.AiPolicy(old_policy.header_encoder, old_policy.entity_encoder,
   Flux.Dense(old_policy.candidate_encoder.weight[:, 1:131], true, tanh),
   old_policy.score_head, old_policy.value_head)
  opt8 = warmed_legacy_optimizer!(v8)
  p8 = merge(payload, (version=8, policy_version=6, candidate_features=131,
                       model_state=Flux.state(v8), optimizer_state=opt8))
  src8, dst8 = joinpath(directory, "v8.jls"), joinpath(directory, "from-v8.jls")
  for bad in (merge(p8, (candidate_features=135,)), merge(p8, (header_features=22,)),
              Base.structdiff(p8, (header_features=38,)), merge(p8, (policy_version=7,)))
   serialize(src8, bad)
   @test_throws ArgumentError War1gusAI.migrate_checkpoint!(src8, dst8)
   @test !ispath(dst8)
  end
  serialize(src8, p8)
  @test War1gusAI.migrate_checkpoint!(src8, dst8).inference_parity
  migrated8 = deserialize(dst8).model_state
  @test migrated8.header_encoder == p8.model_state.header_encoder
  @test migrated8.candidate_encoder.weight[:, 1:131] == v8.candidate_encoder.weight
  @test all(iszero, migrated8.candidate_encoder.weight[:, 132:end])
  old_header = Flux.Dense(old_policy.header_encoder.weight[:, 1:22], true, tanh)
  legacy_v7 = War1gusAI.AiPolicy(old_header, old_policy.entity_encoder,
   Flux.Dense(old_policy.candidate_encoder.weight[:, 1:115], true, tanh),
   old_policy.score_head, old_policy.value_head)
  v7_optimizer = warmed_legacy_optimizer!(legacy_v7)
  v7_payload = merge(legacy_metadata, (version=7, policy_version=5, candidate_features=115,
   update_count=37, model_state=Flux.state(legacy_v7), optimizer_state=v7_optimizer,
   migration_source=(source="earlier", version=6)))
  source_v7 = joinpath(directory, "source-v7.jls")
  destination_v7 = joinpath(directory, "migrated-v7.jls")
  open(source_v7, "w") do io
   serialize(io, v7_payload)
  end
  bytes_v7 = read(source_v7)
  @test_throws ArgumentError War1gusAI.create_trainer(mode=War1gusAI.MODE_INFERENCE, checkpoint_path=source_v7)
  @test_throws ArgumentError War1gusAI.migrate_v6_checkpoint!(source_v7, destination_v7)
  migration_v7 = War1gusAI.migrate_v7_checkpoint!(source_v7, destination_v7)
  @test migration_v7.inference_parity
  @test (migration_v7.source_version, migration_v7.source_update_count) == (7, 37)
  @test read(source_v7) == bytes_v7
  @test_throws ArgumentError War1gusAI.migrate_checkpoint!(source_v7, destination_v7)
  migrated_v7 = open(deserialize, destination_v7)
  provenance = migrated_v7.migration_source
  @test provenance.inference_parity
  @test (provenance.version, provenance.policy_version, provenance.update_count) == (7, 5, 37)
  @test provenance.source == abspath(source_v7)
  @test provenance.previous_migration_source == v7_payload.migration_source
  restored_v7 = War1gusAI.create_policy(seed=17)
  fresh = Flux.setup(War1gusAI._ppo_optimizer(), restored_v7)
  loaded = War1gusAI.load_policy_checkpoint!(destination_v7, restored_v7, fresh)
  @test loaded.loaded && loaded.update_count == 37
  @test same_optimizer_state(loaded.optimizer_state, fresh)
  @test Flux.state(restored_v7) == migrated_v7.model_state
  @test restored_v7.header_encoder.weight[:, 1:22] == old_header.weight
  @test all(iszero, restored_v7.header_encoder.weight[:, 23:end])
  @test restored_v7.header_encoder.bias == old_header.bias
  @test restored_v7.candidate_encoder.weight[:, 1:115] == legacy_v7.candidate_encoder.weight
  @test all(iszero, restored_v7.candidate_encoder.weight[:, 116:end])
  @test restored_v7.candidate_encoder.bias == legacy_v7.candidate_encoder.bias
  for layer in (:entity_encoder, :score_head, :value_head)
   @test getproperty(migrated_v7.model_state, layer) == getproperty(v7_payload.model_state, layer)
  end

  # Evaluate the archived actor and critic using only the original inputs.
  observations = representative_ppo_observations()
  push!(observations, War1gusAI.parse_state(v5_state(candidates=[
   v5_candidate(), v5_candidate(kind=13, actor=1, actor_mask=0x04000001)])))
  workspace = War1gusAI.InferenceWorkspace()
  for observation in observations
   scores, value = War1gusAI._inference_forward!(workspace, restored_v7, observation)
   header = legacy_v7.header_encoder(workspace.header_input[1:22])
   embeddings = [legacy_v7.entity_encoder(workspace.entity_input[:, i]) for i in eachindex(observation.entities)]
   context = War1gusAI._entity_context(embeddings)
   global_context = header .+ context
   expected_scores = map(eachindex(observation.candidates)) do i
    candidate = observation.candidates[i]
    encoded = legacy_v7.candidate_encoder(workspace.candidate_input[1:115, i])
    actor = War1gusAI._entity_embedding_or_zero(embeddings, War1gusAI.candidate_actor(candidate))
    target = War1gusAI._entity_embedding_or_zero(embeddings, War1gusAI.candidate_target(candidate))
    only(legacy_v7.score_head(vcat(global_context, encoded, actor, target))) +
     War1gusAI.candidate_bootstrap_score(candidate)
   end
   @test scores ≈ expected_scores atol=2f-5 rtol=2f-5
   @test value ≈ only(legacy_v7.value_head(vcat(global_context, context))) atol=2f-5 rtol=2f-5
  end
  invalid_v7 = joinpath(directory, "invalid-v7.jls")
  invalid_output = joinpath(directory, "invalid-v7-output.jls")
  for incompatible in ((protocol_version=4,), (header_features=38,), (entity_features=52,),
   (candidate_features=131,), (candidate_words=12,), (catalog_version=9,), (reward_version=3,),
   (policy_version=6,), (ppo_version=2,), (algorithm="other",), (update_count=-1,),
   (model_state=payload.model_state,), (optimizer_state=payload.optimizer_state,))
   open(invalid_v7, "w") do io
    serialize(io, merge(v7_payload, incompatible))
   end
   @test_throws ArgumentError War1gusAI.migrate_checkpoint!(invalid_v7, invalid_output)
   @test !ispath(invalid_output)
  end
  open(invalid_v7, "w") do io
   serialize(io, Base.structdiff(v7_payload, (candidate_features=115,)))
  end
  @test_throws ArgumentError War1gusAI.migrate_v7_checkpoint!(invalid_v7, invalid_output)
  @test !ispath(invalid_output)

  old_entity = Flux.Dense(52 => War1gusAI.EMBED_DIM, tanh)
  old_candidate = Flux.Dense(90 => War1gusAI.EMBED_DIM, tanh)
  legacy_v6 = War1gusAI.AiPolicy(old_header, old_entity,
   old_candidate, old_policy.score_head, old_policy.value_head)
  old_optimizer = warmed_legacy_optimizer!(legacy_v6)
  old_payload = merge(legacy_metadata, (version=6, protocol_version=4, entity_features=52,
   candidate_words=12, candidate_features=90, policy_version=4,
   model_state=Flux.state(legacy_v6), optimizer_state=old_optimizer,
   migration_source=(source="earlier", version=5)))
  source_v6 = joinpath(directory, "source-v6.jls")
  open(source_v6, "w") do io
   serialize(io, old_payload)
  end
  source_bytes = read(source_v6)
  @test_throws ArgumentError War1gusAI.create_trainer(
   mode=War1gusAI.MODE_INFERENCE, checkpoint_path=source_v6)
  destination = joinpath(directory, "migrated-v6.jls")
  migration = War1gusAI.migrate_v6_checkpoint!(source_v6, destination)
  @test migration.source_version == 6
  @test !migration.inference_parity
  @test migration.source_update_count == old_payload.update_count
  @test read(source_v6) == source_bytes
  @test_throws ArgumentError War1gusAI.migrate_v6_checkpoint!(source_v6, destination)
  migrated = open(deserialize, destination)
  @test (migrated.version, migrated.protocol_version, migrated.policy_version) == (10, 5, 8)
  @test migrated.migration_source.source == abspath(source_v6)
  @test migrated.migration_source.previous_migration_source == old_payload.migration_source
  @test !migrated.migration_source.inference_parity
  @test migrated.update_count == old_payload.update_count
  @test same_optimizer_state(migrated.optimizer_state,
   Flux.setup(War1gusAI._ppo_optimizer(), War1gusAI.create_policy(seed=0)))
  restored = War1gusAI.create_trainer(mode=War1gusAI.MODE_INFERENCE, checkpoint_path=destination).policy
  @test restored.entity_encoder.weight[:, 1:47] == old_entity.weight[:, 2:48]
  @test all(iszero, restored.entity_encoder.weight[:, 48])
  @test restored.entity_encoder.weight[:, 49:51] == old_entity.weight[:, 50:52]
  @test all(iszero, restored.entity_encoder.weight[:, 52:64])
  @test restored.candidate_encoder.weight[:, 1] == old_candidate.weight[:, 1]
  @test restored.candidate_encoder.weight[:, 2:88] == old_candidate.weight[:, 4:90]
  @test all(iszero, restored.candidate_encoder.weight[:, 89:end])
  for layer in (:score_head, :value_head)
   @test getproperty(Flux.state(restored), layer) == getproperty(Flux.state(legacy_v6), layer)
  end
  @test restored.entity_encoder.bias == old_entity.bias
  @test restored.candidate_encoder.bias == old_candidate.bias
  for incompatible in ((catalog_version=9,), (entity_features=14,),
   (candidate_features=12,), (optimizer_state=payload.optimizer_state,))
   invalid = joinpath(directory, "invalid-v6.jls")
   open(invalid, "w") do io
    serialize(io, merge(old_payload, incompatible))
   end
   @test_throws ArgumentError War1gusAI.migrate_v6_checkpoint!(invalid,
    joinpath(directory, "invalid-v6-output.jls"))
  end
  old_small_entity = Flux.Dense(14 => War1gusAI.EMBED_DIM, tanh)
  legacy_v5 = War1gusAI.AiPolicy(old_header, old_small_entity,
   old_candidate, old_policy.score_head, old_policy.value_head)
  v5_payload = Base.structdiff(merge(old_payload, (
    version=5, protocol_version=3, entity_words=14,
    model_state=Flux.state(legacy_v5),
    optimizer_state=Flux.setup(War1gusAI._ppo_optimizer(), legacy_v5))),
   NamedTuple{(:entity_features,)}((52,)))
  source_v5 = joinpath(directory, "source-v5.jls")
  open(source_v5, "w") do io
   serialize(io, v5_payload)
  end
  migrated_v5 = joinpath(directory, "migrated-v5.jls")
  @test !War1gusAI.migrate_v5_checkpoint!(source_v5, migrated_v5).inference_parity
  restored_v5 = War1gusAI.create_trainer(mode=War1gusAI.MODE_INFERENCE,
   checkpoint_path=migrated_v5).policy
  @test restored_v5.entity_encoder.weight[:, 1:13] == old_small_entity.weight[:, 2:14]
  @test all(iszero, restored_v5.entity_encoder.weight[:, 14:64])
  @test restored_v5.candidate_encoder.weight[:, 1] == old_candidate.weight[:, 1]
  @test restored_v5.candidate_encoder.weight[:, 2:88] == old_candidate.weight[:, 4:90]
  @test all(iszero, restored_v5.candidate_encoder.weight[:, 89:end])
  small_candidate = Flux.Dense(12 => War1gusAI.EMBED_DIM, tanh)
  legacy_v4 = War1gusAI.AiPolicy(old_header, old_small_entity,
   small_candidate, old_policy.score_head, old_policy.value_head)
  v4_payload = Base.structdiff(merge(v5_payload, (
    version=4, catalog_version=9, policy_version=3,
    model_state=Flux.state(legacy_v4),
    optimizer_state=Flux.setup(War1gusAI._ppo_optimizer(), legacy_v4))),
   NamedTuple{(:candidate_features, :migration_source)}((90, nothing)))
  source_v4 = joinpath(directory, "source-v4.jls")
  open(source_v4, "w") do io
   serialize(io, v4_payload)
  end
  migrated_v4 = joinpath(directory, "migrated-v4.jls")
  @test !War1gusAI.migrate_checkpoint!(source_v4, migrated_v4).inference_parity
  restored_v4 = War1gusAI.create_trainer(mode=War1gusAI.MODE_INFERENCE,
   checkpoint_path=migrated_v4).policy
  @test restored_v4.candidate_encoder.weight[:, 1] == small_candidate.weight[:, 1]
  @test restored_v4.candidate_encoder.weight[:, 2:10] == small_candidate.weight[:, 4:12]
  @test all(iszero, restored_v4.candidate_encoder.weight[:, 11:end])
  @test restored_v4.entity_encoder.weight[:, 1:13] == old_small_entity.weight[:, 2:14]
  @test all(iszero, restored_v4.entity_encoder.weight[:, 14:64])
  for imported in (restored, restored_v5, restored_v4)
   @test imported.header_encoder.weight[:, 1:22] == old_header.weight
   @test all(iszero, imported.header_encoder.weight[:, 23:end])
   @test imported.header_encoder.bias == old_header.bias
  end
  open(path, "w") do io
   serialize(io, (version=3, obsolete_checkpoint=true, update_count=0))
  end
  @test_throws ArgumentError War1gusAI.create_trainer(mode=War1gusAI.MODE_INFERENCE, checkpoint_path=path)
  reset = War1gusAI.create_trainer(mode=War1gusAI.MODE_RESET_TRAIN, checkpoint_path=path, seed=43)
  @test reset.update_count == 0
  @test !ispath(path)
 end
end

@testset "semantic state is invariant to entity order and structural IDs" begin
 entities = [v5_entity(slot=12, relation=0, role=1, hp=27, goal=2),
  v5_entity(slot=29, relation=2, role=3, hp=73, goal=3),
  v5_entity(slot=48, relation=1, role=2, hp=41, goal=1)]
 candidates = [v5_candidate(),
  v5_candidate(kind=6, actor=1, target=2, auxiliary=0x4001, bootstrap=10_000),
  v5_candidate(kind=7, actor=2, target=3, auxiliary=0x1002, bootstrap=-10_000),
  v5_candidate(kind=8, actor=3, target=1, auxiliary=0x8001, bootstrap=-10_000)]
 original = War1gusAI.parse_state(v5_state(; entities, candidates))
 # old index 1 -> new 3, 2 -> new 1, 3 -> new 2; physical slot
 # renumbering is independent of that permutation.
 old_to_new = (3, 1, 2)
 permutation = (2, 3, 1)
 reordered = [copy(entities[index]) for index in permutation]
 for (index, entity) in enumerate(reordered)
  entity[1] = UInt32((91, 14, 63)[index])
  entity[17] = UInt32(old_to_new[Int(entity[17])])
 end
 remapped = [copy(candidate) for candidate in candidates]
 for candidate in remapped
  for field in (2, 3)
   candidate[field] = iszero(candidate[field]) ? UInt32(0) : UInt32(old_to_new[Int(candidate[field])])
  end
 end
 # Candidate catalog order is independent of entity order, too.
 remapped = remapped[[1, 4, 2, 3]]
 permuted = War1gusAI.parse_state(v5_state(entities=reordered, candidates=remapped))
 policy = War1gusAI.create_policy(seed=789)
 first_scores, first_value = War1gusAI._policy_forward(policy, original)
 second_scores, second_value = War1gusAI._policy_forward(policy, permuted)
 @test first_scores ≈ second_scores[[1, 3, 4, 2]] atol = 3f-5 rtol = 3f-5
 @test first_value ≈ second_value atol = 3f-5 rtol = 3f-5
 @test argmax(first_scores) == 2
 @test argmax(second_scores) == 3
 workspace = War1gusAI.InferenceWorkspace()
 native_scores, native_value = War1gusAI._inference_forward!(workspace, policy, permuted)
 @test native_scores ≈ second_scores atol = 3f-5 rtol = 3f-5
 @test native_value ≈ second_value atol = 3f-5 rtol = 3f-5
 @test workspace.entity_input[52:64, 3] == workspace.entity_input[1:13, 1]
 @test workspace.entity_input[52:64, 1] == workspace.entity_input[1:13, 2]
 step = War1gusAI.TrajectoryStep(permuted, 2, 0f0, 0f0, 0f0, false, UInt32(0))
 batch = War1gusAI._pack_ppo_batch([step], Float32[0], Float32[1])
 @test batch.entities[:, 1:3] == workspace.entity_input[:, 1:3]
 gradient = Flux.withgradient(policy) do trained
  War1gusAI._supervised_loss(trained, batch)
 end
 @test any(!iszero, @view gradient.grad[1].entity_encoder.weight[:, 52:64])
end

@testset "offline gradients stay inside uneven catalogs including a wait-only state" begin
 scores = Float32[0, 0, 1200, -1000, 0, 1000]
 offsets = [1, 3, 4, 7]
 actions = [2, 3, 4]
 result = Flux.withgradient(s -> War1gusAI._catalog_loss(s, offsets, actions) / 3f0, scores)
 @test result.val ≈ (log(2f0) + 2000f0) / 3f0
 @test result.grad[1] ≈ Float32[0.5, -0.5, 0, -1, 0, 1] ./ 3f0
end

@testset "economy and tactics from observed orders, not structural IDs" begin
 function unit(role, action; relation=0, flags=0, kwargs...)
  record = v5_entity(; relation, role, kwargs...)
  record[11] = UInt32(16 * action + flags)
  return record
 end
 entities = [unit(1, 20; resource=1), unit(1, 20; resource=2), unit(1, 17), unit(1, 1; flags=8),
             unit(2, 10), unit(4, 1; flags=10), unit(3, 13; flags=2), unit(8, 1; flags=9),
             unit(14, 0; relation=2, x=29), unit(2, 0; relation=1, x=14, y=28, flags=2, hp=30),
             unit(9, 0; relation=1, flags=1)]
 choices = [v5_candidate(), v5_candidate(kind=15, actor=8, target=10, verb=13),
            v5_candidate(kind=16, actor=4, verb=19, x=22, gold=700, wood=200),
            v5_candidate(kind=16, actor=4, verb=11, x=22, y=0),
            v5_candidate(kind=17, actor=4, verb=19, x=22, y=0)]
 state = v5_state(; entities, candidates=choices)
 state[7] = state[8] # All capacity used, with a train order still in progress.
 obs = War1gusAI.parse_state(state)
 header = War1gusAI.encode_header(obs)
 @test header[23:38] ≈ Float32[-1/8, 4/8, 1/4, 1/4, 1/4, 1/2, 1/2, 1/4, 1/2, 1/2,
                              1/2, 1/12, 1/8, 0, 1/12, 1/12]
 entities[9][5] = 28
 near = War1gusAI.parse_state(v5_state(; entities))
 @test War1gusAI.encode_header(near)[36] == 1f0
 inputs = hcat((War1gusAI.encode_candidate(c, obs) for c in obs.candidates)...)
 @test all(iszero, inputs[116:end, 1])
 @test inputs[116:131, 2] ≈ Float32[1,0,0,0, 0,1,0,0,1,1/2, 6/24,8/24,8/24,1/9, 0,0]
 @test inputs[126:131, 3] ≈ Float32[2/24,0,2/24,1/3,-200/500,300/500]
 @test inputs[126:129, 4] == inputs[126:129, 5] ≈ Float32[2/24,20/24,20/24,1/21]
 step = War1gusAI.TrajectoryStep(obs, 1, 0f0, 0f0, 0f0, false, UInt32(0))
 batch = War1gusAI._pack_ppo_batch([step], Float32[0], Float32[1])
 workspace = War1gusAI.InferenceWorkspace()
 policy = War1gusAI.create_policy(seed=680)
 scores, value = War1gusAI._inference_forward!(workspace, policy, obs)
 @test workspace.header_input == batch.headers[:, 1] == header
 @test workspace.candidate_input[:, 1:5] == batch.candidates == inputs
 @test scores ≈ War1gusAI.candidate_scores(policy, obs) atol=3f-5
 @test value ≈ War1gusAI.value_estimate(policy, obs) atol=3f-5
end

@testset "Construction distinguishes a foundation from a ready building" begin
 worker = v5_entity(role=1, relation=0)
 hall = v5_entity(slot=2, role=2, relation=0)
 road = v5_entity(slot=3, role=14, relation=2)
 for race in ("human", "orc"), (kind, role) in (("farm", 3), ("barracks", 4))
  building = v5_entity(slot=4, role=role, relation=0)
  function features(count, ready)
   chosen = v5_candidate(kind=14, actor=1, verb=19, ready=ready,
                         auxiliary=War1gusAI._action_hash("build-at:unit-$race-$kind"))
   entities = [worker, hall, road]
   if count > 0
    building[11] = (ready == 1 ? 1 : 13) << 4
    push!(entities, building)
   end
   obs = War1gusAI.parse_state(v5_state(; entities, candidates=[v5_candidate(), chosen]))
   return War1gusAI.encode_candidate(obs.candidates[2], obs)[134]
  end
  @test features(0, 0) == 0
  @test features(1, 0) == 1
  @test features(1, 1) == 0
 end
end

@testset "Economy features belong to the local producer and offered decision" begin
 hall = v5_entity(slot=1, role=2, relation=0, x=12)
 remote = v5_entity(slot=2, role=2, relation=0, x=66)
 road = v5_entity(slot=3, role=14, relation=2, x=14)
 miner = v5_entity(slot=4, role=1, relation=0, resource=1)
 miner[11] = 20 << 4
 worker = v5_entity(slot=5, role=1, relation=0)
 build, train = 1 << 18, 1 << 22
 choices = [v5_candidate(), v5_candidate(kind=13, actor=1, actor_mask=build),
            v5_candidate(kind=13, actor=2, actor_mask=build | train),
            v5_candidate(kind=13, actor=2, actor_mask=train),
            v5_candidate(kind=14, actor=5, verb=15), v5_candidate(kind=14, actor=5, verb=11),
            v5_candidate(kind=13, actor=1, actor_mask=build | train)]
 entities = [hall, remote, road, miner, worker, v5_entity(slot=6, role=14, relation=2, x=17)]
 obs = War1gusAI.parse_state(v5_state(; entities, candidates=choices))
 inputs = hcat((War1gusAI.encode_candidate(c, obs) for c in obs.candidates)...)
 econ = inputs[War1gusAI.ECONOMY_COLUMNS, :]
 @test all(iszero, econ[:, [1,4,5,7]])
 @test econ[:,2] == Float32[0,1/16,0,0]
 @test econ[:,3] == Float32[1,0,0,0]
 @test econ[:,6] == Float32[0,0,0,1]
 miner[11] = 0
 opening = War1gusAI.parse_state(v5_state(; entities, candidates=choices))
 @test iszero(War1gusAI.encode_candidate(opening.candidates[3], opening)[132])
 step = War1gusAI.TrajectoryStep(obs, 2, 0f0, 0f0, 0f0, false, UInt32(0))
 batch = War1gusAI._pack_ppo_batch([step], Float32[0], Float32[1])
 policy = War1gusAI.create_policy(seed=11)
 scores = War1gusAI.candidate_scores(policy, obs)
 @test War1gusAI._inference_scores!(War1gusAI.InferenceWorkspace(), policy, obs) ≈ scores atol=3f-5
 @test War1gusAI._packed_forward(policy, batch; actor_only=true) ≈ scores atol=3f-5
end

@testset "Pressure fit preserves first roads and learns from unambiguous waits" begin
 mktempdir() do root
  hall = v5_entity(slot=1, role=2, relation=0)
  hall[11] = 0x1a # idle nonattacking building
  roads = [v5_entity(slot=i+1, role=14, relation=2, x=20+i) for i in 1:3]
  function menu(n, mask)
   v5_state(entities=[hall, roads[1:n]...], candidates=[v5_candidate(), v5_candidate(kind=13, actor=1, actor_mask=mask)])
  end
  build, train, hold, cancel = 1 << 18, 1 << 22, 1 << 1, 1 << 6
  policy = War1gusAI.create_policy(seed=478)
  original = deepcopy(policy)
  function replay(name, state)
   path = joinpath(root, name * ".jsonl")
   write(path, War1gusAI._event_line("war1gus-ai.demonstration", 0.0, (; state, selected=0)))
   return path
  end
  single = replay("hold", menu(0, hold))
  job = replay("job", menu(0, cancel))
  fit(state) = War1gusAI._pressure_directions(policy, [replay("roads", state), single, job])
  @test_throws ArgumentError fit(menu(1, build))
  @test_throws ArgumentError fit(menu(3, build | train))
  crowded = menu(3, build)
  learned = fit(crowded)
  @test learned.offers == (roads=1, holds=1, cancellations=1)
  function backout(mask)
   obs = War1gusAI.parse_state(menu(0, mask))
   War1gusAI._backout_menu(obs, obs.candidates[2]; buildings=true)
  end
  @test isnothing(backout(hold | train))
  @test isnothing(backout(hold | cancel))
  columns = War1gusAI._input_weights(policy, War1gusAI._PRESSURE_COLUMNS)
  for (column, direction) in zip(columns, (learned.road, learned.hold, ntuple(_ -> learned.cancel, 4)...))
   column .+= Float32.(0.01 .* direction)
  end
  scores = War1gusAI.candidate_scores
  for state in (crowded, backout(hold), backout(cancel))
   @test scores(policy, state)[2] < scores(original, state)[2]
  end
  for state in (menu(0, build), menu(1, build), menu(3, build | train))
   @test scores(policy, state) == scores(original, state)
  end
  hall[11] |= 1 # attacking building, not an inferred hold rejection
  @test isnothing(backout(hold))
 end
end

@testset "Missed deployments change actor preference, not commands or targets" begin
 mktempdir() do root
  W = War1gusAI
  policy = W.create_policy(seed=182)
  for a in Flux.trainables(policy)
   fill!(a, 0f0)
  end
  # The incumbent prefers Wait to a soldier; a second, stronger soldier
  # already outranks Wait. Neither tie-breaking nor slot numbers are labels.
  policy.candidate_encoder.weight[1, W._ATTACK_OFFER_COLUMN] = -0.2f0
  policy.candidate_encoder.weight[1, 2] = 1f0
  policy.score_head.layers[1].weight[1, W.EMBED_DIM+1] = 1f0
  policy.score_head.layers[2].weight[1, 1] = 1f0
  soldier = v5_entity(relation=0, role=8)
  soldier[11] = 0x19
  ally = copy(soldier)
  ally[1] = 2
  reserve = copy(soldier)
  reserve[1] = 3
  enemy = v5_entity(slot=4, relation=1, role=2)
  wait = v5_candidate()
  offer = v5_candidate(kind=13, actor=1, actor_mask=1 << 12)
  state(choices...) = v5_state(entities=[soldier, ally, reserve, enemy], candidates=[wait, choices...])
  choice = state(offer)
  pair = v5_state(entities=[soldier, ally], candidates=[wait, offer])
  another = state(offer, v5_candidate(kind=13, actor=2, auxiliary=50000, actor_mask=1 << 12))
  action = state(v5_candidate(kind=14, actor=1, verb=13))
  target = state(v5_candidate(kind=15, actor=1, target=4, verb=13))
  other = state(v5_candidate(kind=13, actor=1, actor_mask=1 << 7))
  line(state, verb="attack") = W._event_line("war1gus-ai.demonstration", 0.0, (; state, selected=1, command=(; verb)))
  replay = joinpath(root, "decisions.jsonl")
  soldier[11] = 0x61 # already attacking
  third_idle = copy(ally)
  third_idle[1] = 5
  moving = v5_state(entities=[soldier, ally, reserve, enemy, third_idle], candidates=[wait, offer])
  open(replay, "w") do io
   for record in (line(moving), line(pair), line(another), line(choice, "move"), line(action), line(target))
    println(io, record)
   end
  end
  @test_throws ArgumentError W._deployment_direction(policy, [replay])
  open(io -> println(io, line(choice)), replay, "a")
  source = joinpath(root, "source.jls")
  W.save_policy_checkpoint!(source, policy, Flux.setup(W._ppo_optimizer(), policy), 0)
  fit = W.combat_candidates(source, [replay], root, (0, 1, 2); deploy=true)
  @test fit.offers == (attacks=2, missed=1)
  @test fit.files[1] == source
  updated = W.create_policy()
  W._load_skirmish_checkpoint!(updated, fit.files[2])
  @test W.select_action(policy, choice) == 0
  @test W.select_action(updated, choice) == 1
  for menu in (action, target, other, pair, moving)
   @test W.candidate_scores(updated, menu) == W.candidate_scores(policy, menu)
  end
 end
end

@testset "semantic candidate features preserve packed CPU gradients" begin
 base = v5_candidate(kind=14, auxiliary=0x80010001, verb=23, gold=400, wood=200, ready=2)
 alternate = v5_candidate(kind=14, auxiliary=0x00010001, verb=24, gold=800, wood=100, ready=2)
 first_features = War1gusAI.encode_candidate(War1gusAI.CandidateObservation(Tuple(base)))
 other_features = War1gusAI.encode_candidate(War1gusAI.CandidateObservation(Tuple(alternate)))
 @test length(first_features) == length(other_features) == War1gusAI.CANDIDATE_FEATURE_COUNT == 136
 @test first_features[6:9] ≈ Float32[23/32, 400/20_000, 200/20_000, 2/32] atol = 1f-7
 @test first_features[10] == 0
 @test first_features[11+14] == 1
 @test sum(first_features[11:29]) == 1
 @test first_features[29+23] == 1
 @test sum(first_features[30:56]) == 1
 @test first_features[56+1] == first_features[56+17] == first_features[56+32] == 1
 @test other_features[56+32] == 0
 @test all(iszero, first_features[89:115])
 @test first_features != other_features
 for (field, changed, feature_index) in ((8, UInt32(24), 30:56),
  (9, UInt32(800), 7:7), (10, UInt32(300), 8:8),
  (11, UInt32(4), 9:9), (4, UInt32(0x00010001), 57:88))
  variant = copy(base)
  variant[field] = changed
  features = War1gusAI.encode_candidate(War1gusAI.CandidateObservation(Tuple(variant)))
  @test features[feature_index] != first_features[feature_index]
 end
 masked = v5_candidate(kind=13, actor=1, actor_mask=(1 << 1) | (1 << 26))
 masked_features = War1gusAI.encode_candidate(War1gusAI.CandidateObservation(Tuple(masked)))
 @test sum(masked_features[89:115]) == 2
 @test masked_features[90] == masked_features[115] == 1
 @test masked_features[89] == 0
 @test War1gusAI.encode_candidate(War1gusAI.CandidateObservation(
  Tuple(v5_candidate(kind=13, actor=1, actor_mask=1))))[89:115] != masked_features[89:115]
 @test first_features == War1gusAI.encode_candidate(War1gusAI.CandidateObservation(
  Tuple(v5_candidate(kind=14, actor=913, target=572, auxiliary=0x80010001,
   verb=23, gold=400, wood=200, ready=2))))
 root_candidates(mask) = [v5_candidate(),
  v5_candidate(kind=13, actor=1, actor_mask=mask), v5_candidate(kind=14, actor=1, verb=24)]
 @test_throws ArgumentError War1gusAI.parse_state(v5_state(candidates=root_candidates(0)))
 @test_throws ArgumentError War1gusAI.parse_state(v5_state(candidates=root_candidates(1 << 27)))
 highest = War1gusAI.parse_state(v5_state(candidates=root_candidates(1 << 26)))
 @test highest.candidates[2].words[13] == UInt32(1 << 26)
 @test War1gusAI.encode_candidate(highest.candidates[2])[89+26] == 1f0
 without_research = War1gusAI.parse_state(v5_state(candidates=root_candidates(1 << 26)))
 with_research = War1gusAI.parse_state(v5_state(candidates=root_candidates((1 << 26) | (1 << 23))))
 @test without_research.candidates[3].words == with_research.candidates[3].words
 @test War1gusAI.encode_candidate(without_research.candidates[2])[89+23] == 0f0
 @test War1gusAI.encode_candidate(with_research.candidates[2])[89+23] == 1f0
 observation = War1gusAI.parse_state(v5_state(entities=[v5_entity(relation=0, role=3)],
  candidates=[v5_candidate(), base, alternate],))
 policy = War1gusAI.create_policy(seed=739)
 score, _ = War1gusAI._policy_forward(policy, observation)
 @test War1gusAI._inference_forward!(War1gusAI.InferenceWorkspace(), policy, observation)[1] ≈ score atol = 2f-5
 step = War1gusAI.TrajectoryStep(observation, 1, 0f0, 0f0, 0f0, false, UInt32(0))
 batch = War1gusAI._pack_ppo_batch([step], Float32[0], Float32[1])
 @test size(batch.candidates) == (136, 3)
 packed = Flux.withgradient(policy) do trained
  War1gusAI._supervised_loss(trained, batch)
 end
 scalar = Flux.withgradient(policy) do trained
  -Flux.logsoftmax(War1gusAI.candidate_scores(trained, observation))[2]
 end
 @test packed.val ≈ scalar.val atol = 2f-5
 @test isnothing(packed.grad[1].value_head)
 @test isnothing(scalar.grad[1].value_head)
 for layer in (:header_encoder, :entity_encoder, :candidate_encoder)
  actual, expected = getproperty(packed.grad[1], layer), getproperty(scalar.grad[1], layer)
  @test actual.weight ≈ expected.weight atol = 3f-5 rtol = 3f-4
  @test actual.bias ≈ expected.bias atol = 3f-5 rtol = 3f-4
 end
 for index in 1:2
  actual = packed.grad[1].score_head.layers[index]
  expected = scalar.grad[1].score_head.layers[index]
  @test actual.weight ≈ expected.weight atol = 3f-5 rtol = 3f-4
  @test actual.bias ≈ expected.bias atol = 3f-5 rtol = 3f-4
 end
 owned_building = v5_entity(relation=0, role=3)
 owned_building[11] = UInt32(16 * 17 + 3)
 @test War1gusAI.encode_entity(War1gusAI.EntityObservation(Tuple(owned_building)))[10] ==
       17f0 / 32 + 3f0 / 512
end

@testset "offline stage, command, and actor-type sampler ignores coordinates and slots" begin
 function make_sample(verb, argument, verb_id, actor, x, product_hash;
  actor_hash=nothing, actor_position=1)
  worker = v5_entity(slot=actor, relation=0)
  actor_hash === nothing || (worker[2] = UInt32(actor_hash))
  entities = actor_position == 1 ? [worker] : [v5_entity(slot=actor + 1, relation=0), worker]
  state = v5_state(entities=entities, candidates=[
   v5_candidate(),
   v5_candidate(kind=14, actor=actor_position, auxiliary=product_hash, verb=verb_id, x=x),
  ])
  line = War1gusAI._event_line("war1gus-ai.demonstration", 0.0,
   (stage="action", state=state, selected=1,
    command=(actor=actor, verb=verb, argument=argument)))
  return War1gusAI._demonstration_record(line, actor)
 end
 samples = [make_sample("build-at", (type="unit-road-$(index % 16)",
   x=index, y=index % 27), 19, index, index, UInt32(index * 104729)) for index in 1:64]
 push!(samples, make_sample("resource", 19, 15, 65, 5, UInt32(0x10203040)))
 push!(samples, make_sample("resource-location", [35, 15], 11, 66, 35, UInt32(0x90807060)))
 sampler = War1gusAI._demonstration_sampler(samples)
 selected = War1gusAI._sample_demonstrations(sampler, MersenneTwister(712), 9000)
 frequency = Dict(verb => count(index -> samples[index].command_verb == verb, selected)
                  for verb in ("build-at", "resource", "resource-location"))
 @test all(verb -> 2700 < frequency[verb] < 3300, keys(frequency))
 build_draws = [index for index in selected if samples[index].command_verb == "build-at"]
 @test all(product -> 100 < count(index -> samples[index].command_identity == repr(product),
                       build_draws) < 280,
  ("unit-road-$index" for index in 0:15))
 common_hash, rare_hash = UInt32(0x54120399), UInt32(0x541203aa)
 actor_type_sample = sample -> begin
  actor_ref = Int(sample.observation.candidates[sample.selected+1].words[2])
  actor_ref == 0 ? nothing : sample.observation.entities[actor_ref].words[2]
 end
 capability_samples = [make_sample("build-at", (type="unit-road", x=index, y=index % 19),
  19, 200 + index, index, UInt32(index * 104729); actor_hash=common_hash) for index in 1:80]
 push!(capability_samples, make_sample("build-at", (type="unit-road", x=91, y=11),
  19, 999, 91, UInt32(0x87654321); actor_hash=common_hash, actor_position=2))
 push!(capability_samples, make_sample("build-at", (type="unit-road", x=92, y=12),
  19, 1001, 92, UInt32(0x12345678); actor_hash=rare_hash))
 @test actor_type_sample(capability_samples[1]) ==
       actor_type_sample(capability_samples[81]) == common_hash
 @test capability_samples[1].observation.entities[1].words[1] !=
       capability_samples[81].observation.entities[2].words[1]
 capability_draws = War1gusAI._sample_demonstrations(
  War1gusAI._demonstration_sampler(capability_samples), MersenneTwister(712), 9000)
 rare_draws = count(index -> actor_type_sample(capability_samples[index]) == rare_hash,
  capability_draws)
 @test 4200 < rare_draws < 4800
 @test 4200 < length(capability_draws) - rare_draws < 4800
 # The second actor reference shares the common type bucket despite its new slot.
 @test 15 < count(==(81), capability_draws) < 110
 function make_actor_sample(verb, actor)
  worker = v5_entity(slot=actor, relation=0)
  worker[11] = UInt32(320) # Worker with an ongoing resource order.
  state = v5_state(entities=[worker], candidates=[
   v5_candidate(), v5_candidate(kind=13, actor=1, auxiliary=UInt32(actor * 65537), actor_mask=1),
  ])
  line = War1gusAI._event_line("war1gus-ai.demonstration", 0.0,
   (stage="actor", state=state, selected=verb == "wait" ? 0 : 1,
    command=(actor=actor, verb=verb, argument=nothing)))
  return War1gusAI._demonstration_record(line, actor)
 end
 actor_samples = [make_actor_sample(verb, index + 100) for (index, verb) in enumerate(vcat(
  fill("wait", 1000), fill("build-at", 40), fill("resource", 10), fill("resource-location", 10),
 ))]
 both_stages = vcat(samples, actor_samples)
 stage_sampler = War1gusAI._demonstration_sampler(both_stages)
 draws = War1gusAI._sample_demonstrations(stage_sampler, MersenneTwister(712), 18000)
 actor_draws = [index for index in draws if both_stages[index].stage == "actor"]
 action_draws = [index for index in draws if both_stages[index].stage == "action"]
 @test 8400 < length(actor_draws) < 9600
 @test 0.47 < count(index -> both_stages[index].selected == 0, actor_draws) /
              length(actor_draws) < 0.53
 active = War1gusAI._sample_demonstrations(stage_sampler, MersenneTwister(712), 18000, 0.125)
 active_actors = [i for i in active if both_stages[i].stage == "actor"]
 @test 8400 < length(active_actors) < 9600
 @test 0.10 < count(i -> both_stages[i].selected == 0, active_actors) / length(active_actors) < 0.15
 @test all(verb -> 0.30 < count(index -> both_stages[index].command_verb == verb, action_draws) /
                          length(action_draws) < 0.37,
  ("build-at", "resource", "resource-location"))
 @test all(verb -> 0.14 < count(index -> both_stages[index].command_verb == verb, actor_draws) /
                          length(actor_draws) < 0.19,
  ("build-at", "resource", "resource-location"))
 for (pool, selected) in ((actor_samples[1:1000], 0), (actor_samples[1001:end], 1))
  single_class = War1gusAI._sample_demonstrations(
   War1gusAI._demonstration_sampler(pool), MersenneTwister(712), 1000)
  @test all(index -> pool[index].selected == selected, single_class)
 end
 partition_samples = vcat(capability_samples, samples[65:66], actor_samples[1:1])
 for seed in (3, 19, 712)
  training, validation = War1gusAI._demonstration_partition(
   partition_samples, MersenneTwister(seed), 0.25)
  @test !isempty(validation)
  @test length(training) + length(validation) == length(partition_samples)
  @test count(sample -> actor_type_sample(sample) == rare_hash, training) == 1
  @test all(sample -> sample.stage == "action" &&
                       sample.command_verb == "build-at" &&
                       actor_type_sample(sample) == common_hash, validation)
  @test any(sample -> sample.stage == "action" &&
                       sample.command_verb == "build-at" &&
                       actor_type_sample(sample) == common_hash, training)
  @test all(sample -> any(original -> original == sample, training),
   partition_samples[82:end])
 end
 for (kind, expected_stage) in zip(13:17, ("actor", "action", "entity", "x", "y"))
  state = v5_state(candidates=[v5_candidate(), v5_candidate(kind=kind, actor=1,
   actor_mask=kind == 13 ? 1 : 0)])
  line = War1gusAI._event_line("war1gus-ai.demonstration", 0.0,
   (state=state, selected=1))
  @test War1gusAI._demonstration_record(line, kind).stage == expected_stage
 end
 wait_only = War1gusAI._event_line("war1gus-ai.demonstration", 0.0,
  (state=v5_state(candidates=[v5_candidate()]), selected=0))
 @test War1gusAI._demonstration_record(wait_only, 1).stage == "actor"
end

@testset "Stream mixed training shards, thinning only actor waits within a game" begin
 mktempdir() do root
  raw = joinpath(root, "opening.jsonl")
  packed = joinpath(root, "second.jsonl.zst")
  function row(cycle, kind, selected)
   state = v5_state(; cycle, candidates=[v5_candidate(),
    v5_candidate(; kind, actor=1, actor_mask=kind == 13 ? 1 : 0)])
   War1gusAI._event_line("war1gus-ai.demonstration", 0.0, (; state, selected))
  end
  write(raw, join([row(10, 13, 0), row(15, 13, 0), row(20, 13, 1), row(25, 14, 1),
                   row(30, 13, 0), row(35, 13, 0)], '\n'))
  run(pipeline(`zstd -q --check -c -- $raw`; stdout=packed))
  cycles(samples) = [sample.observation.header[4] for sample in samples]
  @test cycles(War1gusAI.read_demonstrations(packed)) == [10, 15, 20, 25, 30, 35]
  @test cycles(War1gusAI.read_demonstrations([raw, packed]; wait_stride=3)) == repeat([10, 20, 25, 35], 2)
  @test_throws ArgumentError War1gusAI.read_demonstrations(raw; wait_stride=0)
  # No successful prefix on truncated input, even if all JSON rows arrived.
  open(packed, "r+") do io
   truncate(io, filesize(packed) - 1)
  end
  @test_throws ProcessFailedException War1gusAI.read_demonstrations([raw, packed])
 end
end

include("packed_replay_tests.jl")

@testset "offline fit learns recorded full-catalog selections without promoting source" begin
 mktempdir() do directory
  source = joinpath(directory, "migrated.jls")
  output = joinpath(directory, "fitted.jls")
  corpus = joinpath(directory, "demonstrations.jsonl")
  initial = War1gusAI.create_policy(seed=22)
  fill!(initial.score_head.layers[2].weight, 0f0)
  fill!(initial.score_head.layers[2].bias, 0f0)
  legacy = War1gusAI.AiPolicy(Flux.Dense(initial.header_encoder.weight[:, 1:22], true, tanh),
   Flux.Dense(14 => War1gusAI.EMBED_DIM, tanh),
   Flux.Dense(12 => War1gusAI.EMBED_DIM, tanh),
   initial.score_head, initial.value_head)
  legacy_payload = merge(War1gusAI.checkpoint_payload(initial,
    Flux.setup(War1gusAI._ppo_optimizer(), initial), 37),
   (version=4, protocol_version=3, entity_words=14, candidate_words=12,
    catalog_version=9, policy_version=3,
    model_state=Flux.state(legacy), optimizer_state=Flux.setup(War1gusAI._ppo_optimizer(), legacy)))
  old_source = joinpath(directory, "legacy.jls")
  open(old_source, "w") do io
   serialize(io, Base.structdiff(legacy_payload,
    (header_features=38, entity_features=64, candidate_features=136, migration_source=nothing)))
  end
  War1gusAI.migrate_v4_checkpoint!(old_source, source)
  source_bytes = read(source)
  state = v5_state(entities=Vector{UInt32}[], candidates=[
   v5_candidate(), v5_candidate(kind=14, verb=23, auxiliary=UInt32(0x80000001)),
  ])
  observation = War1gusAI.parse_state(state)
  @test War1gusAI.select_action(initial, observation) == 0
  waiting = (observation=observation, selected=0)
  split = War1gusAI._demonstration_metrics(initial, [waiting, waiting, merge(waiting, (selected=1,))]; batch_size=2)
  @test split.accuracy == 2/3 && split.nonwait_count == 1 && split.nonwait_accuracy == 0
  @test isnothing(War1gusAI._demonstration_metrics(initial, [waiting]).nonwait_accuracy)
  open(corpus, "w") do io
   println(io, War1gusAI._event_line("unrelated", 0.0, (;)))
   for _ in 1:24
    println(io, War1gusAI._event_line("war1gus-ai.demonstration", 0.0,
     (state=state, selected=1, command=(actor=1, verb="train", argument="unit-footman"),
      demonstration_id="0:100:1")))
   end
  end
  @test War1gusAI.read_demonstrations(corpus)[1].command_verb == "train"
  @test War1gusAI.read_demonstrations(corpus)[1].command_identity == repr("unit-footman")
  reordered = War1gusAI._event_line("war1gus-ai.demonstration", 0.0,
   (command=(argument=(state=[0], selected=0, type="unit-footman"), verb="train", actor=1),
    state=state, selected=1))
  reordered_record = War1gusAI._demonstration_record(reordered, 1)
  @test reordered_record.selected == 1
  @test reordered_record.observation.header == observation.header
  @test reordered_record.command_verb == "train"
  @test occursin("unit-footman", reordered_record.command_identity)
  @test_throws ArgumentError War1gusAI.fit_demonstrations!(corpus, old_source, output)
  @test_throws ArgumentError War1gusAI.fit_demonstrations!(corpus, source, output; wait_share=-0.1)
  @test_throws ArgumentError War1gusAI.fit_demonstrations!(corpus, source, output; wait_share=1.1)
  @test !ispath(output)
  @test_throws ArgumentError War1gusAI.fit_demonstrations!(corpus, source, output;
   epochs=1, learning_rate=0.01f0, final_learning_rate=0.001f0)
  report = War1gusAI.fit_demonstrations!(corpus, source, output;
   epochs=8, batch_size=4, seed=51, learning_rate=0.01f0, final_learning_rate=0.001f0)
  @test [epoch.learning_rate for epoch in report.epochs] ≈ range(0.01f0, 0.001f0; length=8)
  @test report.source_update_count == 37
  @test report.before.accuracy == 0
  @test last(report.epochs).heldout.loss < report.before.loss
  @test read(source) == source_bytes
  @test_throws ArgumentError War1gusAI.fit_demonstrations!(corpus, source, output)
  fitted = War1gusAI.create_policy(seed=1)
  War1gusAI.load_policy_checkpoint!(output, fitted, Flux.setup(War1gusAI._ppo_optimizer(), fitted))
  @test War1gusAI.select_action(fitted, observation) == 1
  @test Flux.state(fitted).value_head == Flux.state(initial).value_head
  refined = joinpath(directory, "refined.jls")
  output_bytes = read(output)
  refinement = War1gusAI.fit_demonstrations!(corpus, output, refined;
   epochs=1, batch_size=4, seed=53, learning_rate=0.001f0, normalize_inputs=true)
  @test refinement.before.loss ≈ last(report.epochs).heldout.loss atol = 1f-4
  # Inference receives unscaled observations, including the zero-entity case.
  War1gusAI.load_policy_checkpoint!(refined, fitted, Flux.setup(War1gusAI._ppo_optimizer(), fitted))
  @test War1gusAI._demonstration_metrics(fitted, War1gusAI.read_demonstrations(corpus)).loss ≈
        last(refinement.epochs).heldout.loss atol=1f-5
  @test read(output) == output_bytes
  @test open(deserialize, refined).migration_source.version == 4
  # A partial refinement must interpolate in the original input units, not
  # the optimizer's normalized coordinates, and report the policy we save.
  blended = joinpath(directory, "blended.jls")
  for fraction in (0f0, 1.1f0, NaN32)
   @test_throws ArgumentError War1gusAI.fit_demonstrations!(corpus, output, blended; update_fraction=fraction)
  end
  @test_throws ArgumentError War1gusAI.fit_demonstrations!(corpus, output, blended;
   position_only=true, update_fraction=0.5f0)
  partial = War1gusAI.fit_demonstrations!(corpus, output, blended;
   epochs=1, batch_size=4, seed=53, learning_rate=0.001f0, normalize_inputs=true, update_fraction=0.5f0)
  original = open(deserialize, output).model_state
  mixed = War1gusAI._new_skirmish_policy()
  @test War1gusAI._load_skirmish_checkpoint!(mixed, blended) == 37
  arrays = War1gusAI._skirmish_arrays
  for (a, b, actual) in zip(arrays(original), arrays(fitted), arrays(mixed))
   @test actual == a .+ 0.5f0 .* (b .- a)
  end
  @test War1gusAI._demonstration_metrics(mixed, War1gusAI.read_demonstrations(corpus)).loss ≈
        partial.output_heldout.loss atol=1f-5
  @test read(output) == output_bytes
  invariant = joinpath(directory, "position.jls")
  @test_throws ArgumentError War1gusAI.fit_demonstrations!(corpus, output, invariant; holdout_from=1)
  late_state = copy(state)
  late_state[2] = 3
  late_state[4] = 26000
  late_state[15:19] .= [45000, 25000, 36, 12, 80]
  late = War1gusAI.parse_state(late_state)
  second = joinpath(directory, "late.jsonl")
  write(second, War1gusAI._event_line("war1gus-ai.demonstration", 0.0,
        (state=late_state, selected=1, command=(actor=1, verb="train", argument="unit-footman"))))
  result = War1gusAI.fit_demonstrations!([corpus, second], output, invariant;
    epochs=1, batch_size=4, normalize_inputs=true, position_only=true, holdout_from=1)
  War1gusAI.load_policy_checkpoint!(invariant, fitted, Flux.setup(War1gusAI._ppo_optimizer(), fitted))
  @test first(War1gusAI._policy_forward(fitted, observation)) == first(War1gusAI._policy_forward(fitted, late))
  @test War1gusAI.select_action(fitted, late) == 1
  @test result.heldout_count == (only(result.heldout_games) == 1 ? 24 : 1)
  plain_source = joinpath(directory, "current-v5.jls")
  plain_output = joinpath(directory, "current-v5-fitted.jls")
  War1gusAI.save_policy_checkpoint!(plain_source, initial, Flux.setup(War1gusAI._ppo_optimizer(), initial), 37)
  War1gusAI.fit_demonstrations!(corpus, plain_source, plain_output;
   epochs=1, batch_size=4, seed=71)
  @test isfile(plain_output)
 end
end

