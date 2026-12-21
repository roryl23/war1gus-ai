import GPUArrays
using KernelAbstractions: @kernel, @index, @localmem, @synchronize, get_backend

# Uploads live for the entire batch; gradients and activations live for one
# epoch. The worker's ordered stream can reuse each pool at its own boundary.
mutable struct GpuPpoScratch
 batch::GPUArrays.AllocCache
 epoch::GPUArrays.AllocCache
end

GpuPpoScratch() = GpuPpoScratch(GPUArrays.AllocCache(), GPUArrays.AllocCache())

# Ragged batches can introduce new allocation sizes forever. Limit what we
# retain between updates, not the size of a batch that can be trained.
const GPU_PPO_RETAIN_BYTES = 128 * 1024^2

function _release_ppo_scratch!(scratch::GpuPpoScratch)
 GPUArrays.unsafe_free!(scratch.epoch)
 GPUArrays.unsafe_free!(scratch.batch)
end

function _trim_ppo_scratch!(scratch::GpuPpoScratch)
 sizeof(scratch.batch) + sizeof(scratch.epoch) <= GPU_PPO_RETAIN_BYTES && return
 _release_ppo_scratch!(scratch)
 # Replace the pools too: the allocator keeps per-size bookkeeping after free.
 scratch.batch = GPUArrays.AllocCache()
 scratch.epoch = GPUArrays.AllocCache()
 return
end

# ClipNorm acts on each parameter separately. A single workgroup owns a
# tensor, so the norm and both Adam moments need no inter-kernel handoff.
const _ADAM_LANES = 128

@kernel inbounds=true function _gpu_clip_adam!(
 parameter, gradient, first_moment, second_moment, beta, powers, eta, epsilon, limit, norms, slot,
)
 lane = @index(Local, Linear)
 partial = @localmem Float32 (_ADAM_LANES,)
 scale = @localmem Float32 (1,)
 peak = 0.0f0
 for i in lane:_ADAM_LANES:length(gradient)
  peak = max(peak, abs(gradient[i]))
 end
 partial[lane] = peak
 @synchronize()
 if lane == 1
  largest = 0.0f0
  for j in 1:_ADAM_LANES
   largest = max(largest, partial[j])
  end
  # Match norm's rescaling for finite gradients whose squares overflow
  # or underflow. Leave NaN/Inf in the sum for the host error check.
  square = largest * largest
  rescale = !isfinite(Float32(length(gradient)) * square) || iszero(square)
  scale[1] = rescale && isfinite(largest) && largest > 0.0f0 ? largest : 1.0f0
 end
 @synchronize()
 total = 0.0f0
 for i in lane:_ADAM_LANES:length(gradient)
  total += abs2(gradient[i] / scale[1])
 end
 partial[lane] = total
 @synchronize()
 if lane == 1
  sum_squares = 0.0f0
  for j in 1:_ADAM_LANES
   sum_squares += partial[j]
  end
  magnitude = scale[1] * sqrt(sum_squares)
  partial[1] = magnitude
  norms[slot] = magnitude
 end
 @synchronize()
 magnitude = partial[1]
 if isfinite(magnitude)
  factor = iszero(magnitude) ? 1.0f0 : min(limit / magnitude, 1.0f0)
  for i in lane:_ADAM_LANES:length(parameter)
   g = gradient[i] * factor
   m = beta[1] * first_moment[i] + (1.0f0 - beta[1]) * g
   v = beta[2] * second_moment[i] + (1.0f0 - beta[2]) * abs2(g)
   first_moment[i] = m
   second_moment[i] = v
   parameter[i] -= m / (1.0f0 - powers[1]) / (sqrt(v / (1.0f0 - powers[2])) + epsilon) * eta
  end
 end
end

# The policy, its Flux.setup tree and its gradient share this layer layout.
_ppo_layers(p) = (p.header_encoder, p.entity_encoder, p.candidate_encoder,
                  p.score_head.layers..., p.value_head.layers...)

function _gpu_ppo_update!(optimizer, policy::AiPolicy, gradient)
 layers = _ppo_layers(policy)
 norms = similar(policy.header_encoder.bias, 2 * length(layers))
 launch = _gpu_clip_adam!(get_backend(norms), _ADAM_LANES)
 slot = 0
 for (layer, state, grad) in zip(layers, _ppo_layers(optimizer), _ppo_layers(gradient))
  grad isa Union{Nothing,ChainRulesCore.AbstractZero} && continue
  for field in (:weight, :bias)
   leaf = getproperty(state, field)
   dx = getproperty(grad, field)
   (leaf.frozen || dx isa Union{Nothing,ChainRulesCore.AbstractZero}) && continue
   parameter = getproperty(layer, field)
   clip, adam = leaf.rule.opts
   if clip.p != 2 || !clip.throw
    # A restored checkpoint may have non-default clipping semantics.
    Flux.update!(leaf, parameter, dx)
    continue
   end
   clip_state, (m, v, powers) = leaf.state
   beta = Float32.(adam.beta)
   slot += 1
   launch(parameter, dx, m, v, beta, powers, Float32(adam.eta), Float32(adam.epsilon),
          Float32(clip.omega), norms, slot; ndrange=_ADAM_LANES)
   leaf.state = (clip_state, (m, v, powers .* beta))
  end
 end
 # Preserve ClipNorm's non-finite failure without reading two scalars per
 # tensor. The worker never publishes a failed update or reuses its state.
 if slot > 0
  for magnitude in Array(view(norms, 1:slot))
   isfinite(magnitude) || throw(DomainError(magnitude, "non-finite PPO gradient norm"))
  end
 end
 return nothing
end

struct DevicePpoBatch{M,I,F} <: AbstractPpoBatch
 headers::M
 entities::M
 candidates::M
 index::I
 bootstrap_scores::F
 exploration::F
 old_log_probabilities::F
 old_values::F
 targets::F
 advantages::F
end

# One transfer per element type for all metadata. Fill the host buffer in place;
# the device views keep their backing allocation alive across all PPO epochs.
function _upload_fields(init!, device, ::Type{T}, sizes::NamedTuple) where {T}
 lengths = values(sizes)
 ends = accumulate(+, lengths)
 fields(data) = NamedTuple{keys(sizes)}(map(lengths, ends) do n, stop
  view(data, stop-n+1:stop)
 end)
 storage = Vector{T}(undef, last(ends))
 init!(fields(storage))
 return fields(device(storage))
end

function _device_indices(batch, device, ::Type{I}) where {I}
 states = length(batch.actions)
 entities = size(batch.entities, 2)
 candidates = length(batch.actors)
 # Count into the missing-entity sentinel too, but give it no output range.
 cursor = zeros(I, entities + 1)
 @inbounds for col in 1:candidates
  cursor[batch.actors[col]] += one(I)
  cursor[batch.targets_entity[col]] += one(I)
 end
 next = one(I)
 @inbounds for entity in 1:entities
  count = cursor[entity]
  cursor[entity] = next
  next += count
 end
 cursor[end] = next
 sizes = (
  entity_offsets=states+1, candidate_offsets=states+1, actions=states,
  actors=candidates, targets_entity=candidates, candidate_states=candidates,
  entity_states=entities, reference_offsets=entities+1, reference_blocks=Int(next)-1,
 )
 return _upload_fields(device, I, sizes) do index
  copyto!(index.entity_offsets, batch.entity_offsets)
  copyto!(index.candidate_offsets, batch.candidate_offsets)
  copyto!(index.actions, batch.actions)
  copyto!(index.actors, batch.actors)
  copyto!(index.targets_entity, batch.targets_entity)
  copyto!(index.reference_offsets, cursor)
  @inbounds for state in 1:states
   fill!(view(index.entity_states, batch.entity_offsets[state]:batch.entity_offsets[state+1]-1), state)
   fill!(view(index.candidate_states, batch.candidate_offsets[state]:batch.candidate_offsets[state+1]-1), state)
  end
  # Stable reverse index into the four embedding blocks per actor input.
  # Keep both contributions, actor first, when they name the same entity.
  @inbounds for col in 1:candidates
   actor = batch.actors[col]
   target = batch.targets_entity[col]
   if actor <= entities
    index.reference_blocks[cursor[actor]] = 4 * (col - 1) + 2
    cursor[actor] += one(I)
   end
   if target <= entities
    index.reference_blocks[cursor[target]] = 4 * (col - 1) + 3
    cursor[target] += one(I)
   end
  end
 end
end

function _ppo_batch_on_device(batch::PpoBatch, device)
 states = length(batch.actions)
 candidates = length(batch.actors)
 # Indices cover the entity sentinel, catalog ends and four blocks per candidate.
 I = max(size(batch.entities, 2) + 1, 4 * candidates) <= typemax(Int32) ? Int32 : Int
 index = _device_indices(batch, device, I)
 sizes = (
  bootstrap_scores=candidates, exploration=candidates, old_log_probabilities=states,
  old_values=states, targets=states, advantages=states,
 )
 data = _upload_fields(device, Float32, sizes) do fields
  copyto!(fields.bootstrap_scores, batch.bootstrap_scores)
  copyto!(fields.old_log_probabilities, batch.old_log_probabilities)
  copyto!(fields.old_values, batch.old_values)
  copyto!(fields.targets, batch.targets)
  copyto!(fields.advantages, batch.advantages)
  # Exploration is fixed for the whole batch. Only an excluded wait has zero mass.
  @inbounds for state in 1:states
   first = batch.candidate_offsets[state]
   last = batch.candidate_offsets[state+1] - 1
   weight_sum = batch.exploration_weight_sums[state]
   if batch.first_waits[state] && first < last
    fields.exploration[first] = 0.0f0
    first += 1
   end
   for col in first:last
    fields.exploration[col] = TRAIN_EXPLORATION_FRACTION * batch.exploration_weights[col] / weight_sum
   end
  end
 end
 return DevicePpoBatch(
  device(batch.headers), device(batch.entities), device(batch.candidates), index,
  data.bootstrap_scores, data.exploration, data.old_log_probabilities,
  data.old_values, data.targets, data.advantages,
 )
end

# Adjacent lanes own adjacent embedding rows. Write both heads' final layouts
# directly; the critic's first block is also the actor's global context.
@kernel inbounds=true function _gpu_critic_inputs!(critic, headers, entities, offsets)
 i = @index(Global, Linear)
 row = (i - 1) % EMBED_DIM + 1
 state = (i - 1) ÷ EMBED_DIM + 1
 pooled = 0.0f0
 if !isnothing(entities)
  first = offsets[state]
  stop = offsets[state+1]
  for entity in first:stop-one(stop)
   pooled += entities[row, entity]
  end
  first < stop && (pooled /= Float32(stop - first))
 end
 critic[row, state] = headers[row, state] + pooled
 critic[EMBED_DIM+row, state] = pooled
end

@kernel inbounds=true function _gpu_actor_inputs!(actor, critic, candidates, entities, states, actors, targets)
 i = @index(Global, Linear)
 row = (i - 1) % EMBED_DIM + 1
 col = (i - 1) ÷ EMBED_DIM + 1
 actor[row, col] = critic[row, states[col]]
 actor[EMBED_DIM+row, col] = candidates[row, col]
 a, t = actors[col], targets[col]
 actor[2*EMBED_DIM+row, col] = !isnothing(entities) && a <= size(entities, 2) ? entities[row, a] : 0.0f0
 actor[3*EMBED_DIM+row, col] = !isnothing(entities) && t <= size(entities, 2) ? entities[row, t] : 0.0f0
end

function _packed_inputs(headers, entities, candidates, batch::DevicePpoBatch)
 backend = get_backend(headers)
 index = batch.index
 actor = similar(candidates, 4 * EMBED_DIM, size(candidates, 2))
 critic = similar(headers, 2 * EMBED_DIM, size(headers, 2))
 # Kernels and Flux operations run on the same task's ordered device stream.
 _gpu_critic_inputs!(backend)(critic, headers, entities, index.entity_offsets; ndrange=length(headers))
 _gpu_actor_inputs!(backend)(
  actor, critic, candidates, entities, index.candidate_states, index.actors, index.targets_entity;
  ndrange=length(candidates),
 )
 return actor, critic
end

@kernel inbounds=true function _gpu_header_pullback!(gradient, actor, critic, offsets)
 i = @index(Global, Linear)
 row = (i - 1) % EMBED_DIM + 1
 state = (i - 1) ÷ EMBED_DIM + 1
 total = 0.0f0
 if !isnothing(actor)
  stop = offsets[state+1]
  for col in offsets[state]:stop-one(stop)
   total += actor[row, col]
  end
 end
 !isnothing(critic) && (total += critic[row, state])
 gradient[i] = total
end

@kernel inbounds=true function _gpu_entity_pullback!(
 gradient, headers, actor, critic, states, offsets, reference_offsets, reference_blocks,
)
 i = @index(Global, Linear)
 row = (i - 1) % EMBED_DIM + 1
 entity = (i - 1) ÷ EMBED_DIM + 1
 state = states[entity]
 total = headers[row, state]
 !isnothing(critic) && (total += critic[EMBED_DIM+row, state])
 total /= Float32(offsets[state+1] - offsets[state])
 if !isnothing(actor)
  stop = reference_offsets[entity+1]
  for ref in reference_offsets[entity]:stop-one(stop)
   total += actor[EMBED_DIM * reference_blocks[ref] + row]
  end
 end
 gradient[i] = total
end

function ChainRulesCore.rrule(::typeof(_packed_inputs), headers, entities, candidates, batch::DevicePpoBatch)
 inputs = _packed_inputs(headers, entities, candidates, batch)
 function device_inputs_pullback(cotangent)
  cotangent = ChainRulesCore.unthunk(cotangent)
  none = ChainRulesCore.NoTangent()
  zero = ChainRulesCore.ZeroTangent()
  cotangent isa ChainRulesCore.AbstractZero && return (none, zero, zero, zero, none)
  actor = ChainRulesCore.unthunk(cotangent[1])
  critic = ChainRulesCore.unthunk(cotangent[2])
  actor isa ChainRulesCore.AbstractZero && (actor = nothing)
  critic isa ChainRulesCore.AbstractZero && (critic = nothing)
  backend = get_backend(headers)
  index = batch.index
  header_grad = similar(headers)
  _gpu_header_pullback!(backend)(
   header_grad, actor, critic, index.candidate_offsets; ndrange=length(headers),
  )
  entity_grad = if isnothing(entities)
   none
  else
   gradient = similar(entities)
   _gpu_entity_pullback!(backend)(
    gradient, header_grad, actor, critic, index.entity_states, index.entity_offsets,
    index.reference_offsets, index.reference_blocks; ndrange=length(entities),
   )
   gradient
  end
  candidate_grad = isnothing(actor) ? zero : view(actor, EMBED_DIM+1:2*EMBED_DIM, :)
  return (none, header_grad, entity_grad, candidate_grad, none)
 end
 return inputs, device_inputs_pullback
end

# One workgroup per catalog. Parallelize the expensive transcendentals and
# coalesced loads/stores, but sum in catalog order to preserve Float32 rounding.
const _CATALOG_LANES = 64

@kernel inbounds=true function _gpu_policy_statistics!(
 statistics, candidate_cache, state_cache, scores, offsets, actions, exploration, temperature,
)
 state = @index(Group, Linear)
 lane = @index(Local, Linear)
 values = @localmem Float32 (MAX_CANDIDATES,)
 terms = @localmem Float32 (MAX_CANDIDATES,)
 partial = @localmem Float32 (_CATALOG_LANES,)
 first = offsets[state]
 n = offsets[state+1] - first
 peak = -Inf32
 for j in lane:_CATALOG_LANES:n
  score = scores[first+j-1]
  scaled = isnothing(temperature) ? score : score / temperature
  values[j] = scaled
  peak = max(peak, scaled)
 end
 partial[lane] = peak
 @synchronize()
 if lane == 1
  peak = partial[1]
  n = offsets[state+1] - offsets[state]
  for j in 2:min(_CATALOG_LANES, n)
   peak = max(peak, partial[j])
  end
  partial[1] = peak
 end
 @synchronize()
 n = offsets[state+1] - offsets[state]
 for j in lane:_CATALOG_LANES:n
  values[j] -= partial[1]
  terms[j] = exp(values[j])
 end
 @synchronize()
 if lane == 1
  n = offsets[state+1] - offsets[state]
  normalization = 0.0f0
  for j in 1:n
   normalization += terms[j]
  end
  partial[1] = log(normalization)
 end
 @synchronize()
 first = offsets[state]
 n = offsets[state+1] - first
 for j in lane:_CATALOG_LANES:n
  col = first + j - 1
  policy_log = values[j] - partial[1]
  p = exp(policy_log)
  mass = isnothing(temperature) ? exploration[col] : 0.0f0
  if isnothing(temperature)
   # The wait log-probability must remain finite even when exp underflows.
   log_q = iszero(mass) ? policy_log + TRAIN_LOG_POLICY_FRACTION : log(TRAIN_POLICY_FRACTION * p + mass)
   q = exp(log_q)
  else
   log_q, q = policy_log, p
  end
  candidate_cache[col, 1] = p
  candidate_cache[col, 2] = log_q
  values[j] = q * log_q
  terms[j] = p * log_q
  if col == actions[state]
   statistics[1, state] = log_q
   state_cache[1, state] = iszero(mass) ? 1.0f0 : TRAIN_POLICY_FRACTION * p / q
  end
 end
 @synchronize()
 if lane == 1
  n = offsets[state+1] - offsets[state]
  entropy = 0.0f0
  weighted = 0.0f0
  for j in 1:n
   entropy -= values[j]
   weighted += terms[j]
  end
  statistics[2, state] = entropy
  state_cache[2, state] = weighted
 end
end

@kernel inbounds=true function _gpu_policy_pullback!(
 gradient, cotangent, candidate_cache, state_cache, states, actions, temperature,
)
 col = @index(Global, Linear)
 state = states[col]
 p = candidate_cache[col, 1]
 centered = candidate_cache[col, 2] - state_cache[2, state]
 selected = col == actions[state] ? 1.0f0 : 0.0f0
 if isnothing(temperature)
  gradient[col] = cotangent[1, state] * state_cache[1, state] * (selected - p) -
                  cotangent[2, state] * TRAIN_POLICY_FRACTION * p * centered
 else
  gradient[col] = (cotangent[1, state] * (selected - p) - cotangent[2, state] * p * centered) / temperature
 end
end

function _device_statistics_with_cache(scores, batch, temperature)
 index = batch.index
 count = length(index.actions)
 statistics = similar(scores, 2, count)
 state_cache = similar(statistics)
 candidate_cache = similar(scores, length(scores), 2)
 _gpu_policy_statistics!(get_backend(scores), _CATALOG_LANES)(
  statistics, candidate_cache, state_cache, scores, index.candidate_offsets, index.actions,
  batch.exploration, temperature; ndrange=_CATALOG_LANES * count,
 )
 return statistics, candidate_cache, state_cache
end

_policy_statistics(scores, batch::DevicePpoBatch, temperature) =
 first(_device_statistics_with_cache(scores, batch, temperature))

function ChainRulesCore.rrule(::typeof(_policy_statistics), scores, batch::DevicePpoBatch, temperature)
 statistics, candidate_cache, state_cache = _device_statistics_with_cache(scores, batch, temperature)
 function device_statistics_pullback(cotangent)
  cotangent = ChainRulesCore.unthunk(cotangent)
  none = ChainRulesCore.NoTangent()
  cotangent isa ChainRulesCore.AbstractZero && return (none, ChainRulesCore.ZeroTangent(), none, none)
  gradient = similar(scores)
  _gpu_policy_pullback!(get_backend(scores))(
   gradient, cotangent, candidate_cache, state_cache, batch.index.candidate_states,
   batch.index.actions, temperature; ndrange=length(scores),
  )
  return (none, gradient, none, none)
 end
 return statistics, device_statistics_pullback
end
