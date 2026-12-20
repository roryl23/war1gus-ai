# All feature extraction and trajectory bookkeeping happen before the epoch loop.
# Columns retain catalog order; offsets are one-based and include a final sentinel.
abstract type AbstractPpoBatch end

struct PpoBatch{M<:AbstractMatrix{Float32},I<:AbstractVector{Int},
 B<:AbstractVector{Bool},F<:AbstractVector{Float32}} <: AbstractPpoBatch
 headers::M
 entities::M
 candidates::M
 entity_offsets::I
 candidate_offsets::I
 first_waits::B
 exploration_weights::F
 exploration_weight_sums::F
 actors::I
 targets_entity::I
 actions::I
 bootstrap_scores::F
 old_log_probabilities::F
 old_values::F
 targets::F
 advantages::F
end

function _pack_ppo_batch(
 steps::Vector{TrajectoryStep}, targets::Vector{Float32}, advantages::Vector{Float32},
)::PpoBatch
 count = length(steps)
 total_entities = total_candidates = 0
 for step in steps
  total_entities += length(step.observation.entities)
  total_candidates += length(step.observation.candidates)
 end
 headers = Matrix{Float32}(undef, HEADER_FEATURE_COUNT, count)
 entities = Matrix{Float32}(undef, ENTITY_FEATURE_COUNT, total_entities)
 candidates = Matrix{Float32}(undef, CANDIDATE_FEATURE_COUNT, total_candidates)
 entity_offsets = Vector{Int}(undef, count + 1)
 candidate_offsets = Vector{Int}(undef, count + 1)
 first_waits = Vector{Bool}(undef, count)
 exploration_weights = Vector{Float32}(undef, total_candidates)
 exploration_weight_sums = Vector{Float32}(undef, count)
 actors = Vector{Int}(undef, total_candidates)
 targets_entity = Vector{Int}(undef, total_candidates)
 actions = Vector{Int}(undef, count)
 bootstrap_scores = Vector{Float32}(undef, total_candidates)
 old_log_probabilities = Vector{Float32}(undef, count)
 old_values = Vector{Float32}(undef, count)

 next_entity = 1
 next_candidate = 1
 for index in eachindex(steps)
  step = steps[index]
  observation = step.observation
  isempty(observation.candidates) &&
   throw(ArgumentError("terminal states have no selectable candidates"))
  0 <= step.action < length(observation.candidates) ||
   throw(ArgumentError("candidate index $(step.action) is outside the supplied candidate sequence"))
  entity_offsets[index] = next_entity
  first_waits[index] = candidate_kind(first(observation.candidates)) == 0
  candidate_offsets[index] = next_candidate
  header = _header_features(observation)
  _feature_column!(headers, index, header)
  _entity_columns!(entities, next_entity, observation.entities)
  next_entity += length(observation.entities)
  skip_wait = first_waits[index] && length(observation.candidates) > 1
  weight_sum = 0.0f0
  for (local_index, candidate) in enumerate(observation.candidates)
   _candidate_features!(@view(candidates[:, next_candidate]), candidate, observation, header)
   weight = _training_exploration_weight(candidate)
   exploration_weights[next_candidate] = weight
   if !skip_wait || local_index > 1
    weight_sum += weight
   end
   actor = candidate_actor(candidate)
   target = candidate_target(candidate)
   # Global indices are fixed here; one past the final entity is a zero reference.
   actors[next_candidate] = iszero(actor) ? total_entities + 1 : entity_offsets[index] + actor - 1
   targets_entity[next_candidate] = iszero(target) ? total_entities + 1 : entity_offsets[index] + target - 1
   bootstrap_scores[next_candidate] = candidate_bootstrap_score(candidate)
   next_candidate += 1
  end
  exploration_weight_sums[index] = weight_sum
  actions[index] = candidate_offsets[index] + step.action
  old_log_probabilities[index] = step.old_log_probability
  old_values[index] = step.old_value
 end
 entity_offsets[end] = next_entity
 candidate_offsets[end] = next_candidate
 return PpoBatch(
  headers, entities, candidates, entity_offsets, candidate_offsets, first_waits,
  exploration_weights, exploration_weight_sums,
  actors, targets_entity, actions, bootstrap_scores,
  old_log_probabilities, old_values, targets, advantages,
 )
end

# CPU: build both heads' inputs in final column order. The critic's two
# blocks double as scratch for the global and pooled contexts. No repeated
# context matrix, entity-reference matrix, or concatenations are needed.
function _packed_inputs(headers::Matrix{Float32}, entities, candidates::Matrix{Float32}, batch::PpoBatch)
 d, count = size(headers)
 entity_count = isnothing(entities) ? 0 : size(entities, 2)
 actor_inputs = Matrix{Float32}(undef, 4d, size(candidates, 2))
 critic_inputs = zeros(Float32, 2d, count)
 @inbounds for state in 1:count
  first_entity = batch.entity_offsets[state]
  next_entity = batch.entity_offsets[state+1]
  for entity in first_entity:next_entity-1, row in 1:d
   critic_inputs[d+row, state] += entities[row, entity]
  end
  if first_entity < next_entity
   scale = 1.0f0 / Float32(next_entity - first_entity)
   for row in 1:d
    critic_inputs[d+row, state] *= scale
   end
  end
  for row in 1:d
   critic_inputs[row, state] = headers[row, state] + critic_inputs[d+row, state]
  end
  for col in batch.candidate_offsets[state]:batch.candidate_offsets[state+1]-1
   actor = batch.actors[col]
   target = batch.targets_entity[col]
   for row in 1:d
    actor_inputs[row, col] = critic_inputs[row, state]
    actor_inputs[d+row, col] = candidates[row, col]
    actor_inputs[2d+row, col] = actor <= entity_count ? entities[row, actor] : 0.0f0
    actor_inputs[3d+row, col] = target <= entity_count ? entities[row, target] : 0.0f0
   end
  end
 end
 return actor_inputs, critic_inputs
end

function ChainRulesCore.rrule(
 ::typeof(_packed_inputs), headers::Matrix{Float32}, entities, candidates::Matrix{Float32}, batch::PpoBatch,
)
 inputs = _packed_inputs(headers, entities, candidates, batch)
 function inputs_pullback(cotangent)
  cotangent = ChainRulesCore.unthunk(cotangent)
  none = ChainRulesCore.NoTangent()
  zero = ChainRulesCore.ZeroTangent()
  cotangent isa ChainRulesCore.AbstractZero && return (none, zero, zero, zero, none)
  actor_grad = ChainRulesCore.unthunk(cotangent[1])
  critic_grad = ChainRulesCore.unthunk(cotangent[2])
  has_actor = !(actor_grad isa ChainRulesCore.AbstractZero)
  has_critic = !(critic_grad isa ChainRulesCore.AbstractZero)
  d, count = size(headers)
  header_grad = zeros(Float32, d, count)
  entity_grad = isnothing(entities) ? none : similar(entities)
  entity_count = isnothing(entities) ? 0 : size(entities, 2)
  candidate_grad = has_actor ? view(actor_grad, d+1:2d, :) : zero
  @inbounds for state in 1:count
   columns = batch.candidate_offsets[state]:batch.candidate_offsets[state+1]-1
   if has_actor
    for col in columns, row in 1:d
     header_grad[row, state] += actor_grad[row, col]
    end
   end
   if has_critic
    for row in 1:d
     header_grad[row, state] += critic_grad[row, state]
    end
   end
   first_entity = batch.entity_offsets[state]
   next_entity = batch.entity_offsets[state+1]
   first_entity == next_entity && continue
   # Initialize each entity once from its pooled gradient before scattering
   # references. An actor and target may be the same entity, even repeatedly.
   scale = 1.0f0 / Float32(next_entity - first_entity)
   for entity in first_entity:next_entity-1, row in 1:d
    pooled = header_grad[row, state]
    has_critic && (pooled += critic_grad[d+row, state])
    entity_grad[row, entity] = pooled * scale
   end
   has_actor || continue
   for col in columns
    actor = batch.actors[col]
    target = batch.targets_entity[col]
    if actor <= entity_count
     for row in 1:d
      entity_grad[row, actor] += actor_grad[2d+row, col]
     end
    end
    if target <= entity_count
     for row in 1:d
      entity_grad[row, target] += actor_grad[3d+row, col]
     end
    end
   end
  end
  return (none, header_grad, entity_grad, candidate_grad, none)
 end
 return inputs, inputs_pullback
end

# The segmented catalog derivative avoids a full-catalog tangent per state.
function _segmented_policy_statistics_with_cache(
 scores::Vector{Float32}, offsets::Vector{Int}, actions::Vector{Int}, first_waits::Vector{Bool},
 exploration_weights::Vector{Float32}, exploration_weight_sums::Vector{Float32},
)
 count = length(actions)
 statistics = Matrix{Float32}(undef, 2, count)
 log_probabilities = similar(scores)
 probabilities = similar(scores)
 # NNlib's dense-vector reduction avoids the temporary arrays incurred
 # when both the input and destination are views.
 segment_logs = Float32[]
 for index in eachindex(actions)
  first_candidate = offsets[index]
  last_candidate = offsets[index+1] - 1
  skip_wait = first_waits[index] && last_candidate > first_candidate
  weight_sum = exploration_weight_sums[index]
  segment = first_candidate:last_candidate
  Flux.NNlib.logsoftmax!(resize!(segment_logs, length(segment)), @view(scores[segment]))
  entropy = 0.0f0
  for (local_index, candidate) in enumerate(segment)
   policy_log_probability = segment_logs[local_index]
   log_probability = _training_mixture_log_probability(
    policy_log_probability, local_index, skip_wait,
    TRAIN_EXPLORATION_FRACTION * exploration_weights[candidate] / weight_sum,
   )
   log_probabilities[candidate] = log_probability
   probabilities[candidate] = exp(policy_log_probability)
   entropy -= exp(log_probability) * log_probability
  end
  statistics[1, index] = log_probabilities[actions[index]]
  statistics[2, index] = entropy
 end
 return statistics, log_probabilities, probabilities
end

_segmented_policy_statistics(
 scores::Vector{Float32}, offsets::Vector{Int}, actions::Vector{Int}, first_waits::Vector{Bool},
 exploration_weights::Vector{Float32}, exploration_weight_sums::Vector{Float32},
) = first(_segmented_policy_statistics_with_cache(
 scores, offsets, actions, first_waits, exploration_weights, exploration_weight_sums,
))

function ChainRulesCore.rrule(
 ::typeof(_segmented_policy_statistics),
 scores::Vector{Float32}, offsets::Vector{Int}, actions::Vector{Int}, first_waits::Vector{Bool},
 exploration_weights::Vector{Float32}, exploration_weight_sums::Vector{Float32},
)
 statistics, log_probabilities, probabilities =
  _segmented_policy_statistics_with_cache(
   scores, offsets, actions, first_waits, exploration_weights, exploration_weight_sums,
  )
 function segmented_pullback(cotangent)
  cotangent = ChainRulesCore.unthunk(cotangent)
  if cotangent isa ChainRulesCore.AbstractZero
   return (
    ChainRulesCore.NoTangent(), ChainRulesCore.ZeroTangent(),
    ChainRulesCore.NoTangent(), ChainRulesCore.NoTangent(), ChainRulesCore.NoTangent(),
    ChainRulesCore.NoTangent(), ChainRulesCore.NoTangent(),
   )
  end
  score_gradient = similar(scores)
  for index in eachindex(actions)
   log_probability_gradient = cotangent[1, index]
   entropy_gradient = cotangent[2, index]
   first_candidate = offsets[index]
   last_candidate = offsets[index+1] - 1
   action = actions[index]
   # The policy's softmax p is the only score-dependent part of q.
   # Summing p_i log(q_i) (not q_i log(q_i)) is required by dH(q)/ds.
   policy_weighted_log_probability = 0.0f0
   for candidate in first_candidate:last_candidate
    policy_weighted_log_probability += probabilities[candidate] * log_probabilities[candidate]
   end
   skip_wait = first_waits[index] && last_candidate > first_candidate
   action_factor = skip_wait && action == first_candidate ? 1.0f0 :
                   TRAIN_POLICY_FRACTION *
                   probabilities[action] / exp(log_probabilities[action])
   for candidate in first_candidate:last_candidate
    probability = probabilities[candidate]
    score_gradient[candidate] =
     log_probability_gradient * action_factor * ((candidate == action ? 1.0f0 : 0.0f0) - probability) -
     entropy_gradient * TRAIN_POLICY_FRACTION * probability *
     (log_probabilities[candidate] - policy_weighted_log_probability)
   end
  end
  return (
   ChainRulesCore.NoTangent(), score_gradient,
   ChainRulesCore.NoTangent(), ChainRulesCore.NoTangent(), ChainRulesCore.NoTangent(),
   ChainRulesCore.NoTangent(), ChainRulesCore.NoTangent(),
  )
 end
 return statistics, segmented_pullback
end

# Temperature is fixed by the trainer, not sampled from the environment while
# the background worker updates a batch. These are the actual behavior-policy
# log probabilities and entropy, rather than statistics of an untempered proxy.
function _segmented_temperature_statistics_with_cache(
 scores::Vector{Float32}, offsets::Vector{Int}, actions::Vector{Int}, temperature::Float32,
)
 statistics = Matrix{Float32}(undef, 2, length(actions))
 log_probabilities = similar(scores)
 probabilities = similar(scores)
 for index in eachindex(actions)
  first_candidate = offsets[index]
  last_candidate = offsets[index+1] - 1
  maximum_score = -Inf32
  for candidate in first_candidate:last_candidate
   maximum_score = max(maximum_score, scores[candidate] / temperature)
  end
  normalization = 0.0f0
  for candidate in first_candidate:last_candidate
   normalization += exp(scores[candidate] / temperature - maximum_score)
  end
  log_normalization = log(normalization)
  entropy = 0.0f0
  for candidate in first_candidate:last_candidate
   log_probability = scores[candidate] / temperature - maximum_score - log_normalization
   log_probabilities[candidate] = log_probability
   probability = exp(log_probability)
   probabilities[candidate] = probability
   entropy -= probability * log_probability
  end
  statistics[1, index] = log_probabilities[actions[index]]
  statistics[2, index] = entropy
 end
 return statistics, log_probabilities, probabilities
end

_segmented_temperature_statistics(
 scores::Vector{Float32}, offsets::Vector{Int}, actions::Vector{Int}, temperature::Float32,
) = first(_segmented_temperature_statistics_with_cache(scores, offsets, actions, temperature))

function ChainRulesCore.rrule(
 ::typeof(_segmented_temperature_statistics),
 scores::Vector{Float32}, offsets::Vector{Int}, actions::Vector{Int}, temperature::Float32,
)
 statistics, log_probabilities, probabilities =
  _segmented_temperature_statistics_with_cache(scores, offsets, actions, temperature)
 function temperature_pullback(cotangent)
  cotangent = ChainRulesCore.unthunk(cotangent)
  if cotangent isa ChainRulesCore.AbstractZero
   return (ChainRulesCore.NoTangent(), ChainRulesCore.ZeroTangent(),
    ChainRulesCore.NoTangent(), ChainRulesCore.NoTangent(), ChainRulesCore.NoTangent())
  end
  score_gradient = similar(scores)
  for index in eachindex(actions)
   first_candidate = offsets[index]
   last_candidate = offsets[index+1] - 1
   weighted_log_probability = 0.0f0
   for candidate in first_candidate:last_candidate
    weighted_log_probability += probabilities[candidate] * log_probabilities[candidate]
   end
   for candidate in first_candidate:last_candidate
    probability = probabilities[candidate]
    score_gradient[candidate] = (
     cotangent[1, index] * ((candidate == actions[index] ? 1.0f0 : 0.0f0) - probability) -
     cotangent[2, index] * probability *
     (log_probabilities[candidate] - weighted_log_probability)
    ) / temperature
   end
  end
  return (ChainRulesCore.NoTangent(), score_gradient,
   ChainRulesCore.NoTangent(), ChainRulesCore.NoTangent(), ChainRulesCore.NoTangent())
 end
 return statistics, temperature_pullback
end

function _policy_statistics(scores, batch::PpoBatch, temperature)
 return isnothing(temperature) ? _segmented_policy_statistics(
  scores, batch.candidate_offsets, batch.actions, batch.first_waits,
  batch.exploration_weights, batch.exploration_weight_sums,
 ) : _segmented_temperature_statistics(
  scores, batch.candidate_offsets, batch.actions, temperature,
 )
end

include("device_training.jl")

function _packed_forward(policy::AiPolicy, batch::AbstractPpoBatch; actor_only::Bool=false)
 headers = policy.header_encoder(batch.headers)
 # Skipping the empty encoder keeps its gradient `nothing`, so Adam does
 # not advance the entity momentum on an entity-free batch.
 entities = isempty(batch.entities) ? nothing : policy.entity_encoder(batch.entities)
 candidates = policy.candidate_encoder(batch.candidates)
 score_inputs, value_inputs = _packed_inputs(headers, entities, candidates, batch)
 scores = vec(policy.score_head(score_inputs)) .+ batch.bootstrap_scores
 actor_only && return scores
 return scores, vec(policy.value_head(value_inputs))
end

function _ppo_loss(
 policy::AiPolicy, batch::AbstractPpoBatch, clip_epsilon::Float32,
 value_coefficient::Float32, entropy_coefficient::Float32,
 temperature::Union{Nothing,Float32}=nothing,
)
 count = size(batch.headers, 2)
 scores, values = _packed_forward(policy, batch)
 # Segment reductions and GPU ragged gathers use custom rules; clipping retains
 # ordinary Flux AD semantics, including min/max/clamp tie behavior.
 statistics = _policy_statistics(scores, batch, temperature)
 log_probabilities = @view statistics[1, :]
 entropy = @view statistics[2, :]
 ratio = exp.(log_probabilities .- batch.old_log_probabilities)
 unclipped_policy = ratio .* batch.advantages
 clipped_policy = clamp.(ratio, 1.0f0 - clip_epsilon, 1.0f0 + clip_epsilon) .* batch.advantages
 actor_loss = .-min.(unclipped_policy, clipped_policy)
 unclipped_value_loss = (values .- batch.targets) .^ 2
 clipped_values = batch.old_values .+
                  clamp.(values .- batch.old_values, -clip_epsilon, clip_epsilon)
 clipped_value_loss = (clipped_values .- batch.targets) .^ 2
 critic_loss = 0.5f0 .* max.(unclipped_value_loss, clipped_value_loss)
 loss = sum(actor_loss .+ value_coefficient .* critic_loss .-
            entropy_coefficient .* entropy)
 return loss / Float32(count)
end
