import ChainRulesCore
import CUDA
using Flux
using LinearAlgebra
using Random
using Serialization
using Statistics

const STATE_VERSION = UInt32(5)
const STATE_HEADER_WORDS = 22
const HEADER_FEATURE_COUNT = STATE_HEADER_WORDS + 16
const ENTITY_WORDS = 19
const ENTITY_FEATURE_COUNT = 64
const CANDIDATE_WORDS = 13
const MAX_CANDIDATES = 512
const MAX_STATE_WORDS = 1_048_576
const MAX_ENTITY_COUNT = div(MAX_STATE_WORDS - STATE_HEADER_WORDS, ENTITY_WORDS)
const CANDIDATE_KIND_COUNT = 19
const CANDIDATE_VERB_COUNT = 27
const ECONOMY_FEATURE_COUNT = 4
const ACTOR_MASK_OFFSET = 10 + CANDIDATE_KIND_COUNT + CANDIDATE_VERB_COUNT + 32
const _ATTACK_OFFER_COLUMN = ACTOR_MASK_OFFSET + 13
const ECONOMY_OFFSET = ACTOR_MASK_OFFSET + CANDIDATE_VERB_COUNT + 16
const ECONOMY_COLUMNS = (ECONOMY_OFFSET + 1):(ECONOMY_OFFSET + ECONOMY_FEATURE_COUNT)
const RESERVE_COLUMN = last(ECONOMY_COLUMNS) + 1
const CANDIDATE_FEATURE_COUNT = RESERVE_COLUMN
const EMBED_DIM = 48
const HIDDEN_DIM = 96
const CHECKPOINT_VERSION = 10
const CATALOG_VERSION = 10
const REWARD_VERSION = 4
const POLICY_VERSION = 8
const PPO_VERSION = 1
const DEFAULT_RANDOM_SEED = 0x574131
const DEFAULT_BATCH_SIZE = 128
const DEFAULT_ROLLOUT_FRAGMENT = 32
const DEFAULT_PPO_EPOCHS = 4
const DEFAULT_CHECKPOINT_EVERY = 16
const DEFAULT_LEAGUE_SNAPSHOT_EVERY = 8
const DEFAULT_LEAGUE_MAX_SNAPSHOTS = 8
const PPO_ALGORITHM = "trajectory-ppo-gae-v1"
const TRAIN_EXPLORATION_FRACTION = 0.8f0
const TRAIN_POLICY_FRACTION = 1.0f0 - TRAIN_EXPLORATION_FRACTION
const TRAIN_LOG_POLICY_FRACTION = log(TRAIN_POLICY_FRACTION)

include("training_temperature.jl")


function training_seed_from_environment()::Int
 raw = get(ENV, "WAR1GUS_AI_SEED", "")
 isempty(raw) && return DEFAULT_RANDOM_SEED
 seed = tryparse(Int, raw)
 !isnothing(seed) || throw(ArgumentError("WAR1GUS_AI_SEED must be an integer"))
 return seed
end
const MODE_INFERENCE = :inference
const MODE_SKIRMISH = :skirmish
const MODE_TRAIN = :train
const MODE_RESET_TRAIN = :reset_train
const MODE_LEAGUE = :league
const MODE_LEAGUE_EVALUATE = :league_evaluate

const CANDIDATE_NAMES = (
 "wait",
 "gather-gold",
 "gather-wood",
 "build",
 "train",
 "research",
 "attack-entity",
 "move-group",
 "explore",
 "repair",
 "formation",
 "defend",
 "cast-spell",
 "actor-choice",
 "action-choice",
 "entity-choice",
 "x-choice",
 "y-choice",
 "page-choice",
)

"""Return the stable name for a v5 candidate kind."""
function candidate_name(kind::Integer)::String
 0 <= kind < CANDIDATE_KIND_COUNT || throw(ArgumentError("candidate kind $kind is outside the v5 catalog"))
 return CANDIDATE_NAMES[Int(kind)+1]
end

struct EntityObservation
 words::NTuple{ENTITY_WORDS,UInt32}
end

struct CandidateObservation
 words::NTuple{CANDIDATE_WORDS,UInt32}
end

struct StateObservation
 header::NTuple{STATE_HEADER_WORDS,UInt32}
 entities::Vector{EntityObservation}
 candidates::Vector{CandidateObservation}
end

@inline player_of(state::AbstractVector{<:Integer}) = UInt32(state[2])
@inline state_entity_count(state::AbstractVector{<:Integer}) = Int(UInt32(state[11]))
@inline state_candidate_count(state::AbstractVector{<:Integer}) = Int(UInt32(state[12]))
@inline candidate_kind(candidate::CandidateObservation) = Int(candidate.words[1])
@inline candidate_actor(candidate::CandidateObservation) = Int(candidate.words[2])
@inline candidate_target(candidate::CandidateObservation) = Int(candidate.words[3])
@inline candidate_bootstrap_score(candidate::CandidateObservation) = _signed_word(candidate.words[12]) / 1_000.0f0

@inline function _signed_word(word::UInt32)::Float32
 return word <= UInt32(typemax(Int32)) ? Float32(word) :
        Float32(Int64(word) - 4_294_967_296)
end

"""Return separately logged shaping components carried in a v5 state header."""
function reward_components(state::AbstractVector{<:Integer})
 length(state) >= STATE_HEADER_WORDS || throw(ArgumentError("AI state has $(length(state)) words, shorter than its v5 header"))
 return (
  enemy_progress=_signed_word(UInt32(state[19])),
  own_loss=_signed_word(UInt32(state[20])),
  time=_signed_word(UInt32(state[21])),
  terminal_component=_signed_word(UInt32(state[22])),
 )
end

"""Validate a complete variable-length v5 state and its authoritative candidate catalog."""
function validate_state(
 state::AbstractVector{<:Integer};
 terminal::Bool=false,
 frame_candidate_count::Union{Nothing,Integer}=nothing,
)::Nothing
 length(state) >= STATE_HEADER_WORDS ||
  throw(ArgumentError("AI state has $(length(state)) words, shorter than its v5 header"))
 UInt32(state[1]) == STATE_VERSION ||
  throw(ArgumentError("unsupported AI state protocol version $(state[1])"))

 entity_count = state_entity_count(state)
 candidate_count = state_candidate_count(state)
 entity_count <= MAX_ENTITY_COUNT ||
  throw(ArgumentError("AI state has $entity_count entities, exceeding the defensive cap of $MAX_ENTITY_COUNT"))
 candidate_count <= MAX_CANDIDATES ||
  throw(ArgumentError("AI state has $candidate_count candidates, exceeding the defensive cap of $MAX_CANDIDATES"))
 if terminal
  candidate_count == 0 || throw(ArgumentError("AI terminal state must not contain candidates"))
 else
  candidate_count >= 1 || throw(ArgumentError("AI step state must contain at least the wait candidate"))
 end
 if !isnothing(frame_candidate_count)
  Int(frame_candidate_count) == candidate_count ||
   throw(ArgumentError("AI frame candidate count $(frame_candidate_count) disagrees with state candidate count $candidate_count"))
 end

 expected_words = STATE_HEADER_WORDS + ENTITY_WORDS * entity_count + CANDIDATE_WORDS * candidate_count
 expected_words <= MAX_STATE_WORDS ||
  throw(ArgumentError("AI state has $expected_words words, exceeding the protocol cap of $MAX_STATE_WORDS"))
 length(state) == expected_words ||
  throw(ArgumentError("AI state has $(length(state)) words, expected $expected_words from its v5 counts"))
 return _validate_records(state, entity_count, candidate_count)
end

function _validate_records(state::AbstractVector{<:Integer}, entity_count::Int, candidate_count::Int)
 for entity_index in 1:entity_count
  offset = STATE_HEADER_WORDS + (entity_index - 1) * ENTITY_WORDS
  resource = UInt32(state[offset+15])
  resource <= 2 ||
   throw(ArgumentError("AI entity $entity_index has unknown current-order resource $resource"))
  goal = UInt32(state[offset+17])
  goal <= entity_count ||
   throw(ArgumentError("AI entity $entity_index references current-order goal $goal outside 0:$entity_count"))
  x, y = UInt32(state[offset+18]), UInt32(state[offset+19])
  ((x == 0 && y == 0) || (1 <= x <= UInt32(state[9]) && 1 <= y <= UInt32(state[10]))) ||
   throw(ArgumentError("AI entity $entity_index has an invalid current-order target ($x, $y)"))
 end
 candidate_count == 0 && return nothing
 first_candidate = STATE_HEADER_WORDS + ENTITY_WORDS * entity_count + 1
 UInt32(state[first_candidate]) == 0 ||
  throw(ArgumentError("AI candidate 1 must be the wait candidate"))
 for candidate_index in 1:candidate_count
  offset = first_candidate + (candidate_index - 1) * CANDIDATE_WORDS
  kind = Int(UInt32(state[offset]))
  0 <= kind < CANDIDATE_KIND_COUNT ||
   throw(ArgumentError("AI candidate $candidate_index has unknown kind $kind"))
  mask = UInt32(state[offset+12])
  if kind == 13
   0 < mask <= (UInt32(1) << CANDIDATE_VERB_COUNT) - UInt32(1) ||
    throw(ArgumentError("AI actor-choice candidate $candidate_index has invalid verb mask $mask"))
  else
   iszero(mask) || throw(ArgumentError("AI candidate $candidate_index has verb mask outside actor choice"))
  end
  Int(UInt32(state[offset+7])) <= CANDIDATE_VERB_COUNT ||
   throw(ArgumentError("AI candidate $candidate_index has unknown verb ID $(state[offset+7])"))
  for field in (2, 3)
   entity_index = Int(UInt32(state[offset+field-1]))
   0 <= entity_index <= entity_count ||
    throw(ArgumentError("AI candidate $candidate_index references entity $entity_index outside 0:$entity_count"))
  end
 end
 return nothing
end

# A separate call keeps the record offset immutable in the ntuple closure. Capturing
# parse_state's incremented offset would box it once per record.
@inline function _record_words(
 state::AbstractVector{<:Integer},
 offset::Int,
 ::Val{N},
)::NTuple{N,UInt32} where N
 return ntuple(field -> UInt32(@inbounds state[offset+field-1]), Val(N))
end

"""Parse a complete v5 state into header, entity, and candidate records."""
function parse_state(
 state::AbstractVector{<:Integer};
 terminal::Bool=false,
 validated::Bool=false,
)::StateObservation
 Base.require_one_based_indexing(state)
 validated || validate_state(state; terminal)
 header = _record_words(state, 1, Val(STATE_HEADER_WORDS))
 entity_count = Int(header[11])
 candidate_count = Int(header[12])
 entities = Vector{EntityObservation}(undef, entity_count)
 offset = STATE_HEADER_WORDS + 1
 for index in eachindex(entities)
  entities[index] = EntityObservation(_record_words(state, offset, Val(ENTITY_WORDS)))
  offset += ENTITY_WORDS
 end
 candidates = Vector{CandidateObservation}(undef, candidate_count)
 for index in eachindex(candidates)
  candidates[index] = CandidateObservation(_record_words(state, offset, Val(CANDIDATE_WORDS)))
  offset += CANDIDATE_WORDS
 end
 return StateObservation(header, entities, candidates)
end

"""Variable candidate-scoring policy with entity-aware context and a scalar value head."""
struct AiPolicy{H<:Dense,E<:Dense,C<:Dense,S<:Chain,V<:Chain}
 header_encoder::H
 entity_encoder::E
 candidate_encoder::C
 score_head::S
 value_head::V
end

Flux.@layer AiPolicy

function create_policy(; seed::Integer=DEFAULT_RANDOM_SEED)
 rng = MersenneTwister(seed)
 return _build_policy((dimensions...) -> Flux.glorot_uniform(rng, dimensions...))
end

function _build_policy(init)
 return AiPolicy(
  Dense(HEADER_FEATURE_COUNT => EMBED_DIM, tanh; init),
  Dense(ENTITY_FEATURE_COUNT => EMBED_DIM, tanh; init),
  Dense(CANDIDATE_FEATURE_COUNT => EMBED_DIM, tanh; init),
  Chain(Dense(4 * EMBED_DIM => HIDDEN_DIM, tanh; init), Dense(HIDDEN_DIM => 1; init)),
  Chain(Dense(2 * EMBED_DIM => HIDDEN_DIM, tanh; init), Dense(HIDDEN_DIM => 1; init)),
 )
end

@inline _bounded(value::Real, scale::Real) = clamp(Float32(value) / Float32(scale), -4.0f0, 4.0f0)
@inline _hashed_feature(word::UInt32) = Float32(word % UInt32(65_537)) / 65_537.0f0

# The protocol version is fixed by validation and is not a learned numeric feature.
# Keep the historical constant header input when importing older model weights.
@inline function _header_features(header::NTuple{STATE_HEADER_WORDS,UInt32})
 return (
  1.0f0, _bounded(header[2], 8), _bounded(header[3], 8), _bounded(header[4], 300),
  _bounded(header[5], 20_000), _bounded(header[6], 20_000), _bounded(header[7], 200), _bounded(header[8], 200),
  _bounded(header[9], 256), _bounded(header[10], 256), _bounded(header[11], 256), _bounded(header[12], MAX_CANDIDATES),
  _bounded(header[13], 50_000), _bounded(header[14], 50_000), _bounded(header[15], 50_000), _bounded(header[16], 50_000),
  _bounded(header[17], 1_000), _bounded(header[18], 1_000), _bounded(_signed_word(header[19]), 1_000),
  _bounded(_signed_word(header[20]), 1_000), _bounded(_signed_word(header[21]), 100), _bounded(_signed_word(header[22]), 1_000),
 )
end

@inline _idle(flags) = !iszero(flags & 8)
@inline _gap(a::UInt32, b::UInt32) = abs(Int(a) - Int(b))

# Roads belong to the neutral player, including those next to enemy bases.
# Check proximity to an owned hall rather than counting everyone's roads.
function _nearby_roads(entities, hall, limit)
 count = 0
 for entity in entities
  road = entity.words
  if road[4] == 14 && max(_gap(road[5], hall[5]), _gap(road[6], hall[6])) <= 8
   count += 1
   count == limit && break
  end
 end
 return count
end

# Mean pooling can hide the only builder or idle producer among hundreds of
# unrelated entities. Count the observed roles and current orders directly.
function _header_features(observation::StateObservation)
 workers = idle_workers = gold = wood = builders = foundations = 0
 farms = barracks = idle_barracks = training = 0
 troops = idle_troops = enemy_troops = enemy_buildings = 0
 road = false
 for entity in observation.entities
  w = entity.words
  relation, role, flags = w[3], w[4], w[11]
  if relation == 0
   action = flags >> 4
   training += action == 10
   foundations += action == 13
   if role == 1
    workers += 1
    idle_workers += _idle(flags)
    gold += action == 20 && w[15] == 1
    wood += action == 20 && w[15] == 2
    builders += action == 17
   elseif role == 2
    road || (road = _nearby_roads(observation.entities, w, 1) > 0)
   elseif role == 3
    farms += 1
   elseif role == 4
    barracks += 1
    idle_barracks += _idle(flags)
   elseif 8 <= role <= 11
    troops += 1
    idle_troops += _idle(flags)
   end
  elseif relation == 1
   enemy_troops += 8 <= role <= 11
   enemy_buildings += !iszero(flags & 2)
  end
 end
 h = observation.header
 return (
  _header_features(h)..., _bounded(Int(h[7]) - Int(h[8]) - training, 8),
  _bounded(workers, 8), _bounded(idle_workers, 4), _bounded(gold, 4), _bounded(wood, 4),
  _bounded(builders, 2), _bounded(foundations, 2), _bounded(farms, 4), _bounded(barracks, 2),
  _bounded(idle_barracks, 2), _bounded(training, 2), _bounded(troops, 12), _bounded(idle_troops, 8),
  Float32(road), _bounded(enemy_troops, 12), _bounded(enemy_buildings, 12),
 )
end

encode_header(observation::StateObservation) = collect(_header_features(observation))
ChainRulesCore.@non_differentiable encode_header(::StateObservation)

@inline function _worker_action_feature(word::UInt32)::Float32
 return Float32(word >> 4) / 32.0f0 + Float32(word & UInt32(0x0f)) / 512.0f0
end
ChainRulesCore.@non_differentiable _worker_action_feature(::UInt32)

@inline function _worker_phase_feature(word::UInt32)::Float32
 return Float32(word >> 8) / 128.0f0 + Float32(word & UInt32(0xff)) / 32_768.0f0
end
ChainRulesCore.@non_differentiable _worker_phase_feature(::UInt32)

@inline function _worker_cargo_feature(word::UInt32)::Float32
 return _bounded(word >> 4, 16) + Float32(word & UInt32(0x0f)) / 256.0f0
end
ChainRulesCore.@non_differentiable _worker_cargo_feature(::UInt32)

@inline function _worker_range_feature(word::UInt32)::Float32
 return _bounded(word & UInt32(0xff), 32) + _bounded(word >> 8, 100)
end
ChainRulesCore.@non_differentiable _worker_range_feature(::UInt32)

@inline function _entity_features(entity::EntityObservation)
 words = entity.words
 worker = words[4] == 1 && words[3] == 0
 action_feature = words[3] == 0 ? _worker_action_feature(words[11]) : _hashed_feature(words[11])
 range_feature = worker ? _worker_range_feature(words[13]) : _bounded(words[13], 32)
 phase_feature = worker ? _worker_phase_feature(words[14]) : _bounded(words[14], 32)
 return (
  _hashed_feature(words[2]), _bounded(words[3], 4), _bounded(words[4], 16),
  _bounded(words[5], 256), _bounded(words[6], 256), _bounded(words[7], 1_000), _bounded(words[8], 1_000),
  _bounded(words[9], 20_000), _bounded(words[10], 20_000), action_feature,
  worker ? _worker_cargo_feature(words[12]) : _bounded(words[12], 8),
  range_feature, phase_feature,
  Float32(words[15] == 1), Float32(words[15] == 2),
  ntuple(index -> Float32(!iszero(words[16] & (UInt32(1) << (index - 1)))), Val(32))...,
  Float32(!iszero(words[17])),
  Float32(!iszero(words[18]) && !iszero(words[19])),
  iszero(words[18]) ? 0.0f0 : _bounded(words[18] - UInt32(1), 256),
  iszero(words[19]) ? 0.0f0 : _bounded(words[19] - UInt32(1), 256),
 )
end
ChainRulesCore.@non_differentiable _entity_features(::EntityObservation)

# Without the containing observation a goal ordinal cannot be resolved; state-level
# inference and packed training fill the final thirteen dimensions by reference.
encode_entity(entity::EntityObservation)::Vector{Float32} =
 collect((_entity_features(entity)..., ntuple(_ -> 0.0f0, Val(13))...))

@inline function _feature_column!(matrix::Matrix{Float32}, column::Int, features::NTuple{N,Float32}) where N
 @inbounds for row in 1:N
  matrix[row, column] = features[row]
 end
 return nothing
end

# Resolve goals only after writing every entity: references may point forward
# or form cycles, and their ordinals are local to this observation.
function _entity_columns!(matrix::Matrix{Float32}, first_column::Int, entities::Vector{EntityObservation})
 for (index, entity) in enumerate(entities)
  _feature_column!(matrix, first_column + index - 1, _entity_features(entity))
 end
 for (index, entity) in enumerate(entities)
  column = first_column + index - 1
  goal = Int(entity.words[17])
  goal == 0 || checkbounds(entities, goal)
  @inbounds for row in 1:13
   matrix[51+row, column] = goal == 0 ? 0.0f0 : matrix[row, first_column+goal-1]
  end
 end
 return nothing
end

# A missing reference is not a unit at (0,0). X-stage build sites have
# only a column; forest columns also carry the nearest legal Y in word 6.
@inline function _tactical_features(candidate, observation::StateObservation)
 w = candidate.words
 actor, target = candidate_actor(candidate), candidate_target(candidate)
 flags = actor == 0 ? UInt32(0) : observation.entities[actor].words[11]
 action = flags >> 4
 dx = dy = 0
 proximity = health = 0f0
 role = target_flags = UInt32(0)
 if target != 0
  t = observation.entities[target].words
  role, target_flags = t[4], t[11]
  health = Float32(t[7]) / max(1f0, Float32(t[8]))
 end
 if actor != 0 && (target != 0 || w[1] == 16 || w[1] == 17)
  a = observation.entities[actor].words
  if target != 0
   dx, dy = _gap(a[5], t[5]), _gap(a[6], t[6])
  else
   dx = _gap(a[5], w[5])
   dy = w[1] == 17 || w[8] == 11 ? _gap(a[6], w[6]) : 0
  end
  proximity = inv(1f0 + Float32(max(dx, dy)))
 end
 return (
  Float32(_idle(flags)), Float32(action == 20), Float32(action == 17 || action == 10), Float32(action == 6),
  Float32(role == 1), Float32(role == 2), Float32(role == 4), Float32(!iszero(target_flags & 1)),
  Float32(!iszero(target_flags & 2)), health,
  _bounded(dx, 24), _bounded(dy, 24), _bounded(max(dx, dy), 24), proximity,
  iszero(w[9]) ? 0f0 : _bounded(Int(observation.header[5]) - Int(w[9]), 500),
  iszero(w[10]) ? 0f0 : _bounded(Int(observation.header[6]) - Int(w[10]), 500),
 )
end

# As for isolated entity goals, never interpret structural ordinals as measurements.
_tactical_features(candidate, ::Nothing) = ntuple(_ -> 0f0, Val(16))

# Same byte-wise FNV-1a as Lua StableHash32. ActionIdentity includes the
# verb, so a build candidate cannot be compared to a bare unit type hash.
_action_hash(name) = foldl((a, b) -> (a ⊻ b) * UInt32(16777619), codeunits(name); init=UInt32(2166136261))
const FARM_ACTIONS = _action_hash.(("build-at:unit-human-farm", "build-at:unit-orc-farm"))
const BARRACKS_ACTIONS = _action_hash.(("build-at:unit-human-barracks", "build-at:unit-orc-barracks"))

# Cross the current economic state with the actual menu. In particular,
# neutral roads never contribute to the action's owned-unit count. A town
# hall can offer construction when it cannot recruit (and vice versa).
@inline function _economy_features!(out, candidate, observation, header)
 fill!(out, 0f0)
 w = candidate.words
 actor = candidate_actor(candidate)
 (isnothing(observation) || actor == 0 || !(w[1] in (13, 14))) && return
 unit = observation.entities[actor].words
 unit[3] == 0 || return
 role = unit[4]
 if w[1] == 13 && role == 2 && !iszero(w[13] & (1 << 18)) # build-at offered
  train = !iszero(w[13] & (1 << 22))
  roads = iszero(header[36]) ? 0 : _nearby_roads(observation.entities, unit, train ? 1 : 17)
  # Distinguish a stalled settlement from a new map with unassigned
  # workers. Don't penalize the hall for density if it can also recruit.
  out[1] = roads == 0 && header[26] + header[27] > 0f0
  out[2] = Float32(max(0, roads - 1)) / 16f0
 elseif w[1] == 14 && role == 1
  if w[8] == 19
   # Word 11 counts finished products. The roster includes foundations.
   if w[4] in FARM_ACTIONS
    out[3] = 4f0 * header[30] > w[11]
   elseif w[4] in BARRACKS_ACTIONS
    out[3] = 2f0 * header[31] > w[11]
   end
  elseif w[8] == 15 || w[8] == 11
   same, other = w[8] == 15 ? (header[26], header[27]) : (header[27], header[26])
   out[4] = iszero(same) && !iszero(other)
  end
 end
 return nothing
end

# Write the long one-hot and bit fields directly into their final column.
@inline function _candidate_features!(output::AbstractVector{Float32}, candidate::CandidateObservation, observation, header)
 words = candidate.words
 @inbounds begin
  output[1] = _bounded(words[1], 13)
  output[2] = _hashed_feature(words[4])
  output[3] = _bounded(words[5], 256)
  output[4] = _bounded(words[6], 256)
  output[5] = _bounded(words[7], 128)
  output[6] = _bounded(words[8], 32)
  output[7] = _bounded(words[9], 20_000)
  output[8] = _bounded(words[10], 20_000)
  output[9] = _bounded(words[11], 32)
  output[10] = _bounded(_signed_word(words[12]), 1_000)
  for index in 1:CANDIDATE_KIND_COUNT
   output[10+index] = Float32(words[1] == index - 1)
  end
  verb_offset = 10 + CANDIDATE_KIND_COUNT
  for index in 1:CANDIDATE_VERB_COUNT
   output[verb_offset+index] = Float32(words[8] == index)
  end
  argument_offset = verb_offset + CANDIDATE_VERB_COUNT
  for bit in 0:31
   output[argument_offset+bit+1] = Float32(!iszero(words[4] & (UInt32(1) << bit)))
  end
  for bit in 0:CANDIDATE_VERB_COUNT-1
   output[ACTOR_MASK_OFFSET+bit+1] = Float32(!iszero(words[13] & (UInt32(1) << bit)))
  end
  tactical = _tactical_features(candidate, observation)
  for index in eachindex(tactical)
   output[ACTOR_MASK_OFFSET+CANDIDATE_VERB_COUNT+index] = tactical[index]
  end
  _economy_features!(@view(output[ECONOMY_COLUMNS]), candidate, observation, header)
  # Cross an idle actor's attack offer with a reserve of at least three idle
  # troops. A lone recruit must not displace a worker or the next training job.
  output[RESERVE_COLUMN] = words[1] == 13 && !iszero(output[_ATTACK_OFFER_COLUMN]) &&
   !iszero(tactical[1]) && header[35] >= 3f0 / 8
 end
 return output
end

encode_candidate(candidate::CandidateObservation, observation=nothing,
                 header=isnothing(observation) ? nothing : _header_features(observation))::Vector{Float32} =
 _candidate_features!(Vector{Float32}(undef, CANDIDATE_FEATURE_COUNT), candidate, observation, header)
ChainRulesCore.@non_differentiable encode_candidate(::CandidateObservation, ::StateObservation, ::Vector{Float32})

# The workspace owns all batch storage. It is not part of Flux.@layer (or any checkpoint),
# and a session never shares it with another session or the PPO worker.
mutable struct InferenceWorkspace
 header_input::Vector{Float32}
 header_embedding::Vector{Float32}
 entity_input::Matrix{Float32}
 entity_embedding::Matrix{Float32}
 entity_context::Vector{Float32}
 global_context::Vector{Float32}
 candidate_input::Matrix{Float32}
 score_input::Matrix{Float32}
 score_base::Vector{Float32}
 hidden::Matrix{Float32}
 scores::Vector{Float32}
 log_probabilities::Vector{Float32}
 value_input::Vector{Float32}
 value_hidden::Vector{Float32}
end

InferenceWorkspace() = InferenceWorkspace(
 Vector{Float32}(undef, HEADER_FEATURE_COUNT), Vector{Float32}(undef, EMBED_DIM),
 Matrix{Float32}(undef, ENTITY_FEATURE_COUNT, 0), Matrix{Float32}(undef, EMBED_DIM, 0),
 zeros(Float32, EMBED_DIM), Vector{Float32}(undef, EMBED_DIM),
 Matrix{Float32}(undef, CANDIDATE_FEATURE_COUNT, 0),
 Matrix{Float32}(undef, 3 * EMBED_DIM, 0), Vector{Float32}(undef, HIDDEN_DIM),
 Matrix{Float32}(undef, HIDDEN_DIM, 0),
 Float32[], Float32[], Vector{Float32}(undef, 2 * EMBED_DIM), Vector{Float32}(undef, HIDDEN_DIM),
)

function _size_workspace!(workspace::InferenceWorkspace, entity_count::Int, candidate_count::Int)
 if entity_count > size(workspace.entity_input, 2)
  capacity = max(entity_count, max(16, 2 * size(workspace.entity_input, 2)))
  workspace.entity_input = Matrix{Float32}(undef, ENTITY_FEATURE_COUNT, capacity)
  workspace.entity_embedding = Matrix{Float32}(undef, EMBED_DIM, capacity)
 end
 if candidate_count > size(workspace.candidate_input, 2)
  capacity = max(candidate_count, max(16, 2 * size(workspace.candidate_input, 2)))
  workspace.candidate_input = Matrix{Float32}(undef, CANDIDATE_FEATURE_COUNT, capacity)
  workspace.score_input = Matrix{Float32}(undef, 3 * EMBED_DIM, capacity)
  workspace.hidden = Matrix{Float32}(undef, HIDDEN_DIM, capacity)
  resize!(workspace.scores, capacity)
 end
 return nothing
end

"""Evaluate the unchanged Flux weights without allocating a Dense result for each record."""
function _inference_scores!(
 workspace::InferenceWorkspace,
 policy::AiPolicy,
 observation::StateObservation,
)
 entity_count = length(observation.entities)
 candidate_count = length(observation.candidates)
 candidate_count > 0 || throw(ArgumentError("terminal states have no selectable candidates"))
 _size_workspace!(workspace, entity_count, candidate_count)

 header_features = _header_features(observation)
 @inbounds for row in 1:HEADER_FEATURE_COUNT
  workspace.header_input[row] = header_features[row]
 end
 header_layer = policy.header_encoder
 mul!(workspace.header_embedding, header_layer.weight, workspace.header_input)
 header_activation = Flux.NNlib.fast_act(header_layer.σ, workspace.header_embedding)
 @inbounds for row in 1:EMBED_DIM
  workspace.header_embedding[row] = header_activation(workspace.header_embedding[row] + header_layer.bias[row])
 end

 fill!(workspace.entity_context, 0.0f0)
 if entity_count > 0
  _entity_columns!(workspace.entity_input, 1, observation.entities)
  @views mul!(
   workspace.entity_embedding[:, 1:entity_count],
   policy.entity_encoder.weight,
   workspace.entity_input[:, 1:entity_count],
  )
  entity_layer = policy.entity_encoder
  entity_activation = Flux.NNlib.fast_act(entity_layer.σ, workspace.entity_embedding)
  @inbounds for column in 1:entity_count, row in 1:EMBED_DIM
   embedding = entity_activation(workspace.entity_embedding[row, column] + entity_layer.bias[row])
   workspace.entity_embedding[row, column] = embedding
   workspace.entity_context[row] += embedding
  end
  @inbounds for row in 1:EMBED_DIM
   workspace.entity_context[row] /= Float32(entity_count)
  end
 end
 @inbounds for row in 1:EMBED_DIM
  workspace.global_context[row] = workspace.header_embedding[row] + workspace.entity_context[row]
 end

 @inbounds for (column, candidate) in enumerate(observation.candidates)
  _candidate_features!(@view(workspace.candidate_input[:, column]), candidate, observation, header_features)
 end
 candidate_layer = policy.candidate_encoder
 @views mul!(
  workspace.score_input[1:EMBED_DIM, 1:candidate_count],
  candidate_layer.weight,
  workspace.candidate_input[:, 1:candidate_count],
 )
 activation = Flux.NNlib.fast_act(candidate_layer.σ, workspace.score_input)
 @inbounds for (column, candidate) in enumerate(observation.candidates)
  actor = candidate_actor(candidate)
  target = candidate_target(candidate)
  for row in 1:EMBED_DIM
   workspace.score_input[row, column] = activation(workspace.score_input[row, column] + candidate_layer.bias[row])
   workspace.score_input[EMBED_DIM+row, column] =
    actor == 0 ? 0.0f0 : workspace.entity_embedding[row, actor]
   workspace.score_input[2*EMBED_DIM+row, column] =
    target == 0 ? 0.0f0 : workspace.entity_embedding[row, target]
  end
 end
 score_hidden, score_output = policy.score_head.layers
 @views mul!(
  workspace.score_base,
  score_hidden.weight[:, 1:EMBED_DIM],
  workspace.global_context,
 )
 @views mul!(
  workspace.hidden[:, 1:candidate_count],
  score_hidden.weight[:, EMBED_DIM+1:4*EMBED_DIM],
  workspace.score_input[:, 1:candidate_count],
 )
 score_activation = Flux.NNlib.fast_act(score_hidden.σ, workspace.hidden)
 @inbounds for column in 1:candidate_count, row in 1:HIDDEN_DIM
  workspace.hidden[row, column] = score_activation(
   workspace.hidden[row, column] + workspace.score_base[row] + score_hidden.bias[row],
  )
 end
 @inbounds for (column, candidate) in enumerate(observation.candidates)
  score = 0.0f0
  for row in 1:HIDDEN_DIM
   score += score_output.weight[1, row] * workspace.hidden[row, column]
  end
  workspace.scores[column] = score + score_output.bias[1] + candidate_bootstrap_score(candidate)
 end
 return @view workspace.scores[1:candidate_count]
end

function _inference_forward!(workspace::InferenceWorkspace, policy::AiPolicy, observation::StateObservation)
 scores = _inference_scores!(workspace, policy, observation)
 @inbounds for row in 1:EMBED_DIM
  workspace.value_input[row] = workspace.global_context[row]
  workspace.value_input[EMBED_DIM+row] = workspace.entity_context[row]
 end
 value_hidden, value_output = policy.value_head.layers
 mul!(workspace.value_hidden, value_hidden.weight, workspace.value_input)
 value_activation = Flux.NNlib.fast_act(value_hidden.σ, workspace.value_hidden)
 @inbounds for row in 1:HIDDEN_DIM
  workspace.value_hidden[row] = value_activation(workspace.value_hidden[row] + value_hidden.bias[row])
 end
 value = 0.0f0
 @inbounds for row in 1:HIDDEN_DIM
  value += value_output.weight[1, row] * workspace.value_hidden[row]
 end
 value += value_output.bias[1]
 return scores, value
end

function _entity_inputs(observation::StateObservation)
 inputs = Matrix{Float32}(undef, ENTITY_FEATURE_COUNT, length(observation.entities))
 _entity_columns!(inputs, 1, observation.entities)
 return inputs
end
ChainRulesCore.@non_differentiable _entity_inputs(::StateObservation)

function _entity_embeddings(policy::AiPolicy, observation::StateObservation)
 return map(policy.entity_encoder, eachcol(_entity_inputs(observation)))
end

function _encoded_context(policy::AiPolicy, observation::StateObservation)
 header = encode_header(observation)
 return policy.header_encoder(header), _entity_embeddings(policy, observation), header
end

function _entity_context(entity_embeddings)
 return isempty(entity_embeddings) ? zeros(Float32, EMBED_DIM) :
        reduce(+, entity_embeddings) ./ Float32(length(entity_embeddings))
end

function _entity_embedding_or_zero(entity_embeddings, index::Integer)
 return index == 0 ? zeros(Float32, EMBED_DIM) : entity_embeddings[index]
end

function _candidate_score(
 policy::AiPolicy,
 candidate::CandidateObservation,
 observation::StateObservation,
 header,
 global_context,
 entity_embeddings,
)
 candidate_embedding = policy.candidate_encoder(encode_candidate(candidate, observation, header))
 actor_embedding = _entity_embedding_or_zero(entity_embeddings, candidate_actor(candidate))
 target_embedding = _entity_embedding_or_zero(entity_embeddings, candidate_target(candidate))
 return only(policy.score_head(vcat(global_context, candidate_embedding, actor_embedding, target_embedding))) +
        candidate_bootstrap_score(candidate)
end

"""Compute all actor and critic outputs from one shared state encoding."""
function _policy_forward(policy::AiPolicy, observation::StateObservation)
 isempty(observation.candidates) && throw(ArgumentError("terminal states have no selectable candidates"))
 header_embedding, entity_embeddings, header = _encoded_context(policy, observation)
 entity_context = _entity_context(entity_embeddings)
 global_context = header_embedding .+ entity_context
 scores = map(
  candidate -> _candidate_score(policy, candidate, observation, header, global_context, entity_embeddings),
  observation.candidates,
 )
 value = only(policy.value_head(vcat(global_context, entity_context)))
 return scores, value
end

"""Score exactly the producer-supplied candidate sequence; no fixed action mask is used."""
function candidate_scores(policy::AiPolicy, observation::StateObservation)
 isempty(observation.candidates) && throw(ArgumentError("terminal states have no selectable candidates"))
 embedding, entities, header = _encoded_context(policy, observation)
 context = isempty(entities) ? embedding : embedding .+ _entity_context(entities)
 return map(c -> _candidate_score(policy, c, observation, header, context, entities), observation.candidates)
end

function candidate_scores(policy::AiPolicy, state::AbstractVector{<:Integer})
 return candidate_scores(policy, parse_state(state))
end

function value_estimate(policy::AiPolicy, observation::StateObservation)
 header, embeddings, _ = _encoded_context(policy, observation)
 context = _entity_context(embeddings)
 global_context = isempty(embeddings) ? header : header .+ context
 return only(policy.value_head(vcat(global_context, context)))
end

function value_estimate(policy::AiPolicy, state::AbstractVector{<:Integer})
 return value_estimate(policy, parse_state(state))
end

function candidate_distribution(policy::AiPolicy, observation::StateObservation)
 scores = candidate_scores(policy, observation)
 return scores, exp.(Flux.logsoftmax(scores))
end

function _candidate_log_probability_and_entropy(scores::AbstractVector{<:Real}, action::Integer)
 0 <= action < length(scores) ||
  throw(ArgumentError("candidate index $action is outside the supplied candidate sequence"))
 log_probabilities = Flux.logsoftmax(scores)
 return log_probabilities[Int(action)+1], -sum(exp.(log_probabilities) .* log_probabilities)
end

function candidate_log_probability_and_entropy(
 policy::AiPolicy,
 observation::StateObservation,
 action::Integer,
)
 return _candidate_log_probability_and_entropy(candidate_scores(policy, observation), action)
end

@inline function _training_mixture_log_probability(
 log_probability::Float32, index::Int, skip_wait::Bool, exploration_probability::Float32,
)::Float32
 # The excluded wait still has its policy mass; use log space so even a
 # vanishingly unlikely wait retains a finite log probability.
 if skip_wait && index == 1
  return log_probability + TRAIN_LOG_POLICY_FRACTION
 end
 return log(TRAIN_POLICY_FRACTION * exp(log_probability) + exploration_probability)
end

@inline _training_exploration_weight(candidate::CandidateObservation)::Float32 =
 candidate.words[7] == UInt32(2) ? 32.0f0 : candidate.words[7] == UInt32(1) ? 8.0f0 : 1.0f0

function _training_exploration_weight_sum(candidates::AbstractVector{CandidateObservation}, skip_wait::Bool)::Float32
 total = 0.0f0
 for index in (1+Int(skip_wait)):length(candidates)
  total += _training_exploration_weight(candidates[index])
 end
 return total
end

function _temperature_normalization(scores, temperature::Float32)
 isfinite(temperature) && temperature > 0.0f0 ||
  throw(ArgumentError("training temperature must be finite and positive"))
 maximum_score = maximum(scores) / temperature
 normalization = 0.0f0
 for score in scores
  normalization += exp(Float32(score) / temperature - maximum_score)
 end
 return maximum_score, log(normalization)
end

@inline function _catalog_mixture(log_probability, candidates, index, skip_wait, weight_sum)
 return _training_mixture_log_probability(
  Float32(log_probability), index, skip_wait,
  TRAIN_EXPLORATION_FRACTION * _training_exploration_weight(candidates[index]) / weight_sum,
 )
end

"""Log probabilities of the selected training policy in original catalog order."""
function training_action_log_probabilities(
 scores::AbstractVector{<:Real}, candidates::AbstractVector{CandidateObservation};
 temperature::Union{Nothing,Float32}=nothing,
)::Vector{Float32}
 count = length(candidates)
 count > 0 || throw(ArgumentError("cannot sample an empty candidate sequence"))
 length(scores) == count || throw(ArgumentError("scores and candidates must have equal lengths"))
 if !isnothing(temperature)
  maximum_score, log_normalization = _temperature_normalization(scores, temperature)
  return [Float32(score) / temperature - maximum_score - log_normalization for score in scores]
 end
 skip_wait = count > 1 && candidate_kind(first(candidates)) == 0
 weight_sum = _training_exploration_weight_sum(candidates, skip_wait)
 return map(
  (index, lp) -> _catalog_mixture(lp, candidates, index, skip_wait, weight_sum),
  eachindex(candidates), Flux.logsoftmax(scores),
 )
end

# Live sessions can overwrite scratch storage; the differentiable API above
# must keep both its input and its return value independent.
function _session_log_probabilities!(workspace, scores, candidates, temperature)
 output = resize!(workspace.log_probabilities, length(scores))
 if isnothing(temperature)
  skip_wait = length(candidates) > 1 && candidate_kind(first(candidates)) == 0
  weight_sum = _training_exploration_weight_sum(candidates, skip_wait)
  Flux.NNlib.logsoftmax!(output, scores)
  for i in eachindex(output)
   output[i] = _catalog_mixture(output[i], candidates, i, skip_wait, weight_sum)
  end
 else
  peak, log_normalization = _temperature_normalization(scores, temperature)
  @. output = scores / temperature - peak - log_normalization
 end
 return output
end


function _sample_from_log_probabilities(log_probabilities::AbstractVector{<:Real}, rng::AbstractRNG)::Int
 isempty(log_probabilities) && throw(ArgumentError("cannot sample an empty candidate sequence"))
 threshold = rand(rng)
 cumulative = zero(eltype(log_probabilities))
 for (index, log_probability) in enumerate(log_probabilities)
  cumulative += exp(log_probability)
  threshold <= cumulative && return index - 1
 end
 return length(log_probabilities) - 1
end

function sample_candidate(
 scores::AbstractVector{<:Real}, candidates::AbstractVector{CandidateObservation}, rng::AbstractRNG;
 temperature::Union{Nothing,Float32}=nothing,
)::Int
 return _sample_from_log_probabilities(
  training_action_log_probabilities(scores, candidates; temperature), rng,
 )
end

"""Choose greedily for inference and stochastically from supplied candidates during training."""
function select_action(
 policy::AiPolicy,
 observation::StateObservation;
 training::Bool=false,
 rng::AbstractRNG=Random.default_rng(),
 temperature::Union{Nothing,Float32}=nothing,
)::Int
 if training
  return sample_candidate(candidate_scores(policy, observation), observation.candidates, rng; temperature)
 end
 return argmax(_inference_scores!(InferenceWorkspace(), policy, observation)) - 1
end

function select_action(policy::AiPolicy, state::AbstractVector{<:Integer}; kwargs...)::Int
 return select_action(policy, parse_state(state); kwargs...)
end

function default_checkpoint_path()::String
 configured = strip(get(ENV, "WAR1GUS_AI_CHECKPOINT", ""))
 !isempty(configured) && return configured
 return joinpath(state_directory(), "trajectory_ppo.jls")
end

function checkpoint_payload(policy::AiPolicy, optimizer_state, update_count::Integer; migration_source=nothing)
 return (
  version=CHECKPOINT_VERSION,
  protocol_version=Int(STATE_VERSION),
  header_words=STATE_HEADER_WORDS,
  header_features=HEADER_FEATURE_COUNT,
  entity_words=ENTITY_WORDS,
  candidate_words=CANDIDATE_WORDS,
  entity_features=ENTITY_FEATURE_COUNT,
  candidate_features=CANDIDATE_FEATURE_COUNT,
  max_candidates=MAX_CANDIDATES,
  catalog_version=CATALOG_VERSION,
  reward_version=REWARD_VERSION,
  policy_version=POLICY_VERSION,
  ppo_version=PPO_VERSION,
  algorithm=PPO_ALGORITHM,
  update_count=Int(update_count),
  migration_source=migration_source,
  model_state=Flux.state(policy),
  optimizer_state=optimizer_state,
 )
end

function save_policy_checkpoint!(
 path::AbstractString,
 policy::AiPolicy,
 optimizer_state,
 update_count::Integer;
 migration_source=nothing,
)::Nothing
 update_count >= 0 || throw(ArgumentError("checkpoint update count must not be negative"))
 directory = dirname(path)
 mkpath(directory)
 temporary = joinpath(directory, ".$(basename(path)).$(getpid()).$(time_ns()).tmp")
 try
  open(temporary, "w") do io
   serialize(io, checkpoint_payload(policy, optimizer_state, update_count; migration_source))
   flush(io)
  end
  mv(temporary, path; force=true)
 catch
  ispath(temporary) && rm(temporary; force=true)
  rethrow()
 end
 return nothing
end

_ppo_optimizer() = Flux.OptimiserChain(Flux.ClipNorm(1.0f0), Flux.Adam(1.0f-3))

function _optimizer_shapes_match(saved, fresh)::Bool
 typeof(saved) == typeof(fresh) || return false
 saved isa AbstractArray && return size(saved) == size(fresh)
 return all(
  index -> _optimizer_shapes_match(getfield(saved, index), getfield(fresh, index)),
  1:fieldcount(typeof(saved)),
 )
end

function _validate_checkpoint_payload(payload, fresh_optimizer_state)::Nothing
 payload isa NamedTuple || throw(ArgumentError("AI checkpoint has an invalid format"))
 required = (
  :version, :protocol_version, :header_words, :header_features, :entity_words, :entity_features, :candidate_words, :max_candidates,
  :candidate_features, :catalog_version, :reward_version, :policy_version, :ppo_version, :algorithm, :update_count,
  :model_state, :optimizer_state,
 )
 all(field -> hasproperty(payload, field), required) ||
  throw(ArgumentError("AI checkpoint is missing policy compatibility metadata; migrate older checkpoints explicitly"))
 payload.version == CHECKPOINT_VERSION || throw(ArgumentError("AI checkpoint version $(payload.version) is unsupported; migrate older checkpoints explicitly"))
 Int(payload.protocol_version) == Int(STATE_VERSION) || throw(ArgumentError("AI checkpoint protocol is incompatible"))
 Int(payload.header_words) == STATE_HEADER_WORDS || throw(ArgumentError("AI checkpoint header shape is incompatible"))
 Int(payload.header_features) == HEADER_FEATURE_COUNT || throw(ArgumentError("AI checkpoint header feature shape is incompatible"))
 Int(payload.entity_words) == ENTITY_WORDS || throw(ArgumentError("AI checkpoint entity shape is incompatible"))
 Int(payload.entity_features) == ENTITY_FEATURE_COUNT || throw(ArgumentError("AI checkpoint entity feature shape is incompatible"))
 Int(payload.candidate_words) == CANDIDATE_WORDS || throw(ArgumentError("AI checkpoint candidate shape is incompatible"))
 Int(payload.candidate_features) == CANDIDATE_FEATURE_COUNT ||
  throw(ArgumentError("AI checkpoint candidate feature shape is incompatible"))
 Int(payload.max_candidates) == MAX_CANDIDATES || throw(ArgumentError("AI checkpoint candidate cap is incompatible"))
 Int(payload.catalog_version) == CATALOG_VERSION ||
  throw(ArgumentError("AI checkpoint catalog version is incompatible"))
 Int(payload.reward_version) == REWARD_VERSION ||
  throw(ArgumentError("AI checkpoint reward version is incompatible"))
 Int(payload.policy_version) == POLICY_VERSION || throw(ArgumentError("AI checkpoint policy version is incompatible"))
 Int(payload.ppo_version) == PPO_VERSION || throw(ArgumentError("AI checkpoint PPO version is incompatible"))
 payload.algorithm == PPO_ALGORITHM || throw(ArgumentError("AI checkpoint algorithm is incompatible"))
 payload.update_count isa Integer && payload.update_count >= 0 ||
  throw(ArgumentError("AI checkpoint has an invalid update count"))
 _optimizer_shapes_match(payload.optimizer_state, fresh_optimizer_state) ||
  throw(ArgumentError("AI checkpoint optimizer state shape is incompatible"))
 return nothing
end

function load_policy_checkpoint!(path::AbstractString, policy::AiPolicy, fresh_optimizer_state)
 isfile(path) || return (update_count=0, optimizer_state=fresh_optimizer_state, loaded=false)
 restored = _restore_policy_checkpoint!(open(deserialize, path), policy, fresh_optimizer_state)
 return (; restored..., loaded=true)
end

function _restore_policy_checkpoint!(payload, policy::AiPolicy, fresh_optimizer_state)
 _validate_checkpoint_payload(payload, fresh_optimizer_state)
 try
  Flux.loadmodel!(policy, payload.model_state)
 catch error
  throw(ArgumentError("AI checkpoint model parameters are incompatible: $(sprint(showerror, error))"))
 end
 return (update_count=Int(payload.update_count), optimizer_state=payload.optimizer_state)
end

include("skirmish.jl")

function reset_policy_checkpoint!(
 path::AbstractString;
 league_path::AbstractString=joinpath(dirname(path), "league"),
)::Nothing
 ispath(path) && rm(path; force=true)
 isdir(league_path) && rm(league_path; recursive=true, force=true)
 return nothing
end

struct TrajectoryStep
 observation::StateObservation
 action::Int
 reward::Float32
 old_log_probability::Float32
 old_value::Float32
 terminal::Bool
 sequence::UInt32
end

struct TrajectoryFragment
 steps::Vector{TrajectoryStep}
 bootstrap_value::Float32
 terminal::Bool
end

struct Decision
 state::Vector{UInt32}
 observation::StateObservation
 action::Int
 log_probability::Float32
 value::Float32
 policy_generation::Int
 collectable::Bool
end

mutable struct ClientSession
 previous::Union{Nothing,Decision}
 fragment::Vector{TrajectoryStep}
 fragment_generation::Union{Nothing,Int}
 last_sequence::Union{Nothing,UInt32}
 player::Union{Nothing,UInt32}
 trainable::Bool
 frozen_policy::Union{Nothing,AiPolicy}
 finalized::Bool
 decisions::Int
 submitted_steps::Int
 workspace::InferenceWorkspace
end

ClientSession() = ClientSession(
 nothing, TrajectoryStep[], nothing, nothing, nothing, true, nothing, false, 0, 0, InferenceWorkspace(),
)

struct PpoWorkerFailure
 error
 backtrace
end

const GpuPpoJobs = Channel{Tuple{Vector{TrajectoryFragment},Int}}

mutable struct OnlineTrainer{O,R<:AbstractRNG,D,P<:AiPolicy,G}
 policy::P                  # Published CPU policy; never trained in place.
 device_policy::G           # Worker-owned GPU policy, or nothing for CPU.
 optimizer_state::O         # Lives on the training device.
 lock::ReentrantLock
 checkpoint_lock::ReentrantLock
 mode::Symbol
 read_only::Bool
 eval_training_mixture::Bool
 training_temperature::Union{Nothing,Float32}
 training_device::D
 training_backend::Symbol
 gamma::Float32
 gae_lambda::Float32
 clip_epsilon::Float32
 value_coefficient::Float32
 entropy_coefficient::Float32
 update_count::Int
 policy_generation::Int
 checkpoint_path::String
 batch_size::Int
 rollout_fragment::Int
 ppo_epochs::Int
 checkpoint_every::Int
 pending_fragments::Vector{TrajectoryFragment}
 worker_task::Union{Nothing,Task}
 gpu_jobs::Union{Nothing,GpuPpoJobs}
 gpu_update_done::Union{Nothing,Base.Event}
 worker_failure::Union{Nothing,PpoWorkerFailure}
 last_update_loss::Union{Nothing,Float32}
 rng::R
 train_player::UInt32
 league_snapshot_every::Int
 league_max_snapshots::Int
 league_path::String
 league_snapshot_override::Union{Nothing,String}
 league_snapshots::Vector{String}
end

is_training(trainer::OnlineTrainer)::Bool =
 !trainer.read_only && trainer.mode in (MODE_TRAIN, MODE_RESET_TRAIN, MODE_LEAGUE)
is_league(trainer::OnlineTrainer)::Bool =
 trainer.mode in (MODE_LEAGUE, MODE_LEAGUE_EVALUATE)
is_league_evaluation(trainer::OnlineTrainer)::Bool =
 trainer.mode == MODE_LEAGUE_EVALUATE

function _train_player_from_environment()::UInt32
 raw = get(ENV, "WAR1GUS_AI_TRAIN_PLAYER", "0")
 parsed = tryparse(Int, raw)
 !isnothing(parsed) && 0 <= parsed <= typemax(UInt32) ||
  throw(ArgumentError("WAR1GUS_AI_TRAIN_PLAYER must be a nonnegative UInt32 player index"))
 return UInt32(parsed)
end

function league_directory_from_environment(checkpoint_path::AbstractString)::String
 configured = strip(get(ENV, "WAR1GUS_AI_LEAGUE_DIR", ""))
 return isempty(configured) ? joinpath(dirname(checkpoint_path), "league") : configured
end

function league_snapshot_from_environment()::Union{Nothing,String}
 configured = strip(get(ENV, "WAR1GUS_AI_SNAPSHOT", ""))
 return isempty(configured) ? nothing : configured
end

league_directory(trainer::OnlineTrainer) = trainer.league_path

function _refresh_league_snapshots!(trainer::OnlineTrainer)::Nothing
 directory = league_directory(trainer)
 if !isdir(directory)
  trainer.league_snapshots = String[]
  return nothing
 end
 trainer.league_snapshots = sort(
  [joinpath(directory, name) for name in readdir(directory) if startswith(name, "snapshot-") && endswith(name, ".jls") && isfile(joinpath(directory, name))],
 )
 return nothing
end

function _league_snapshot_paths(directory::AbstractString)::Vector{String}
 !isdir(directory) && return String[]
 return sort(
  [joinpath(directory, name) for name in readdir(directory) if startswith(name, "snapshot-") && endswith(name, ".jls") && isfile(joinpath(directory, name))],
 )
end

function _write_league_snapshot!(
 trainer::OnlineTrainer,
 policy::AiPolicy,
 optimizer_state,
 update_count::Int,
)::String
 is_training(trainer) || throw(ArgumentError("read-only or evaluation trainers cannot save league snapshots"))
 directory = league_directory(trainer)
 mkpath(directory)
 path = joinpath(directory, "snapshot-$(lpad(update_count, 10, '0')).jls")
 pinned = trainer.league_snapshot_override
 if !isnothing(pinned) && isfile(path) && samefile(path, pinned)
  throw(ArgumentError("refusing to overwrite the pinned league opponent: $pinned"))
 end
 save_policy_checkpoint!(path, policy, optimizer_state, update_count)
 return path
end

function _publish_league_snapshot_locked!(
 trainer::OnlineTrainer,
 path::String,
)::Tuple{Vector{String},Int}
 snapshots = sort(unique([trainer.league_snapshots; path]))
 overflow = length(snapshots) - trainer.league_max_snapshots
 protected = trainer.league_snapshot_override
 removable = isnothing(protected) ? snapshots : filter(snapshot -> snapshot != protected, snapshots)
 stale = removable[1:min(max(overflow, 0), length(removable))]
 trainer.league_snapshots = filter(snapshot -> !(snapshot in stale), snapshots)
 return stale, length(trainer.league_snapshots)
end

function _remove_league_snapshots!(snapshots::Vector{String})::Nothing
 foreach(snapshot -> rm(snapshot; force=true), snapshots)
 return nothing
end

function _checkpoint_optimizer(trainer::OnlineTrainer)
 isnothing(trainer.device_policy) && return trainer.optimizer_state
 return Base.invokelatest(Flux.cpu_device(), trainer.optimizer_state)
end

function _save_league_snapshot_locked!(trainer::OnlineTrainer, initial_optimizer=nothing)::String
 _rethrow_worker_failure_locked!(trainer)
 _worker_busy_locked(trainer) && throw(ArgumentError("cannot snapshot a running PPO worker"))
 optimizer = isnothing(initial_optimizer) ? _checkpoint_optimizer(trainer) : initial_optimizer
 path = _write_league_snapshot!(trainer, trainer.policy, optimizer, trainer.update_count)
 stale, retained = _publish_league_snapshot_locked!(trainer, path)
 _remove_league_snapshots!(stale)
 log_event("league_snapshot"; update_count=trainer.update_count, path, retained)
 return path
end

function _load_frozen_policy(trainer::OnlineTrainer, path::AbstractString)::AiPolicy
 isfile(path) || throw(ArgumentError("frozen league snapshot does not exist: $path"))
 frozen = create_policy(seed=0xF00D)
 optimizer = _ppo_optimizer()
 fresh_optimizer_state = Flux.setup(optimizer, frozen)
 load_policy_checkpoint!(path, frozen, fresh_optimizer_state)
 return frozen
end

function _frozen_snapshot_path_locked!(trainer::OnlineTrainer)::String
 !isnothing(trainer.league_snapshot_override) && return trainer.league_snapshot_override::String
 if isempty(trainer.league_snapshots)
  is_training(trainer) ||
   throw(ArgumentError("league evaluation requires WAR1GUS_AI_SNAPSHOT or an existing league snapshot"))
  return _save_league_snapshot_locked!(trainer)
 end
 return rand(trainer.rng, trainer.league_snapshots)
end

function _assign_session_locked!(trainer::OnlineTrainer, session::ClientSession, player::UInt32)::Nothing
 if isnothing(session.player)
  session.player = player
  session.trainable = !is_league(trainer) || player == trainer.train_player
  if is_league(trainer) && !session.trainable
   path = _frozen_snapshot_path_locked!(trainer)
   session.frozen_policy = _load_frozen_policy(trainer, path)
   log_event("league_assignment"; player=Int(player), train_player=Int(trainer.train_player), trainable=false, snapshot=path)
  elseif is_league(trainer)
   log_event("league_assignment"; player=Int(player), train_player=Int(trainer.train_player), trainable=true, snapshot=nothing)
  end
 elseif session.player != player
  throw(ArgumentError("AI session player changed from $(session.player) to $player"))
 end
 return nothing
end

function _probe_training_device(backend::Symbol)
 try
  if backend == :cuda
   CUDA.functional() || return nothing, "CUDA is not functional"
   device = Flux.CUDADevice()
   device(Float32[0])
   CUDA.allowscalar(false)
   return device, nothing
  elseif backend == :oneapi
   @eval import oneAPI
   return Base.invokelatest() do
    oneAPI.functional() || return nothing, "oneAPI is not functional"
    device = Flux.oneAPIDevice()
    device(Float32[0])
    oneAPI.allowscalar(false)
    return device, nothing
   end
  end
  # A compiled app may have AMDGPU in its image without package sources on disk.
  @eval import AMDGPU
  return Base.invokelatest() do
   AMDGPU.functional() || return nothing, "AMDGPU is not functional"
   device = Flux.AMDGPUDevice()
   device(Float32[0])
   AMDGPU.allowscalar(false)
   return device, nothing
  end
 catch error
  return nothing, sprint(showerror, error)
 end
end

function _select_training_device(requested::Symbol, mode::Symbol, read_only::Bool)
 requested in (:auto, :cpu, :cuda, :amdgpu, :oneapi) ||
  throw(ArgumentError("training device must be auto, cpu, cuda, amdgpu, or oneapi: $requested"))
 if read_only || !(mode in (MODE_TRAIN, MODE_RESET_TRAIN, MODE_LEAGUE))
  return Flux.cpu_device(), :cpu, "training is disabled"
 end
 requested == :cpu && return Flux.cpu_device(), :cpu, nothing
 failures = String[]
 for backend in (requested == :auto ? (:cuda, :amdgpu) : (requested,))
  device, failure = _probe_training_device(backend)
  if !isnothing(device)
   return device, backend, isempty(failures) ? nothing : join(failures, "; ")
  end
  push!(failures, "$backend: $failure")
 end
 return Flux.cpu_device(), :cpu, join(failures, "; ")
end

function create_trainer(
 ;
 mode::Symbol=MODE_INFERENCE,
 profile::Union{Nothing,String}=mode == MODE_SKIRMISH ? "hard" : nothing,
 training_device::Symbol=mode == MODE_SKIRMISH ? :cpu : Symbol(lowercase(strip(get(ENV, "WAR1GUS_AI_TRAIN_DEVICE", "auto")))),
 checkpoint_path::AbstractString=mode == MODE_SKIRMISH ? _skirmish_checkpoint_path() : default_checkpoint_path(),
 seed::Integer=mode == MODE_SKIRMISH ? DEFAULT_RANDOM_SEED : training_seed_from_environment(),
 gamma::Real=0.9995f0,
 gae_lambda::Real=0.95f0,
 clip_epsilon::Real=0.2f0,
 value_coefficient::Real=0.5f0,
 entropy_coefficient::Real=0.01f0,
 batch_size::Integer=DEFAULT_BATCH_SIZE,
 rollout_fragment::Integer=DEFAULT_ROLLOUT_FRAGMENT,
 ppo_epochs::Integer=DEFAULT_PPO_EPOCHS,
 checkpoint_every::Integer=DEFAULT_CHECKPOINT_EVERY,
 train_player::UInt32=mode == MODE_SKIRMISH ? UInt32(0) : _train_player_from_environment(),
 league_snapshot_every::Integer=DEFAULT_LEAGUE_SNAPSHOT_EVERY,
 league_max_snapshots::Integer=DEFAULT_LEAGUE_MAX_SNAPSHOTS,
 read_only::Bool=read_only_from_environment(),
 training_temperature::Union{Nothing,Float32}=
 mode in (MODE_TRAIN, MODE_RESET_TRAIN, MODE_LEAGUE) && !read_only ?
 training_temperature_from_environment() : nothing,
 league_path::AbstractString=league_directory_from_environment(checkpoint_path),
 league_snapshot_override::Union{Nothing,AbstractString}=league_snapshot_from_environment(),
 policy::Union{Nothing,AiPolicy}=nothing,
)
 mode in (MODE_INFERENCE, MODE_SKIRMISH, MODE_TRAIN, MODE_RESET_TRAIN, MODE_LEAGUE, MODE_LEAGUE_EVALUATE) ||
  throw(ArgumentError("unknown AI mode: $mode"))
 (mode == MODE_SKIRMISH ? profile in SKIRMISH_PROFILES : isnothing(profile)) ||
  throw(ArgumentError("expected a skirmish profile only in skirmish mode"))
 batch_size > 0 || throw(ArgumentError("PPO batch size must be positive"))
 rollout_fragment > 0 || throw(ArgumentError("PPO rollout fragment length must be positive"))
 ppo_epochs > 0 || throw(ArgumentError("PPO epoch count must be positive"))
 checkpoint_every > 0 || throw(ArgumentError("checkpoint interval must be positive"))
 league_snapshot_every > 0 || throw(ArgumentError("league snapshot interval must be positive"))
 league_max_snapshots > 0 || throw(ArgumentError("league snapshot bound must be positive"))
 0.0 <= gamma <= 1.0 || throw(ArgumentError("GAE discount factor must be in [0, 1]"))
 0.0 <= gae_lambda <= 1.0 || throw(ArgumentError("GAE lambda must be in [0, 1]"))
 0.0 < clip_epsilon < 1.0 || throw(ArgumentError("PPO clipping epsilon must be in (0, 1)"))
 value_coefficient >= 0 || throw(ArgumentError("value coefficient must not be negative"))
 entropy_coefficient >= 0 || throw(ArgumentError("entropy coefficient must not be negative"))
 eval_training_mixture = mode == MODE_LEAGUE_EVALUATE &&
                         strip(get(ENV, "WAR1GUS_AI_EVAL_TRAINING_MIXTURE", "")) == "1"
 if !isnothing(training_temperature)
  isfinite(training_temperature) && training_temperature > 0.0f0 ||
   throw(ArgumentError("training temperature must be finite and positive"))
 end
 selected_temperature = mode in (MODE_TRAIN, MODE_RESET_TRAIN, MODE_LEAGUE) && !read_only ?
                        training_temperature : nothing

 selected_policy = if mode == MODE_SKIRMISH
  isnothing(policy) || throw(ArgumentError("use WAR1GUS_AI_CHECKPOINT to override the skirmish policy"))
  read_only = true
  _new_skirmish_policy()
 elseif isnothing(policy)
  create_policy(seed=seed)
 elseif Flux.get_device_type(policy) <: Flux.CPUDevice
  policy
 else
  Flux.cpu_device()(policy)
 end
 selected_path = String(checkpoint_path)
 selected_league_path = abspath(String(league_path))
 selected_override = isnothing(league_snapshot_override) ? nothing : abspath(String(league_snapshot_override))
 restored = if mode == MODE_SKIRMISH
  _restore_skirmish!(selected_policy, selected_path, profile)
 else
  fresh_optimizer_state = Flux.setup(_ppo_optimizer(), selected_policy)
  if mode == MODE_RESET_TRAIN && !read_only
   reset_policy_checkpoint!(selected_path; league_path=selected_league_path)
   (update_count=0, optimizer_state=fresh_optimizer_state)
  else
   load_policy_checkpoint!(selected_path, selected_policy, fresh_optimizer_state)
  end
 end
 selected_device, selected_backend, fallback = _select_training_device(training_device, mode, read_only)
 log_event(
  "training_device_selected";
  requested=String(training_device), selected=String(selected_backend),
  mode=String(mode), read_only, fallback,
 )
 device_policy, optimizer_state = if selected_backend == :cpu
  nothing, restored.optimizer_state
 else
  # The device probe may just have loaded the backend's Flux extension.
  Base.invokelatest(selected_device, (selected_policy, restored.optimizer_state))
 end
 trainer = OnlineTrainer(
  selected_policy, device_policy, optimizer_state, ReentrantLock(), ReentrantLock(), mode, read_only,
  eval_training_mixture,
  selected_temperature,
  selected_device, selected_backend, Float32(gamma), Float32(gae_lambda), Float32(clip_epsilon), Float32(value_coefficient),
  Float32(entropy_coefficient), restored.update_count, 0, selected_path, Int(batch_size),
  Int(rollout_fragment), Int(ppo_epochs), Int(checkpoint_every), TrajectoryFragment[],
  nothing, nothing, nothing, nothing, nothing, MersenneTwister(seed), train_player, Int(league_snapshot_every),
  Int(league_max_snapshots), selected_league_path, selected_override, String[],
 )
 if is_league(trainer)
  !isnothing(selected_override) && !isfile(selected_override) &&
   throw(ArgumentError("WAR1GUS_AI_SNAPSHOT does not name a file: $selected_override"))
  _refresh_league_snapshots!(trainer)
  !isnothing(selected_override) && _load_frozen_policy(trainer, selected_override)
  if isempty(trainer.league_snapshots) && isnothing(selected_override)
   is_training(trainer) ? _save_league_snapshot_locked!(trainer, restored.optimizer_state) :
   throw(ArgumentError("league evaluation requires WAR1GUS_AI_SNAPSHOT or an existing league snapshot"))
  end
  log_event(
   "league_configuration";
   mode=String(mode), seed=Int(seed),
   checkpoint=abspath(selected_path), checkpoint_loaded=restored.loaded,
   update_count=restored.update_count, training_temperature=selected_temperature,
   train_player=Int(train_player),
   directory=selected_league_path,
   snapshot_override=selected_override,
   read_only,
   action_selection=is_training(trainer) ?
                    (isnothing(selected_temperature) ? "training_mixture" : "training_temperature") :
                    (eval_training_mixture ? "training_mixture" : "greedy"),
   opponent_action_selection=is_training(trainer) || eval_training_mixture ? "training_mixture" : "greedy",
  )
 end
 log_event(
  "trainer_seed"; seed=Int(seed), mode=String(mode), train_player=Int(train_player), read_only,
  training_policy=is_training(trainer) ?
                  (isnothing(selected_temperature) ? "training_mixture" : "training_temperature") :
                  (eval_training_mixture ? "training_mixture" : "greedy"),
  training_temperature=selected_temperature,
 )
 return trainer
end

function _rethrow_worker_failure_locked!(trainer::OnlineTrainer)::Nothing
 failure = trainer.worker_failure
 isnothing(failure) && return nothing
 throw((failure::PpoWorkerFailure).error)
end

function save_checkpoint!(trainer::OnlineTrainer)::Nothing
 is_training(trainer) || return nothing
 while true
  worker = lock(trainer.checkpoint_lock) do
   snapshot = lock(trainer.lock) do
    _rethrow_worker_failure_locked!(trainer)
    # A GPU worker mutates Adam in place. Wait outside both locks so it can
    # publish and write its own checkpoint, then capture one complete generation.
    isnothing(trainer.gpu_update_done) || return trainer.gpu_update_done
    return trainer.policy, _checkpoint_optimizer(trainer), trainer.update_count
   end
   snapshot isa Base.Event && return snapshot
   policy, optimizer_state, update_count = snapshot
   save_policy_checkpoint!(trainer.checkpoint_path, policy, optimizer_state, update_count)
   log_event("checkpoint_saved"; checkpoint=abspath(trainer.checkpoint_path), update_count)
   return nothing
  end
  isnothing(worker) && return nothing
  wait(worker)
 end
end

function _fragment_gae!(targets, advantages, trainer::OnlineTrainer, fragment::TrajectoryFragment)
 advantage = 0.0f0
 next_value = fragment.bootstrap_value
 discount = trainer.gamma * trainer.gae_lambda
 for index in reverse(eachindex(fragment.steps))
  step = fragment.steps[index]
  continuation = step.terminal ? 0.0f0 : 1.0f0
  delta = step.reward + trainer.gamma * continuation * next_value - step.old_value
  advantage = delta + discount * continuation * advantage
  advantages[index] = advantage
  targets[index] = step.old_value + advantage
  next_value = step.old_value
 end
 return targets, advantages
end

function _fragment_gae(trainer::OnlineTrainer, fragment::TrajectoryFragment)
 targets = Vector{Float32}(undef, length(fragment.steps))
 return _fragment_gae!(targets, similar(targets), trainer, fragment)
end

"""Compute GAE targets for complete terminal or bootstrapped trajectory fragments."""
function trajectory_targets_and_advantages(trainer::OnlineTrainer, fragments::Vector{TrajectoryFragment})
 count = _pending_step_count(fragments)
 steps = Vector{TrajectoryStep}(undef, count)
 targets = Vector{Float32}(undef, count)
 advantages = similar(targets)
 count == 0 && return steps, targets, advantages
 offset = 0
 for fragment in fragments
  rows = offset+1:offset+length(fragment.steps)
  copyto!(steps, offset+1, fragment.steps, 1, length(rows))
  @views _fragment_gae!(targets[rows], advantages[rows], trainer, fragment)
  offset += length(rows)
 end
 center = mean(advantages)
 scale = std(advantages; corrected=false, mean=center)
 verbose = verbose_logging_enabled()
 normalized_advantages = verbose ? similar(advantages) : advantages
 if scale > eps(Float32)
  @. normalized_advantages = (advantages - center) / scale
 else
  @. normalized_advantages = advantages - center
 end
 if verbose
  flat_index = 0
  for (fragment_index, fragment) in enumerate(fragments)
   for (step_index, step) in enumerate(fragment.steps)
    flat_index += 1
    log_event(
     "credit_assignment";
     player=Int(step.observation.header[2]),
     game_cycle=Int(step.observation.header[4]),
     sequence=step.sequence,
     decision_sequence=step.sequence - one(UInt32),
     policy_generation=trainer.policy_generation,
     candidate_kind=candidate_name(candidate_kind(step.observation.candidates[step.action+1])),
     action=step.action,
     reward=step.reward,
     old_value=step.old_value,
     raw_gae=advantages[flat_index],
     normalized_gae=normalized_advantages[flat_index],
     terminal=step.terminal,
     fragment_index,
     step_index,
     fragment_length=length(fragment.steps),
     bootstrap_value=fragment.bootstrap_value,
    )
   end
  end
 end
 return steps, targets, normalized_advantages
end

include("training.jl")
include("offline.jl")

function _pending_step_count(fragments::Vector{TrajectoryFragment})::Int
 return sum(length(fragment.steps) for fragment in fragments; init=0)
end

_pending_step_count(trainer::OnlineTrainer)::Int = _pending_step_count(trainer.pending_fragments)

function _train_ppo_batch!(
 trainer::OnlineTrainer,
 policy::AiPolicy,
 optimizer_state,
 fragments::Vector{TrajectoryFragment},
 scratch,
)::Tuple{Float32,Int}
 steps, targets, advantages = trajectory_targets_and_advantages(trainer, fragments)
 isempty(steps) && throw(ArgumentError("PPO update has no trajectory steps"))
 packed = _pack_ppo_batch(steps, targets, advantages)
 if isnothing(scratch)
  return _train_ppo_epochs!(trainer, policy, optimizer_state, packed), length(steps)
 end
 loss = GPUArrays.@cached scratch.batch begin
  batch = _ppo_batch_on_device(packed, trainer.training_device)
  _train_ppo_epochs!(trainer, policy, optimizer_state, batch, scratch.epoch)
 end
 return loss, length(steps)
end

function _train_ppo_epochs!(trainer::OnlineTrainer, policy::AiPolicy, optimizer_state, batch::AbstractPpoBatch, cache=nothing)
 loss = 0.0f0
 for _ in 1:trainer.ppo_epochs
  if isnothing(cache)
   loss = _train_ppo_epoch!(trainer, policy, optimizer_state, batch)
  else
   loss = GPUArrays.@cached cache _train_ppo_epoch!(trainer, policy, optimizer_state, batch)
  end
 end
 return loss
end

function _train_ppo_epoch!(trainer, policy, optimizer_state, batch)
 result = Flux.withgradient(policy) do trained_policy
  _ppo_loss(
   trained_policy, batch, trainer.clip_epsilon,
   trainer.value_coefficient, trainer.entropy_coefficient, trainer.training_temperature,
  )
 end
 loss = Float32(result.val)
 isfinite(loss) || throw(ArgumentError("PPO update produced a non-finite loss"))
 # Adam updates existing buffers in place. Only the scalar loss escapes the cache.
 if batch isa DevicePpoBatch
  _gpu_ppo_update!(optimizer_state, policy, result.grad[1])
 else
  Flux.update!(optimizer_state, policy, result.grad[1])
 end
 return loss
end

function _record_worker_failure!(trainer::OnlineTrainer, error, backtrace)::Nothing
 lock(trainer.lock) do
  trainer.worker_failure = PpoWorkerFailure(error, backtrace)
 end
 log_event("ppo_update_failed"; error=sprint(showerror, error))
 return nothing
end

function _run_ppo_update_worker!(
 trainer::OnlineTrainer,
 policy::AiPolicy,
 optimizer_state,
 fragments::Vector{TrajectoryFragment},
 dispatched_generation::Int,
 scratch=nothing,
)::Nothing
 started_at = time_ns()
 try
  loss, step_count = _train_ppo_batch!(trainer, policy, optimizer_state, fragments, scratch)
  published = isnothing(trainer.device_policy) ? policy : Flux.cpu_device()(policy)
  isnothing(scratch) || _trim_ppo_scratch!(scratch)
  update_count, checkpoint_due, league_snapshot_due = lock(trainer.lock) do
   trainer.policy_generation == dispatched_generation ||
    throw(ArgumentError("PPO worker published against an unexpected policy generation"))
   trainer.policy = published
   isnothing(trainer.device_policy) && (trainer.optimizer_state = optimizer_state)
   trainer.update_count += 1
   trainer.policy_generation += 1
   trainer.last_update_loss = loss
   return (
    trainer.update_count,
    trainer.update_count % trainer.checkpoint_every == 0,
    is_league(trainer) && trainer.update_count % trainer.league_snapshot_every == 0,
   )
  end

  saved_optimizer = checkpoint_due || league_snapshot_due ? _checkpoint_optimizer(trainer) : nothing
  if checkpoint_due
   lock(trainer.checkpoint_lock) do
    save_policy_checkpoint!(trainer.checkpoint_path, published, saved_optimizer, update_count)
   end
  end
  snapshot_path = nothing
  if league_snapshot_due
   snapshot_path = _write_league_snapshot!(trainer, published, saved_optimizer, update_count)
   stale, retained = lock(trainer.lock) do
    return _publish_league_snapshot_locked!(trainer, snapshot_path)
   end
   _remove_league_snapshots!(stale)
   log_event("league_snapshot"; update_count, path=snapshot_path, retained)
  end

  duration_ms = (time_ns() - started_at) / 1_000_000
  log_event(
   "ppo_update";
   update_count,
   policy_generation=dispatched_generation + 1,
   fragments=length(fragments),
   steps=step_count,
   epochs=trainer.ppo_epochs,
   training_backend=String(trainer.training_backend),
   training_policy=isnothing(trainer.training_temperature) ? "training_mixture" : "training_temperature",
   training_temperature=trainer.training_temperature,
   loss,
   duration_ms,
   checkpoint_due,
   league_snapshot=snapshot_path,
   gamma=trainer.gamma,
   gae_lambda=trainer.gae_lambda,
   clip_epsilon=trainer.clip_epsilon,
  )
 catch error
  _record_worker_failure!(trainer, error, catch_backtrace())
 end
 return nothing
end

# CPU tasks end with their update. GPU tasks retain task-local queues and
# compiled oneMKL kernels across updates, so wait only for the current batch.
function _update_completion_locked(trainer::OnlineTrainer)
 !isnothing(trainer.device_policy) && return trainer.gpu_update_done
 task = trainer.worker_task
 return isnothing(task) || istaskdone(task) ? nothing : task
end

_worker_busy_locked(trainer::OnlineTrainer) = !isnothing(_update_completion_locked(trainer))

function _gpu_worker_loop!(trainer::OnlineTrainer, jobs::GpuPpoJobs)::Nothing
 scratch = GpuPpoScratch()
 try
  for (fragments, generation) in jobs
   try
    _run_ppo_update_worker!(trainer, trainer.device_policy, trainer.optimizer_state, fragments, generation, scratch)
   finally
    lock(trainer.lock) do
     notify(trainer.gpu_update_done::Base.Event)
     trainer.gpu_update_done = nothing
    end
   end
   isnothing(trainer.worker_failure) || break
  end
 finally
  _release_ppo_scratch!(scratch)
 end
 return nothing
end

function _stop_gpu_worker!(trainer::OnlineTrainer)::Nothing
 task = lock(trainer.lock) do
  isnothing(trainer.gpu_jobs) && return nothing
  close(trainer.gpu_jobs)
  trainer.gpu_jobs = nothing
  worker = trainer.worker_task
  trainer.worker_task = nothing
  return worker
 end
 isnothing(task) || wait(task)
 return nothing
end

function _schedule_pending_update_locked!(trainer::OnlineTrainer; force::Bool=false)::Bool
 is_training(trainer) || return false
 _rethrow_worker_failure_locked!(trainer)
 _worker_busy_locked(trainer) && return false
 isempty(trainer.pending_fragments) && return false
 !force && _pending_step_count(trainer) < trainer.batch_size && return false

 fragments = trainer.pending_fragments
 trainer.pending_fragments = TrajectoryFragment[]
 dispatched_generation = trainer.policy_generation
 log_event(
  "ppo_update_scheduled";
  update_count=trainer.update_count + 1,
  policy_generation=dispatched_generation,
  fragments=length(fragments),
  steps=_pending_step_count(fragments),
  forced=force,
 )
 # Spawned tasks inherit the caller's world, which may predate the lazy GPU import.
 if isnothing(trainer.device_policy)
  policy, optimizer_state = deepcopy((trainer.policy, trainer.optimizer_state))
  trainer.worker_task = Threads.@spawn Base.invokelatest(
   _run_ppo_update_worker!, trainer, policy, optimizer_state, fragments, dispatched_generation,
  )
 else
  if isnothing(trainer.gpu_jobs)
   # One slot lets dispatch return under trainer.lock without waiting for the worker.
   jobs = GpuPpoJobs(1)
   trainer.gpu_jobs = jobs
   trainer.worker_task = Threads.@spawn Base.invokelatest(_gpu_worker_loop!, trainer, jobs)
  end
  trainer.gpu_update_done = Base.Event()
  put!(trainer.gpu_jobs, (fragments, dispatched_generation))
 end
 return true
end

function _discard_stale_fragment_locked!(trainer::OnlineTrainer, session::ClientSession)::Nothing
 if !isnothing(session.fragment_generation) &&
    session.fragment_generation != trainer.policy_generation
  empty!(session.fragment)
  session.fragment_generation = nothing
 end
 return nothing
end

function _submit_fragment_locked!(
 trainer::OnlineTrainer,
 session::ClientSession,
 bootstrap_value::Float32,
 terminal::Bool,
)::Nothing
 _discard_stale_fragment_locked!(trainer, session)
 isempty(session.fragment) && return nothing
 session.fragment_generation == trainer.policy_generation ||
  throw(ArgumentError("trajectory fragment crossed a PPO policy generation"))
 push!(trainer.pending_fragments, TrajectoryFragment(copy(session.fragment), bootstrap_value, terminal))
 session.submitted_steps += length(session.fragment)
 empty!(session.fragment)
 session.fragment_generation = nothing
 _schedule_pending_update_locked!(trainer)
 return nothing
end

function _log_training_step(
 decision::Decision,
 reward::Int32,
 sequence::UInt32,
 next_state::Union{Nothing,Vector{UInt32}},
 terminal::Bool,
)::Nothing
 verbose_logging_enabled() || return nothing
 log_event(
  "training_sample";
  session_id=Int(player_of(decision.state)),
  sequence,
  decision_sequence=sequence - one(UInt32),
  state=decision.state,
  action=decision.action,
  candidate_kind=candidate_name(candidate_kind(decision.observation.candidates[decision.action+1])),
  old_value=decision.value,
  policy_generation=decision.policy_generation,
  reward,
  next_state,
  terminal,
 )
 return nothing
end

function _log_reward_decomposition(
 state::AbstractVector{<:Integer},
 sequence::UInt32,
 reward::Int32,
 terminal::Bool,
)::Nothing
 verbose_logging_enabled() || return nothing
 components = reward_components(state)
 log_event(
  "reward_decomposition";
  session_id=Int(player_of(state)),
  sequence,
  reward,
  enemy_progress=components.enemy_progress,
  own_loss=components.own_loss,
  time=components.time,
  terminal_component=components.terminal_component,
  terminal,
 )
 return nothing
end

function _training_session(trainer::OnlineTrainer, session::ClientSession)::Bool
 return is_training(trainer) && session.trainable
end

"""Credit the prior decision, append a trajectory step, then select the current candidate."""
function process_step!(
 trainer::OnlineTrainer,
 session::ClientSession,
 sequence::UInt32,
 reward::Int32,
 state::Vector{UInt32};
 validated_state::Bool=false,
)::Int
 observation = parse_state(state; validated=validated_state)
 lock(trainer.lock) do
  _rethrow_worker_failure_locked!(trainer)
  session.finalized && throw(ArgumentError("AI session for player $(session.player) is already finalized"))
  _assign_session_locked!(trainer, session, player_of(state))
  if !isnothing(session.last_sequence)
   if sequence == session.last_sequence
    return (session.previous::Decision).action
   end
   sequence == session.last_sequence + one(UInt32) ||
    throw(ArgumentError("out-of-order AI step sequence $sequence"))
  end

  previous = session.previous
  training = _training_session(trainer, session)
  scores, value = if session.trainable
   _inference_forward!(session.workspace, trainer.policy, observation)
  else
   _inference_forward!(session.workspace, session.frozen_policy::AiPolicy, observation)
  end
  if !isnothing(previous)
   if training && previous.collectable &&
      previous.policy_generation == trainer.policy_generation &&
      !_worker_busy_locked(trainer)
    _discard_stale_fragment_locked!(trainer, session)
    push!(
     session.fragment,
     TrajectoryStep(
      previous.observation, previous.action, Float32(reward),
      previous.log_probability, previous.value, false, sequence,
     ),
    )
    session.fragment_generation = trainer.policy_generation
    if length(session.fragment) >= trainer.rollout_fragment
     _submit_fragment_locked!(trainer, session, Float32(value), false)
    end
    _log_training_step(previous, reward, sequence, state, false)
   elseif training
    _discard_stale_fragment_locked!(trainer, session)
   end
   _log_reward_decomposition(state, sequence, reward, false)
  end

  if is_training(trainer) || trainer.eval_training_mixture
   temperature = training ? trainer.training_temperature : nothing
   log_probabilities = _session_log_probabilities!(session.workspace, scores, observation.candidates, temperature)
   action = _sample_from_log_probabilities(log_probabilities, trainer.rng)
   log_probability = log_probabilities[action+1]
  else
   action = argmax(scores) - 1
   log_probability = 0.0f0
  end
  collectable = training && !_worker_busy_locked(trainer)
  if verbose_logging_enabled()
   log_event(
    "decision_scores";
    player=session.player, sequence, trainable=session.trainable,
    policy_generation=trainer.policy_generation, collectable,
    action_selection=training && !isnothing(trainer.training_temperature) ?
                     "training_temperature" :
                     (is_training(trainer) || trainer.eval_training_mixture ? "training_mixture" : "greedy"),
    training_temperature=training ? trainer.training_temperature : nothing,
    selected=action, scores,
    kinds=[candidate_kind(candidate) for candidate in observation.candidates],
    preferred=[candidate.words[7] for candidate in observation.candidates],
    bootstrap=[candidate_bootstrap_score(candidate) for candidate in observation.candidates],
   )
  end
  session.previous = Decision(
   state, observation, action, Float32(log_probability), Float32(value),
   trainer.policy_generation, collectable,
  )
  session.last_sequence = sequence
  session.decisions += 1
  return action
 end
end

"""Attach terminal reward to the last live candidate, submit its fragment, and finalize once."""
function process_terminal!(
 trainer::OnlineTrainer,
 session::ClientSession,
 sequence::UInt32,
 reward::Int32,
 state::Vector{UInt32};
 validated_state::Bool=false,
)::Bool
 validated_state || validate_state(state; terminal=true)
 lock(trainer.lock) do
  _rethrow_worker_failure_locked!(trainer)
  session.finalized && return false
  _assign_session_locked!(trainer, session, player_of(state))
  if !isnothing(session.last_sequence)
   sequence == session.last_sequence + one(UInt32) ||
    throw(ArgumentError("out-of-order AI terminal sequence $sequence"))
  end
  previous = session.previous
  training = _training_session(trainer, session)
  terminal_collected = !isnothing(previous) && training && previous.collectable &&
                       previous.policy_generation == trainer.policy_generation &&
                       !_worker_busy_locked(trainer)
  if terminal_collected
   _discard_stale_fragment_locked!(trainer, session)
   push!(
    session.fragment,
    TrajectoryStep(
     previous.observation, previous.action, Float32(reward),
     previous.log_probability, previous.value, true, sequence,
    ),
   )
   session.fragment_generation = trainer.policy_generation
   _submit_fragment_locked!(trainer, session, 0.0f0, true)
   _log_training_step(previous, reward, sequence, nothing, true)
  elseif training
   empty!(session.fragment)
   session.fragment_generation = nothing
  end
  _log_reward_decomposition(state, sequence, reward, true)
  session.previous = nothing
  session.last_sequence = nothing
  session.finalized = true
  log_event(
   "episode_finalized"; player=Int(player_of(state)), sequence, reward, game_cycle=Int(state[4]),
   decisions=session.decisions, trained=session.submitted_steps > 0,
   collected_steps=session.submitted_steps, terminal_collected,
   discarded_steps=training ? session.decisions - session.submitted_steps : 0,
  )
  return true
 end
end

"""Force a partial update when needed, then wait until the PPO worker is fully idle."""
function flush_trajectories!(trainer::OnlineTrainer)::Union{Nothing,Float32}
 is_training(trainer) || return nothing
 loss = nothing
 while true
  completion = lock(trainer.lock) do
   _worker_busy_locked(trainer) || _schedule_pending_update_locked!(trainer; force=true)
   return _update_completion_locked(trainer)
  end
  isnothing(completion) && return loss
  wait(completion)
  loss = lock(trainer.lock) do
   _rethrow_worker_failure_locked!(trainer)
   return trainer.last_update_loss
  end
 end
end

function _warmup_state(; terminal::Bool=false)::Vector{UInt32}
 header = UInt32[
  STATE_VERSION, 0, 0, 300, 500, 500, 20, 4, 128, 128, 1, terminal ? 0 : 2,
  1_000, 1_000, 500, 500, 0, 0, 0, 0, 0, 0,
 ]
 entity = UInt32[1, 0x1234, 1, 1, 20, 20, 60, 60, 400, 0, 0, 0, 1, 4, 1, 0x80000001, 1, 20, 21]
 wait = UInt32[0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]
 gather = UInt32[1, 1, 0, 0, 20, 20, 1, 0, 5, 10, 1, 100, 0]
 return terminal ? vcat(header, entity) : vcat(header, entity, wait, gather)
end

"""Compile the trajectory PPO gradient path on a disposable trainer before accepting training clients."""
function warmup_training_runtime!()::Nothing
 trainer = create_trainer(
  mode=MODE_TRAIN,
  checkpoint_path=tempname(),
  batch_size=2,
  rollout_fragment=2,
  ppo_epochs=1,
  checkpoint_every=typemax(Int),
 )
 try
  state = _warmup_state()
  session = ClientSession()
  process_step!(trainer, session, UInt32(0), Int32(0), state)
  process_step!(trainer, session, UInt32(1), Int32(1), state)
  process_terminal!(trainer, session, UInt32(2), Int32(1), _warmup_state(terminal=true))
  flush_trajectories!(trainer)
 finally
  _stop_gpu_worker!(trainer)
 end
 return nothing
end

const DEFAULT_POLICY = create_policy(seed=DEFAULT_RANDOM_SEED)
select_action(state::AbstractVector{<:Integer}) = select_action(DEFAULT_POLICY, state)
