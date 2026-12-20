# These entry points are explicit offline tools, never called by gameplay inference.
function _migrate_checkpoint_payload!(
 source::AbstractString, destination::AbstractString, payload, source_version::Int;
 seed::Integer=DEFAULT_RANDOM_SEED,
)
 payload isa NamedTuple || throw(ArgumentError("legacy checkpoint must be a named tuple"))
 numbers = (:version, :protocol_version, :header_words, :entity_words, :candidate_words,
  :max_candidates, :catalog_version, :reward_version, :policy_version, :ppo_version, :update_count)
 source_version >= 5 && (numbers = (numbers..., :candidate_features))
 source_version >= 6 && (numbers = (numbers..., :entity_features))
 all(key -> hasproperty(payload, key) && getproperty(payload, key) isa Integer &&
            !(getproperty(payload, key) isa Bool), numbers) &&
  all(key -> hasproperty(payload, key), (:algorithm, :model_state, :optimizer_state)) ||
  throw(ArgumentError("incomplete or invalid v$source_version checkpoint metadata"))
 compatible = if source_version == 4
  payload.protocol_version == 3 && payload.entity_words == 14 && payload.candidate_words == 12 &&
   payload.catalog_version in 4:9 && payload.reward_version in (3, 4) && payload.policy_version == 3
 elseif source_version == 5
  payload.protocol_version == 3 && payload.entity_words == 14 && payload.candidate_words == 12 &&
   payload.candidate_features == 90 && payload.catalog_version == 10 &&
   payload.reward_version == 4 && payload.policy_version == 4
 elseif source_version == 6
  payload.protocol_version == 4 && payload.entity_words == 19 && payload.entity_features == 52 &&
   payload.candidate_words == 12 && payload.candidate_features == 90 &&
   payload.catalog_version == 10 && payload.reward_version == 4 && payload.policy_version == 4
 else
  payload.protocol_version == 5 && payload.entity_words == 19 && payload.entity_features == 64 &&
   payload.candidate_words == 13 && payload.catalog_version == 10 && payload.reward_version == 4 &&
   ((source_version == 7 && payload.candidate_features == 115 && payload.policy_version == 5) ||
    (source_version == 8 && payload.candidate_features == 131 && payload.policy_version == 6) ||
    (source_version == 9 && payload.candidate_features == 135 && payload.policy_version == 7))
 end
 header_width = source_version >= 8 ? 38 : 22
 compatible && payload.version == source_version && payload.header_words == 22 &&
  (hasproperty(payload, :header_features) ? payload.header_features === header_width : source_version < 8) &&
  payload.max_candidates == MAX_CANDIDATES && payload.ppo_version == PPO_VERSION &&
  isequal(payload.algorithm, PPO_ALGORITHM) && 0 <= payload.update_count <= typemax(Int) ||
  throw(ArgumentError("source checkpoint is not a compatible v$source_version policy"))

 policy = create_policy(; seed)
 # Load into the actual source widths. Unchanged layers are shared with the destination.
 legacy_encoder(width) = Dense(zeros(Float32, EMBED_DIM, width), true, tanh)
 entity_encoder = source_version >= 7 ? policy.entity_encoder : legacy_encoder(source_version == 6 ? 52 : 14)
 candidate_width = source_version == 4 ? 12 : Int(payload.candidate_features)
 legacy = AiPolicy(legacy_encoder(header_width), entity_encoder, legacy_encoder(candidate_width),
  policy.score_head, policy.value_head)
 try
  Flux.loadmodel!(legacy, payload.model_state)
 catch error
  throw(ArgumentError("legacy model shape is incompatible: $(sprint(showerror, error))"))
 end
 if source_version != 4
  _optimizer_shapes_match(payload.optimizer_state, Flux.setup(_ppo_optimizer(), legacy)) ||
   throw(ArgumentError("legacy optimizer state shape is incompatible"))
 end

 policy.header_encoder.weight[:, 1:header_width] .= legacy.header_encoder.weight
 policy.header_encoder.weight[:, header_width+1:end] .= 0f0
 policy.header_encoder.bias .= legacy.header_encoder.bias
 policy.candidate_encoder.bias .= legacy.candidate_encoder.bias
 inference_parity = source_version >= 7
 if inference_parity
  policy.candidate_encoder.weight[:, 1:candidate_width] .= legacy.candidate_encoder.weight
  policy.candidate_encoder.weight[:, candidate_width+1:end] .= 0f0
  semantics = "v$source_version inputs preserved; appended features initialized to zero"
 else
  # v4-v6 used numeric IDs and references. Only v6 had the old goal ordinal
  # and coordinates; keep the coordinates, not the ordinal.
  retained = source_version == 6 ? 47 : 13
  @views policy.entity_encoder.weight[:, 1:retained] .= legacy.entity_encoder.weight[:, 2:retained+1]
  policy.entity_encoder.weight[:, retained+1:end] .= 0f0
  if source_version == 6
   @views policy.entity_encoder.weight[:, 49:51] .= legacy.entity_encoder.weight[:, 50:52]
  end
  policy.entity_encoder.bias .= legacy.entity_encoder.bias
  @views policy.candidate_encoder.weight[:, 1] .= legacy.candidate_encoder.weight[:, 1]
  @views policy.candidate_encoder.weight[:, 2:candidate_width-2] .= legacy.candidate_encoder.weight[:, 4:end]
  policy.candidate_encoder.weight[:, candidate_width-1:end] .= 0f0
  semantics = "legacy numeric entity slot and candidate actor/target references, changed goal ordinal discarded; semantic goal, verb-mask, strategy and tactical weights initialized to zero"
 end

 # Adam's moments index the old columns; a shape-compatible state is still wrong.
 optimizer = Flux.setup(_ppo_optimizer(), policy)
 previous = hasproperty(payload, :migration_source) ? payload.migration_source : nothing
 save_policy_checkpoint!(destination, policy, optimizer, payload.update_count;
  migration_source=(version=source_version, source=abspath(source),
   catalog_version=Int(payload.catalog_version), reward_version=Int(payload.reward_version),
   policy_version=Int(payload.policy_version), update_count=Int(payload.update_count),
   inference_parity=inference_parity, feature_semantics=semantics, previous_migration_source=previous))
 return (source_version=source_version, source_update_count=Int(payload.update_count),
  inference_parity=inference_parity, destination=destination)
end

function _migrate_checkpoint!(source::AbstractString, destination::AbstractString;
 source_version::Union{Nothing,Int}=nothing, seed::Integer=DEFAULT_RANDOM_SEED,
)
 isfile(source) || throw(ArgumentError("source checkpoint does not exist: $source"))
 ispath(destination) && throw(ArgumentError("migration output already exists: $destination"))
 payload = open(deserialize, source)
 payload isa NamedTuple && hasproperty(payload, :version) ||
  throw(ArgumentError("legacy checkpoint must include a version"))
 version = payload.version
 version isa Integer && version in 4:9 && (isnothing(source_version) || version == source_version) ||
  throw(ArgumentError("source checkpoint is not a compatible v$(isnothing(source_version) ? "4 through v9" : source_version) policy"))
 return _migrate_checkpoint_payload!(source, destination, payload, Int(version); seed)
end

migrate_checkpoint!(source::AbstractString, destination::AbstractString; seed::Integer=DEFAULT_RANDOM_SEED) =
 _migrate_checkpoint!(source, destination; seed)

migrate_v4_checkpoint!(source::AbstractString, destination::AbstractString; seed::Integer=DEFAULT_RANDOM_SEED) =
 _migrate_checkpoint!(source, destination; source_version=4, seed)

migrate_v5_checkpoint!(source::AbstractString, destination::AbstractString; seed::Integer=DEFAULT_RANDOM_SEED) =
 _migrate_checkpoint!(source, destination; source_version=5, seed)

migrate_v6_checkpoint!(source::AbstractString, destination::AbstractString; seed::Integer=DEFAULT_RANDOM_SEED) =
 _migrate_checkpoint!(source, destination; source_version=6, seed)

migrate_v7_checkpoint!(source::AbstractString, destination::AbstractString; seed::Integer=DEFAULT_RANDOM_SEED) =
 _migrate_checkpoint!(source, destination; source_version=7, seed)

# The coordinator's complete stdlib-only JSON parser also reads offline labels.
# Only top-level `state` and `selected` are authoritative; nested command
# metadata helps balance samples across every stage of the same command.
function _command_identity(value)
 if value isa AbstractDict
  return "{" * join((repr(key) * ":" * _command_identity(value[key])
                     for key in sort!(collect(keys(value)))), ",") * "}"
 elseif value isa AbstractVector
  return "[" * join((_command_identity(item) for item in value), ",") * "]"
 end
 output = IOBuffer()
 _json_value!(output, value)
 return String(take!(output))
end

# Group production by its product and spells by spell ID, but never by unit
# slot, map coordinate or target slot: those would make repeated roads and
# harvesting clicks look like distinct commands to the sampler.
function _command_product(verb::AbstractString, argument)
 key = if verb == "build-at" || verb in ("train", "upgrade-to")
  "type"
 elseif verb == "research"
  "type"
 elseif startswith(verb, "cast-")
  "spell"
 elseif verb == "unit-mode"
  "mode"
 else
  return ""
 end
 product = argument isa AbstractDict ? get(argument, key, nothing) : argument
 product isa AbstractString || return ""
 return _command_identity(product)
end

function _demonstration_words(raw, line_number::Int)
 raw isa AbstractVector ||
  throw(ArgumentError("demonstration line $line_number has no valid packed UInt32 state"))
 words = Vector{UInt32}(undef, length(raw))
 for i in eachindex(raw)
  word = raw[i]
  word isa Int && 0 <= word <= typemax(UInt32) ||
   throw(ArgumentError("demonstration line $line_number has no valid packed UInt32 state"))
  words[i] = UInt32(word)
 end
 return words
end

function _demonstration_record(line::AbstractString, line_number::Int)
 event = try
  parse_json_object(line)
 catch error
  throw(ArgumentError("invalid JSONL event on line $line_number: $(sprint(showerror, error))"))
 end
 get(event, "type", nothing) == "war1gus-ai.demonstration" || return nothing
 words = _demonstration_words(get(event, "state", nothing), line_number)
 selected = get(event, "selected", nothing)
 selected isa Integer && !(selected isa Bool) ||
  throw(ArgumentError("demonstration line $line_number has no selected integer index"))
 state = parse_state(words)
 0 <= selected < length(state.candidates) ||
  throw(ArgumentError("demonstration line $line_number selects outside its authoritative catalog"))
 command = get(event, "command", nothing)
 command === nothing || command isa AbstractDict ||
  throw(ArgumentError("demonstration line $line_number has an invalid command"))
 verb = command === nothing ? "" : get(command, "verb", "")
 verb isa AbstractString ||
  throw(ArgumentError("demonstration line $line_number has an invalid command verb"))
 argument = command === nothing ? nothing : get(command, "argument", nothing)
 identity = isempty(verb) ? "" : _command_product(verb, argument)
 stage = get(event, "stage", nothing)
 if !(stage isa AbstractString)
  candidates = state.candidates
  kind = length(candidates) > 1 ? candidate_kind(candidates[2]) :
         candidate_kind(candidates[selected+1])
  stage = 13 <= kind <= 17 ? ("actor", "action", "entity", "x", "y")[kind-12] :
          kind == 0 && selected == 0 ? "actor" : candidate_name(kind)
 end
 return (observation=state, selected=Int(selected), stage=String(stage),
  command_verb=String(verb), command_identity=identity)
end

const DemonstrationSources = Union{AbstractString,AbstractVector{<:AbstractString}}

include("replay.jl")

read_demonstrations(sources::DemonstrationSources; wait_stride::Int=1) =
 _read_demonstrations(sources, wait_stride, nothing)

function _read_demonstrations(sources, wait_stride, game_starts, holdout_from=1)
 wait_stride > 0 || throw(ArgumentError("wait_stride must be positive"))
 samples = NamedTuple{(:observation, :selected, :stage, :command_verb, :command_identity),
  Tuple{StateObservation,Int,String,String,String}}[]
 # Preserve input order and begin each game with its first proven Wait.
 # Keep all stages of productive commands, including coordinate selections.
 paths = sources isa AbstractString ? (sources,) : sources
 waits = Ref(0)
 for (source, path) in enumerate(paths)
  _foreach_demonstration(path) do sample, new_game
   if new_game
    waits[] = 0
    if !isnothing(game_starts) && source >= holdout_from
     push!(game_starts, length(samples) + 1)
    end
   end
   if sample.stage == "actor" && sample.selected == 0
    waits[] += 1
    iszero((waits[] - 1) % wait_stride) || return
   end
   push!(samples, sample)
  end
 end
 isempty(samples) && throw(ArgumentError("no demonstration sources"))
 return samples
end

_demo_inputs(batch) = (batch.headers, batch.entities, batch.candidates)

function _demonstration_batch(samples, indices, scales=nothing)
 steps = TrajectoryStep[TrajectoryStep(samples[index].observation, samples[index].selected,
  0.0f0, 0.0f0, 0.0f0, false, UInt32(0)) for index in indices]
 batch = _pack_ppo_batch(steps, Float32[], Float32[])
 if !isnothing(scales)
  for (matrix, scale) in zip(_demo_inputs(batch), scales)
   matrix .*= scale
  end
 end
 return batch
end

# A few units of supply or one occupied order can be tiny alongside one-hot
# fields. Reparameterize the three input projections during supervised Adam
# only. Never use the validation split to choose scales, or change the wire
# features used by the game, PPO and existing checkpoints.
function _demonstration_scales(training, batch_size)
 scales = map(n -> zeros(Float32, n), (HEADER_FEATURE_COUNT, ENTITY_FEATURE_COUNT, CANDIDATE_FEATURE_COUNT))
 for indices in Iterators.partition(eachindex(training), batch_size)
  batch = _demonstration_batch(training, indices)
  for (peak, matrix) in zip(scales, _demo_inputs(batch)), col in axes(matrix, 2), row in axes(matrix, 1)
   peak[row] = max(peak[row], abs(matrix[row, col]))
  end
 end
 for scale in scales, i in eachindex(scale)
  scale[i] = iszero(scale[i]) ? 1f0 : clamp(inv(scale[i]), 0.25f0, 128f0)
 end
 return scales
end

function _catalog_loss(scores, offsets, actions)
 return sum(Flux.NNlib.logsumexp(@view scores[offsets[i]:offsets[i+1]-1]) - scores[actions[i]]
            for i in eachindex(actions))
end

# The catalogs partition scores. Reuse NNlib's stable normalizer and its
# pullback, but scatter into a single gradient, not a full vector per label.
function ChainRulesCore.rrule(::typeof(_catalog_loss), scores::Vector{Float32}, offsets, actions)
 segments = map(eachindex(actions)) do i
  segment = @view scores[offsets[i]:offsets[i+1]-1]
  normalizer, back = ChainRulesCore.rrule(Flux.NNlib.logsumexp, segment)
  return normalizer - scores[actions[i]], back
 end
 function catalog_pullback(cotangent)
  delta = ChainRulesCore.unthunk(cotangent)
  none = ChainRulesCore.NoTangent()
  delta isa ChainRulesCore.AbstractZero && return (none, delta, none, none)
  gradient = similar(scores)
  for i in eachindex(actions)
   _, back = segments[i]
   contribution = ChainRulesCore.unthunk(back(delta)[2])
   copyto!(gradient, offsets[i], contribution, 1, length(contribution))
   gradient[actions[i]] -= delta
  end
  return (none, gradient, none, none)
 end
 return sum(first(segment) for segment in segments), catalog_pullback
end

function _supervised_loss(policy::AiPolicy, batch::PpoBatch)
 scores = _packed_forward(policy, batch; actor_only=true)
 return _catalog_loss(scores, batch.candidate_offsets, batch.actions) / Float32(length(batch.actions))
end

function _demonstration_metrics(policy, samples; batch_size::Int=32, scales=nothing)
 total_loss = 0.0
 correct = nonwait = correct_nonwait = 0
 for start in 1:batch_size:length(samples)
  indices = start:min(start + batch_size - 1, length(samples))
  batch = _demonstration_batch(samples, indices, scales)
  scores = _packed_forward(policy, batch; actor_only=true)
  for i in eachindex(batch.actions)
   segment = @view scores[batch.candidate_offsets[i]:batch.candidate_offsets[i+1]-1]
   total_loss += Float64(Flux.NNlib.logsumexp(segment) - scores[batch.actions[i]])
   hit = argmax(segment) + batch.candidate_offsets[i] - 1 == batch.actions[i]
   correct += hit
   # Most match labels are Wait. Report actual order choices and targets
   # separately so a policy that does nothing cannot look competent.
   if batch.actions[i] != batch.candidate_offsets[i]
    nonwait += 1
    correct_nonwait += hit
   end
  end
 end
 return (loss=total_loss / length(samples), accuracy=correct / length(samples),
         nonwait_count=nonwait, nonwait_accuracy=iszero(nonwait) ? nothing : correct_nonwait / nonwait)
end

# Full referenced entity type hashes distinguish rare actor capabilities without
# treating physical slots, entity ordinals, or target coordinates as strata.
const DemonstrationStratum = Tuple{String,String,String,Union{Nothing,UInt32}}

function _demonstration_actor_type(sample)::Union{Nothing,UInt32}
 sample.stage == "actor" && sample.selected == 0 && return nothing
 entities = sample.observation.entities
 candidates = sample.observation.candidates
 actor = candidate_actor(candidates[sample.selected+1])
 if 1 <= actor <= length(entities)
  return entities[actor].words[2]
 end
 # A downstream choice can omit its actor reference. Attribute it only when
 # every offered actor reference identifies the same entity.
 sole_actor = 0
 for candidate in candidates
  actor = candidate_actor(candidate)
  1 <= actor <= length(entities) || continue
  if sole_actor != 0 && sole_actor != actor
   return nothing
  end
  sole_actor = actor
 end
 return sole_actor == 0 ? nothing : entities[sole_actor].words[2]
end

function _demonstration_stratum(sample)::DemonstrationStratum
 if sample.stage == "actor" && sample.selected == 0
  return ("actor", "", "", nothing)
 end
 candidate = sample.observation.candidates[sample.selected+1]
 verb = isempty(sample.command_verb) ? string(candidate.words[8]) : sample.command_verb
 return (sample.stage, verb, sample.command_identity, _demonstration_actor_type(sample))
end

# Reserve one training row in every semantic stratum, including singleton
# capabilities, while assigning roughly the requested overall heldout share.
function _demonstration_partition(samples, rng::AbstractRNG, fraction::Float64)
 strata = Dict{DemonstrationStratum,Vector{Int}}()
 for index in randperm(rng, length(samples))
  push!(get!(() -> Int[], strata, _demonstration_stratum(samples[index])), index)
 end
 keys_sorted = sort!(collect(keys(strata)); by=key ->
  (key[1], key[2], key[3], isnothing(key[4]) ? -1 : Int(key[4])))
 capacity = sum(length(strata[key]) - 1 for key in keys_sorted)
 capacity > 0 || throw(ArgumentError("offline fit requires a repeated semantic stratum for heldout evaluation"))
 target = min(clamp(round(Int, length(samples) * fraction), 1, length(samples) - 1), capacity)
 quotas = Dict(key => min(length(strata[key]) - 1, floor(Int, length(strata[key]) * fraction))
               for key in keys_sorted)
 remaining = target - sum(values(quotas))
 available = [key for key in keys_sorted if quotas[key] < length(strata[key]) - 1]
 while remaining > 0
  key = rand(rng, available)
  quotas[key] += 1
  if quotas[key] == length(strata[key]) - 1
   deleteat!(available, findfirst(isequal(key), available))
  end
  remaining -= 1
 end
 validation_indices = Int[]
 training_indices = Int[]
 for key in keys_sorted
  rows = strata[key]
  heldout = quotas[key]
  append!(validation_indices, @view rows[1:heldout])
  append!(training_indices, @view rows[heldout+1:end])
 end
 shuffle!(rng, validation_indices)
 shuffle!(rng, training_indices)
 return samples[training_indices], samples[validation_indices]
end

# Split before balancing. A decision, its later target selections and nearly
# identical adjacent Wait frames must all stay on the same side of the split.
function _game_partition(samples, starts, rng, fraction)
 n = length(starts)
 n >= 2 || throw(ArgumentError("whole-game validation requires at least two games"))
 holdout = sort!(randperm(rng, n)[1:clamp(round(Int, n * fraction), 1, n-1)])
 training, validation = similar(samples, 0), similar(samples, 0)
 # Replays already seen by the starting checkpoint are training-only.
 start = 1
 for i in holdout
  append!(training, @view samples[start:starts[i]-1])
  start = i < n ? starts[i+1] : length(samples)+1
  append!(validation, @view samples[starts[i]:start-1])
 end
 append!(training, @view samples[start:end])
 return training, validation, holdout
end

# Balance stage exposure first. Productive choices retain verb, product and
# actor type strata regardless of the proportion of waits at the actor stage.
function _demonstration_sampler(samples)
 stages = Set{String}()
 actor_wait = Int[]
 groups = Dict{String,Dict{String,Dict{String,Dict{Union{Nothing,UInt32},Vector{Int}}}}}()
 for (index, sample) in enumerate(samples)
  push!(stages, sample.stage)
  if sample.stage == "actor" && sample.selected == 0
   push!(actor_wait, index)
   continue
  end
  stage, verb, product, actor_type = _demonstration_stratum(sample)
  commands = get!(() -> Dict{String,Dict{String,Dict{Union{Nothing,UInt32},Vector{Int}}}}(),
   groups, stage)
  products = get!(() -> Dict{String,Dict{Union{Nothing,UInt32},Vector{Int}}}(), commands, verb)
  types = get!(() -> Dict{Union{Nothing,UInt32},Vector{Int}}(), products, product)
  push!(get!(() -> Int[], types, actor_type), index)
 end
 stage_keys = sort!(collect(stages))
 verb_keys = Dict(stage => sort!(collect(keys(commands))) for (stage, commands) in groups)
 product_keys = Dict((stage, verb) => sort!(collect(keys(products)))
                     for (stage, commands) in groups for (verb, products) in commands)
 actor_type_keys = Dict((stage, verb, product) =>
  sort!(collect(keys(types)); by=actor_type -> isnothing(actor_type) ? -1 : Int(actor_type))
                        for (stage, commands) in groups for (verb, products) in commands for (product, types) in products)
 return (; groups, stage_keys, verb_keys, product_keys, actor_type_keys, actor_wait)
end

@inline function _sample_product_command(sampler, rng::AbstractRNG, stage::String)::Int
 verb = rand(rng, sampler.verb_keys[stage])
 product = rand(rng, sampler.product_keys[(stage, verb)])
 actor_type = rand(rng, sampler.actor_type_keys[(stage, verb, product)])
 return rand(rng, sampler.groups[stage][verb][product][actor_type])
end

function _sample_demonstrations(sampler, rng::AbstractRNG, count::Int, wait_share::Float64=0.5)::Vector{Int}
 sampled = Vector{Int}(undef, count)
 for index in eachindex(sampled)
  stage = rand(rng, sampler.stage_keys)
  sampled[index] = stage == "actor" && !isempty(sampler.actor_wait) &&
                   (!haskey(sampler.groups, "actor") ||
                    (wait_share == 0.5 ? rand(rng, Bool) : rand(rng) < wait_share)) ?
                   rand(rng, sampler.actor_wait) : _sample_product_command(sampler, rng, stage)
 end
 return sampled
end

function fit_demonstrations!(corpus::DemonstrationSources, source::AbstractString, destination::AbstractString;
 epochs::Int=3, batch_size::Int=32, seed::Integer=DEFAULT_RANDOM_SEED,
 learning_rate::Float32=1.0f-3, final_learning_rate::Float32=learning_rate,
 heldout_fraction::Float64=0.1, normalize_inputs::Bool=false, wait_stride::Int=1, wait_share::Float64=0.5,
 holdout_from::Union{Nothing,Int}=nothing, position_only::Bool=false, update_fraction::Float32=1f0)
 0f0 < update_fraction <= 1f0 || throw(ArgumentError("update fraction must be in (0, 1]"))
 position_only && update_fraction != 1f0 &&
  throw(ArgumentError("a partial update would restore masked position-only inputs"))
 epochs > 0 && batch_size > 0 && 0 < heldout_fraction < 1 && 0 <= wait_share <= 1 &&
  isfinite(learning_rate) && 0 < final_learning_rate <= learning_rate &&
  (epochs > 1 || final_learning_rate == learning_rate) || throw(ArgumentError("invalid offline fit options"))
 isfile(source) || throw(ArgumentError("explicit current-schema source checkpoint is required"))
 ispath(destination) && throw(ArgumentError("offline fit output already exists: $destination"))
 source_payload = open(deserialize, source)
 isnothing(holdout_from) || holdout_from > 0 || throw(ArgumentError("holdout_from must be a positive source index"))
 starts = isnothing(holdout_from) ? nothing : Int[]
 samples = _read_demonstrations(corpus, wait_stride, starts, holdout_from)
 length(samples) >= 2 || throw(ArgumentError("offline fit requires at least two demonstrations for heldout evaluation"))
 policy = create_policy(; seed)
 restored = _restore_policy_checkpoint!(source_payload, policy, Flux.setup(_ppo_optimizer(), policy))
 rng = MersenneTwister(seed)
 if !isnothing(starts)
  training, validation, heldout_games = _game_partition(samples, starts, rng, heldout_fraction)
 else
  training, validation = _demonstration_partition(samples, rng, heldout_fraction)
  heldout_games = nothing
 end
 sampler = _demonstration_sampler(training)
 before = _demonstration_metrics(policy, validation; batch_size)
 layers = (policy.header_encoder, policy.entity_encoder, policy.candidate_encoder)
 scales = normalize_inputs ? _demonstration_scales(training, batch_size) : nothing
 if normalize_inputs
  for (layer, scale) in zip(layers, scales)
   layer.weight ./= transpose(scale)
  end
 end
 if position_only
  # Seat, clock, total entity count (including neutral roads), lifetime
  # income/kills/razings and last reward can all predict the teacher's
  # opening without describing current tactical opportunities. Zero these
  # inputs during fitting, then fold the mask into the ordinary policy weights.
  if isnothing(scales)
   scales = map(layer -> ones(Float32, size(layer.weight, 2)), layers)
  end
  for column in (2, 4, 11, (15:22)...)
   scales[1][column] = 0f0
  end
 end
 optimizer = Flux.setup(Flux.Adam(learning_rate), policy)
 history = NamedTuple[]
 # Reduce the size of late updates without restarting Adam's moments.
 for (epoch, rate) in enumerate(range(learning_rate, final_learning_rate; length=epochs))
  if epoch > 1 && final_learning_rate != learning_rate
   Flux.adjust!(optimizer, rate)
  end
  sampled = _sample_demonstrations(sampler, rng, length(training), wait_share)
  for first_index in 1:batch_size:length(sampled)
   indices = @view sampled[first_index:min(first_index + batch_size - 1, length(sampled))]
   batch = _demonstration_batch(training, indices, scales)
   result = Flux.withgradient(policy) do p
    _supervised_loss(p, batch)
   end
   isfinite(result.val) || throw(ArgumentError("offline training produced nonfinite loss"))
   Flux.update!(optimizer, policy, result.grad[1])
  end
  push!(history, (epoch=epoch, learning_rate=rate, train=_demonstration_metrics(policy, training; batch_size, scales),
   heldout=_demonstration_metrics(policy, validation; batch_size, scales)))
 end
 if !isnothing(scales)
  for (layer, scale) in zip(layers, scales)
   layer.weight .*= transpose(scale)
  end
 end
 # Blend only after folding the input scales back into the weights. Both
 # endpoints then use the same feature units, including on old openings.
 output_heldout = last(history).heldout
 if update_fraction != 1f0
  for (trained, initial) in zip(_skirmish_arrays(policy), _skirmish_arrays(source_payload.model_state))
   @. trained = initial + update_fraction * (trained - initial)
  end
  output_heldout = _demonstration_metrics(policy, validation; batch_size)
 end
 # Keep the original PPO update count; supervised epochs are reported separately.
 save_policy_checkpoint!(destination, policy, Flux.setup(_ppo_optimizer(), policy),
  restored.update_count; migration_source=hasproperty(source_payload, :migration_source) ?
                                          source_payload.migration_source : nothing)
 return (source_update_count=restored.update_count, train_count=length(training),
  heldout_count=length(validation), heldout_games=heldout_games, position_only=position_only,
  before=before, epochs=history, update_fraction=update_fraction, output_heldout=output_heldout, output=destination)
end

include("profiles.jl")
