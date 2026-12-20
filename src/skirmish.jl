# Capture the bytes in Julia's package image, not a path into the build tree.
const BUNDLED_SKIRMISH_POLICY = let path = joinpath(@__DIR__, "skirmish.w1policy")
 if isfile(path)
  Base.include_dependency(path)
  read(path)
 else
  # The exporter must also work before the first asset is created.
  Base.include_dependency(@__DIR__)
  UInt8[]
 end
end

# Format 4: full Hard model, then the Easy and Normal scoring vectors and
# specialized input columns. Little-endian weights only, never deserialize.
const SKIRMISH_PROFILES = ("easy", "normal", "hard")
const ROAD_DENSITY_COLUMN = ECONOMY_COLUMNS[2]
const _CANCEL_VERBS = 4:7
const _CANCEL_COLUMNS = (10 + CANDIDATE_KIND_COUNT) .+ _CANCEL_VERBS
const _HOLD_COLUMN = 10 + CANDIDATE_KIND_COUNT + 2
const _PRESSURE_COLUMNS = (ROAD_DENSITY_COLUMN, _HOLD_COLUMN, _CANCEL_COLUMNS...)
const _PROFILE_COLUMNS = (_PRESSURE_COLUMNS..., RESERVE_COLUMN)
_score_weights(policy) = policy.score_head.layers[end].weight
_input_weights(policy, columns) = map(i -> view(policy.candidate_encoder.weight, :, i), columns)
_profile_arrays(policy) = (_score_weights(policy), _input_weights(policy, _PROFILE_COLUMNS)...)
const SKIRMISH_HEADER = let io = IOBuffer()
 write(io, "W1POLICY")
 for field in (4, CHECKPOINT_VERSION, STATE_VERSION, CATALOG_VERSION, POLICY_VERSION,
               HEADER_FEATURE_COUNT, ENTITY_FEATURE_COUNT, CANDIDATE_FEATURE_COUNT, EMBED_DIM, HIDDEN_DIM)
  write(io, htol(UInt32(field)))
 end
 take!(io)
end

_new_skirmish_policy() = _build_policy((dims...) -> Array{Float32}(undef, dims...))

# A live policy and its validated Flux.state checkpoint have the same layout.
function _skirmish_arrays(policy)
 layers = (policy.header_encoder, policy.entity_encoder, policy.candidate_encoder,
           policy.score_head.layers..., policy.value_head.layers...)
 return Iterators.flatten((layer.weight, layer.bias) for layer in layers)
end

function _check_skirmish_weights(policy::AiPolicy)
 all(array -> all(isfinite, array), _skirmish_arrays(policy)) ||
  throw(ArgumentError("skirmish policy contains nonfinite weights"))
end

function _read_skirmish_policy!(policy::AiPolicy, bytes::Vector{UInt8}, profile="hard")::Nothing
 profile in SKIRMISH_PROFILES || throw(ArgumentError("unknown skirmish profile: $profile"))
 isempty(bytes) && throw(ArgumentError("missing bundled skirmish policy: src/skirmish.w1policy"))
 overrides = _profile_arrays(policy)
 expected = length(SKIRMISH_HEADER) + 2 * sum(sizeof, overrides) + sum(sizeof, _skirmish_arrays(policy))
 length(bytes) == expected || throw(ArgumentError("skirmish policy requires $expected bytes, got $(length(bytes))"))
 view(bytes, eachindex(SKIRMISH_HEADER)) == SKIRMISH_HEADER ||
  throw(ArgumentError("incompatible skirmish policy header or version"))
 io = IOBuffer(bytes)
 skip(io, length(SKIRMISH_HEADER))
 for (name, arrays) in (("hard", _skirmish_arrays(policy)), ("easy", overrides), ("normal", overrides))
  load = name == "hard" || name == profile
  for array in arrays, index in eachindex(array)
   value = reinterpret(Float32, ltoh(read(io, UInt32)))
   isfinite(value) || throw(ArgumentError("skirmish policy contains nonfinite weights"))
   load && (array[index] = value)
  end
 end
 return nothing
end

# Only an explicit, trusted training checkpoint goes through Julia Serialization.
function _load_skirmish_checkpoint!(policy::AiPolicy, path::AbstractString)::Int
 isfile(path) || throw(ArgumentError("skirmish checkpoint does not name a file: $path"))
 restored = try
  _restore_policy_checkpoint!(open(deserialize, path), policy, Flux.setup(_ppo_optimizer(), policy))
 catch error
  error isa InterruptException && rethrow()
  throw(ArgumentError("cannot load skirmish checkpoint $path: $(sprint(showerror, error))"))
 end
 _check_skirmish_weights(policy)
 return restored.update_count
end

function _skirmish_checkpoint_path()::String
 path = get(ENV, "WAR1GUS_AI_CHECKPOINT", nothing)
 isnothing(path) && return ""
 isempty(strip(path)) && throw(ArgumentError("WAR1GUS_AI_CHECKPOINT must name a compatible checkpoint or be unset"))
 return strip(path)
end

function _restore_skirmish!(policy::AiPolicy, path::String, profile::String)
 bundled = isempty(path)
 update_count = if bundled
  _read_skirmish_policy!(policy, BUNDLED_SKIRMISH_POLICY, profile)
  0
 else
  _load_skirmish_checkpoint!(policy, path)
 end
 log_event("skirmish_policy"; origin=bundled ? "bundled" : "checkpoint", profile,
           checkpoint=bundled ? nothing : abspath(path), checkpoint_version=CHECKPOINT_VERSION)
 return (; update_count, optimizer_state=nothing)
end

function _require_shared_weights(reference, other; separate_profiles=false)
 for (a, b) in zip(_skirmish_arrays(reference), _skirmish_arrays(other))
  a === _score_weights(reference) && continue
  if separate_profiles && a === reference.candidate_encoder.weight
   all(j -> j in _PROFILE_COLUMNS || view(a, :, j) == view(b, :, j), axes(a, 2)) && continue
  elseif a == b
   continue
  end
  throw(ArgumentError("skirmish profiles disagree on shared weights"))
 end
end

"""Bundle compatible policies without duplicating their common layers."""
function export_skirmish!(source::AbstractString, destination::AbstractString;
                          easy::AbstractString=source, normal::AbstractString=source)::Nothing
 (ispath(destination) || islink(destination)) && throw(ArgumentError("skirmish output already exists: $destination"))
 policy = _new_skirmish_policy()
 _load_skirmish_checkpoint!(policy, source)
 mktemp(dirname(abspath(destination))) do path, io
  write(io, SKIRMISH_HEADER)
  for array in _skirmish_arrays(policy), value in array
   write(io, htol(reinterpret(UInt32, value)))
  end
  other = easy == normal == source ? policy : _new_skirmish_policy()
  for checkpoint in (easy, normal)
   selected = policy
   if checkpoint != source
    _load_skirmish_checkpoint!(other, checkpoint)
    _require_shared_weights(policy, other; separate_profiles=true)
    selected = other
   end
   for array in _profile_arrays(selected), value in array
    write(io, htol(reinterpret(UInt32, value)))
   end
  end
  close(io)
  mv(path, destination)
 end
 return nothing
end
