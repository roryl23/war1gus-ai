# Offline specialization of a trained policy. Backout training changes only
# cancellation columns. Each level then gets its own last scoring vector.
# Lua ActionIdentity hashes the verb, a colon and the (empty) argument.
const _HOLD_IDENTITY = _action_hash("stand-ground:")
const _CANCEL_IDENTITIES = _action_hash.(("cancel-build:", "cancel-research:", "cancel-upgrade-to:", "cancel-training:"))

# An actor-stage Wait demonstrates that the teacher let ongoing work continue.
# Infer a backout only for a single cancellation, or (in the pressure fit)
# stand-ground on a nonattacking building. Never fabricate a preference
# among multiple offers or add these comparisons to a native replay.
function _backout_menu(observation, actor; buildings=false)
 mask = actor.words[13]
 ispow2(mask) || return nothing
 verb = trailing_zeros(mask) + 1
 if verb in _CANCEL_VERBS
  hash = _CANCEL_IDENTITIES[verb-first(_CANCEL_VERBS)+1]
 elseif buildings && verb == 2 && observation.entities[candidate_actor(actor)].words[11] & 3 == 2
  hash = _HOLD_IDENTITY
 else
  return nothing
 end
 offer = CandidateObservation((14, actor.words[2], 0, hash, 0, 0, 0, verb, 0, 0, 0, 0, 0))
 header = Base.setindex(observation.header, UInt32(2), 12)
 return StateObservation(header, observation.entities, [first(observation.candidates), offer])
end

function _backout_examples(samples)
 menus = NamedTuple{(:observation,:selected),Tuple{StateObservation,Int}}[]
 for sample in samples
  sample.stage == "actor" && sample.selected == 0 || continue
  for actor in Iterators.drop(sample.observation.candidates, 1)
   menu = _backout_menu(sample.observation, actor)
   isnothing(menu) && continue
   push!(menus, (; observation=menu, selected=0))
  end
 end
 return menus
end

# Share the change between cancellation verbs, retaining the original
# differences. Columns not used by cancellation orders stay bit-identical.
function _fit_backout!(policy, examples, rng)
 columns = @view policy.candidate_encoder.weight[:, _CANCEL_COLUMNS]
 initial = copy(columns)
 shift = zeros(Float32, size(columns, 1))
 optimizer = Flux.setup(Flux.Adam(0.04f0), shift)
 for indices in Iterators.partition(randperm(rng, length(examples)), 64)
  batch = _demonstration_batch(examples, indices)
  result = Flux.withgradient(policy) do model
   _supervised_loss(model, batch)
  end
  isfinite(result.val) || throw(ArgumentError("nonfinite production loss"))
  gradient = @view result.grad[1].candidate_encoder.weight[:, _CANCEL_COLUMNS]
  Flux.update!(optimizer, shift, vec(sum(gradient; dims=2)))
  columns .= initial .+ shift
 end
 return nothing
end

# The derivative of cross-entropy with respect to the final linear score
# weights is the mean hidden activation under the policy minus the teacher's
# activation. Sum its negative directly while the inference workspace is hot.
function _profile_directions(policy, samples)
 workspace = InferenceWorkspace()
 names = (:wait, :army, :economy, :roads, :combat, :targets)
 directions = NamedTuple{names}(ntuple(_ -> zeros(Float64, HIDDEN_DIM), length(names)))
 for sample in samples
  o = sample.observation
  length(o.candidates) > 1 || continue
  stage, verb = sample.stage, sample.command_verb
  group = if stage != "actor" && stage != "action"
   :targets
  elseif sample.selected == 0
   :wait
  elseif verb == "attack"
   :combat
  elseif verb == "train" && sample.command_identity in ("\"unit-footman\"", "\"unit-grunt\"")
   :army
  elseif verb == "build-at" && sample.command_identity == "\"unit-road\""
   :roads
  else
   :economy
  end
  direction = directions[group]
  scores = _inference_scores!(workspace, policy, o)
  Flux.NNlib.softmax!(scores, scores)
  scores[sample.selected+1] -= 1f0
  @inbounds for j in eachindex(scores), i in eachindex(direction)
   direction[i] -= scores[j] * workspace.hidden[i,j]
  end
 end
 return directions
end

function _profile_update(d, radius, wait, combat)
 # Worker and target choices keep unit weight. Roads are unusually frequent
 # in the teacher games; one front-line recruitment gets more weight.
 gradient = @. wait*d.wait + 3.0*d.army + d.economy + 0.1*d.roads + combat*d.combat + d.targets
 scale = norm(gradient)
 isfinite(scale) && scale > 0 || throw(ArgumentError("no useful profile gradient"))
 return Float32.(gradient .* (radius / scale))
end

# Fit from a single starting checkpoint, never from the preceding level.
# Hold out only games the source policy has not already seen.
function fit_profiles!(source, replays, root; seed=85291)
 rng = MersenneTwister(seed)
 starts = Int[]
 samples = _read_demonstrations(replays, 24, starts, length(replays))
 training, validation, heldout_games = _game_partition(samples, starts, rng, 0.15)
 inputs = _backout_examples(training)
 heldout = _backout_examples(validation)
 (isempty(inputs) || isempty(heldout)) &&
  throw(ArgumentError("both splits require examples of work in progress"))
 policy = _new_skirmish_policy()
 payload = open(deserialize, source)
 _restore_policy_checkpoint!(payload, policy, Flux.setup(_ppo_optimizer(), policy))
 metrics(examples) = _demonstration_metrics(policy, examples; batch_size=64)
 before = metrics(heldout)
 _fit_backout!(policy, inputs, rng)
 directions = _profile_directions(policy, training)
 head = vec(_score_weights(policy))
 original = copy(head)
 function save(name)
  save_policy_checkpoint!(joinpath(root, "$name.jls"), policy, Flux.setup(_ppo_optimizer(), policy),
                          payload.update_count; migration_source=payload.migration_source)
  return (decisions=metrics(validation), backout=metrics(heldout))
 end
 # Hard retains the original economic/attack priorities. Slower profiles
 # take one bounded step on their own weighted demonstration objective.
 hard = save("hard")
 head .= original .+ _profile_update(directions, 0.08, 0.20, 2.0)
 normal = save("normal")
 head .= original .+ _profile_update(directions, 0.22, 0.45, 1.0)
 easy = save("easy")
 return (; seed, heldout_games, train_count=length(training), validation_count=length(validation),
         backout_train=length(inputs), backout_validation=length(heldout), before, hard, normal, easy)
end

# Learn from full menus, including decisions *not* to use the hall. First
# connections are scarce; counting all road extensions at the same rate
# would teach a policy to spend its construction budget on more roads.
function _economy_indices(samples)
 indices = Int[]
 features = zeros(Float32, ECONOMY_FEATURE_COUNT)
 for (i, sample) in enumerate(samples)
  sample.stage in ("actor", "action") || continue
  observation = sample.observation
  length(observation.candidates) > 1 || continue
  header = _header_features(observation)
  eligible = selected = unconnected = false
  for (j, candidate) in enumerate(observation.candidates)
   _economy_features!(features, candidate, observation, header)
   any(!iszero, features) || continue
   eligible = true
   selected |= j == sample.selected + 1
   unconnected |= !iszero(features[1])
  end
  eligible || continue
  copies = if unconnected
   selected ? 14 : 4
  elseif selected && sample.command_identity != "\"unit-road\""
   3
  else
   1
  end
  for _ in 1:copies
   push!(indices, i)
  end
 end
 isempty(indices) && throw(ArgumentError("no economic choices in the training games"))
 return indices
end

function _economy_update!(policy, training, rng, passes, connection_scale)
 indices = _economy_indices(training)
 columns = @view policy.candidate_encoder.weight[:, ECONOMY_COLUMNS]
 first_connection = copy(@view columns[:, 1])
 initial = similar(columns)
 delta = similar(columns)
 for _ in 1:passes
  # Restart Adam on the residual for each pass. Only these four columns
  # change; the existing production, combat and value weights stay frozen.
  copyto!(initial, columns)
  fill!(delta, 0f0)
  optimizer = Flux.setup(Flux.Adam(0.02f0), delta)
  for ids in Iterators.partition(shuffle(rng, indices), 128)
   batch = _demonstration_batch(training, ids)
   step = Flux.withgradient(policy.candidate_encoder) do encoder
    model = AiPolicy(policy.header_encoder, policy.entity_encoder, encoder, policy.score_head, policy.value_head)
    _supervised_loss(model, batch)
   end
   isfinite(step.val) || throw(ArgumentError("nonfinite economy loss"))
   Flux.update!(optimizer, delta, @view(step.grad[1].weight[:, ECONOMY_COLUMNS]))
   columns .= initial .+ delta
  end
 end
 # Amplify the scarce first-connection update, not previous training.
 @views columns[:, 1] .= first_connection .+ connection_scale .* (columns[:, 1] .- first_connection)
 return length(indices)
end

function fit_economy!(source, replays, root; seed=15013, split_seed=94722)
 policy = _new_skirmish_policy()
 load(name) = open(deserialize, joinpath(source, "$name.jls"))
 hard = load("hard")
 function restore(payload)
  _restore_policy_checkpoint!(payload, policy, Flux.setup(_ppo_optimizer(), policy))
  _check_skirmish_weights(policy)
  return payload
 end
 # Reject mixed generations before training or writing any new profiles.
 # Keep the source heads and provenance, not three copies of the network.
 function profile(name)
  payload = restore(load(name))
  _require_shared_weights(policy, hard.model_state)
  return (; head=_score_weights(payload.model_state), payload.update_count, payload.migration_source)
 end
 easy = profile("easy")
 normal = profile("normal")
 restore(hard)

 starts = Int[]
 samples = _read_demonstrations(replays, 16, starts, length(replays))
 training, validation, heldout_games = _game_partition(samples, starts, MersenneTwister(split_seed), 0.25)
 metrics() = _demonstration_metrics(policy, validation; batch_size=64)
 before = metrics()
 passes, connection_scale = 2, 1.5f0
 weighted_examples = _economy_update!(policy, training, MersenneTwister(seed), passes, connection_scale)
 _check_skirmish_weights(policy)
 function save(name, source)
  save_policy_checkpoint!(joinpath(root, "$name.jls"), policy, Flux.setup(_ppo_optimizer(), policy),
                          source.update_count; migration_source=source.migration_source)
  return metrics()
 end
 hard_metrics = save("hard", hard)
 _score_weights(policy) .= normal.head
 normal_metrics = save("normal", normal)
 _score_weights(policy) .= easy.head
 easy_metrics = save("easy", easy)
 return (; seed, split_seed, passes, connection_scale, heldout_games, weighted_examples,
         train_count=length(training), validation_count=length(validation), before,
         hard=hard_metrics, normal=normal_metrics, easy=easy_metrics)
end

# Differentiate one logit through both tanh layers per unit of encoder
# input. Consume the activations before the workspace sees another menu.
function _logit_gradient(policy, workspace)
 head = vec(_score_weights(policy))
 # The score layer sees [global; candidate; actor; target].
 weights = @view policy.score_head.layers[1].weight[:, EMBED_DIM+1:2*EMBED_DIM]
 delta = Vector{Float32}(undef, HIDDEN_DIM)
 gradient = Vector{Float32}(undef, EMBED_DIM)
 function accumulate!(direction, j)
  @views @. delta = head * (1f0 - workspace.hidden[:,j]^2)
  mul!(gradient, transpose(weights), delta)
  @views @. direction += gradient * (1f0 - workspace.score_input[1:EMBED_DIM,j]^2)
  return nothing
 end
 return accumulate!
end

# A unit step changes the linearized mean logit by one at full input.
function _unit_step!(direction, count; decrease=false)
 direction ./= count
 scale = sum(abs2, direction)
 isfinite(scale) && scale > 0 || throw(ArgumentError("no useful logit gradient"))
 direction ./= decrease ? -scale : scale
end

# Fit three directions without changing the action catalog. The road column
# is zero for a first connection or a hall that can also recruit. The other
# two directions learn to leave jobs running and idle buildings alone.
function _pressure_directions(policy, replays)
 workspace = InferenceWorkspace()
 accumulate! = _logit_gradient(policy, workspace)
 road, hold, cancel = ntuple(_ -> zeros(Float64, EMBED_DIM), 3)
 roads = holds = cancellations = 0
 for path in replays, sample in read_demonstrations(path; wait_stride=24)
  sample.stage == "actor" || continue
  obs = sample.observation
  length(obs.candidates) > 1 || continue
  _inference_scores!(workspace, policy, obs)
  for j in eachindex(obs.candidates)
   iszero(workspace.candidate_input[ROAD_DENSITY_COLUMN,j]) && continue
   accumulate!(road, j)
   roads += 1
  end
  sample.selected == 0 || continue
  for actor in Iterators.drop(obs.candidates, 1)
   menu = _backout_menu(obs, actor; buildings=true)
   isnothing(menu) && continue
   _inference_scores!(workspace, policy, menu)
   if menu.candidates[2].words[8] == 2
    accumulate!(hold, 2)
    holds += 1
   else
    accumulate!(cancel, 2)
    cancellations += 1
   end
  end
 end
 offers = (; roads, holds, cancellations)
 for (direction, count) in zip((road, hold, cancel), offers)
  count > 0 || throw(ArgumentError("pressure fit needs dense roads, building holds and cancellation-only menus"))
  _unit_step!(direction, count; decrease=true)
 end
 # A hold on an inert building can repeat every decision. Give those
 # comparisons a wider margin; share continuation evidence across all
 # cancellation verbs, including jobs too rare to appear in every shard.
 hold .*= 4
 return (; road, hold, cancel, offers)
end

# Learn from missed opportunities to send idle squads. A different attacker
# is not a miss; do not learn which soldier the teacher enumerated first.
function _deployment_direction(policy, replays)
 workspace = InferenceWorkspace()
 accumulate! = _logit_gradient(policy, workspace)
 direction = zeros(Float64, EMBED_DIM)
 attacks = missed = 0
 for path in replays
  _foreach_demonstration(path) do sample, _
   sample.stage == "actor" && sample.command_verb == "attack" && sample.selected != 0 || return
   obs = sample.observation
   j = sample.selected + 1
   scores = _inference_scores!(workspace, policy, obs)
   iszero(workspace.candidate_input[RESERVE_COLUMN, j]) && return
   attacks += 1
   iszero(workspace.candidate_input[_ATTACK_OFFER_COLUMN, argmax(scores)]) || return
   missed += 1
   accumulate!(direction, j)
  end
 end
 missed > 0 || throw(ArgumentError("deployment fit needs missed attacks with at least three idle troops"))
 _unit_step!(direction, missed)
 return (; direction, offers=(; attacks, missed))
end

# All trials start at the same Hard policy. Keep the incumbent byte-for-byte
# (including its optimizer) if none of the proposed updates wins the search.
function combat_candidates(source, replays, root, steps; deploy=false)
 policy = _new_skirmish_policy()
 payload = open(deserialize, source)
 _restore_policy_checkpoint!(payload, policy, Flux.setup(_ppo_optimizer(), policy))
 _check_skirmish_weights(policy)
 indices, directions, offers = if deploy
  fit = _deployment_direction(policy, replays)
  ((RESERVE_COLUMN,), (fit.direction,), fit.offers)
 else
  fit = _pressure_directions(policy, replays)
  (_PRESSURE_COLUMNS, (fit.road, fit.hold, ntuple(_ -> fit.cancel, length(_CANCEL_COLUMNS))...), fit.offers)
 end
 columns = _input_weights(policy, indices)
 initial = _input_weights(payload.model_state, indices)
 optimizer = Flux.setup(_ppo_optimizer(), policy)
 files = map(steps) do step
  iszero(step) && return source
  for (column, start, direction) in zip(columns, initial, directions)
   column .= start .+ Float32.(step .* direction)
  end
  _check_skirmish_weights(policy)
  dest = joinpath(root, "$step.jls")
  save_policy_checkpoint!(dest, policy, optimizer, payload.update_count; migration_source=payload.migration_source)
  dest
 end
 return (; files, offers)
end
