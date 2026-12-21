# War1gus AI

`war1gus-ai` is the experimental Julia/Flux opponent used by War1gus. This
repository is intended to be checked out at `scripts/ai/war1gus` in a War1gus
checkout. See [Build and play](#build-and-play) for the Nix setup for all
three projects. Unless noted otherwise, commands start in this AI directory.

## Architecture

Stratagus starts the compiled application on demand and communicates with it on
localhost through its `AiProcessor*` TCP API. The outer protocol uses `init5`
and the inner observation uses `state5`: a 22-word header, 19-word entity records,
and 13-word candidate records carry economy and reward totals plus on-map units,
buildings, resources, and neutral roads, and observation-only owned workers
inside resource hosts. Older runtime frames are rejected, not translated.
The server selects an owned actor, an order, and then any required target
entity or exact map coordinates in successive requests. Candidate pages keep
every offered actor, target, and coordinate reachable without truncating the
catalog at 512 choices per request.

For every owned entity, the engine exposes `GetUnitVariable(slot, "CurrentAction")`
as the numeric `UnitAction` ordinal. Lua packs that action above the existing
low four status flags in entity word 11; the policy reads action/32 + flags/512.
For owned workers only, word 14 additionally packs exact resource phase above
the low eight sight-range bits; the policy reads phase/128 + sight/32768, preserving distinct
phases even at adjacent phase and sight boundaries. For action 20
(Resource), phase 5 is travel toward a source, 60 is active extraction, and
70 is return toward a depot, so an active order is not mistaken for gathering
throughout travel or return. The observation retains carried resource kind
and amount; the policy decodes the packed cargo ID before bounding it, so
different carried resources do not collapse into the same feature.
A resource-order worker inside a mine or depot remains visible as
an observation-only entity, not a selectable actor or target. Word 14 retains
its packed sight/phase meaning. Entity words 15–19 describe the current order:
15 is its native resource ID, 16 its argument identifier hash (or zero), 17
is its goal entity index (or zero), and 18–19 are its target X and Y plus one
(both zero when absent). Physical native IDs and entity ordinals remain on
the wire only for lookup and command publication, not as learned numeric
identity features. The policy embeds a goal by copying the referenced entity's
semantic feature vector into the owning entity's final 13 features.
The native `CurrentOrder*` getters require a newly built Stratagus; Lua cannot
recover these values from the older engine. Pending resource assignments are
distinct from goods already carried, and a finished/flushed order replacement
is visible in the next observation rather than retaining the previous order.

Native pending instant typed unit-mode orders retain their `Instant` flag
through save/load. In both-race native `SaveGame`/fresh-process `StartSavedGame`
smokes, saves at cycle 3 resumed with the first unit action at cycle 5,
transformed at cycle 5, and settled at cycle 6 with HP and owners preserved.
This tests native persistence, not policy selection.

The engine derives build, train, upgrade, research, spell, autocast, and registered
unit-mode choices from its producer, caster, and mode definitions. Lua offers
movement, combat, transport, stop, stand-ground, and cancellation orders to
selectable owned actors; each complete no-target or entity order passes the
engine's exact legality preview. Stop is offered only for non-idle actors:
stopping an idle unit is an accepted no-op. Stand-ground is selectable, not
forced. Busy construction, training, research, and upgrade producers offer only
their legal cancellation actions; selecting them does not automatically interrupt
the ongoing job. Other actors retain their normal legal actions.

Owned walls and roads with `IsNotSelectable` remain in observations and
asset totals, but are excluded from the actor catalog. Otherwise a policy
can repeatedly select stand-ground on a wall instead of advancing production.

`cast-auto` requests one legal engine autocast invocation with automatic target
selection; it does not toggle the unit's persistent autocast setting.
`explore` is currently a selected-point move alias, not autonomous fog
exploration.

Harvesting choices are restricted to peasants and peons:
`resource-location` targets forest tiles containing trees, while `resource`
targets live gold mine entities. Return-goods targets are filtered by the
worker's carried resource: a depot must store that resource, rather than merely
being a friendly building.
For `resource-location`, an offered X retains every legal forest X; the Y
shown alongside it is the nearest legal forest point for context only. The
actual Y remains a model-selected coordinate, with final legality checked
against the selected X and Y.
When a compatible depot is available, a worker carrying goods on a resource
order is left to deposit them; a loaded worker whose resource order stopped can
choose return-goods and other legal actions. The last active harvester is also
protected once a depot is complete. Additional empty-handed harvesters can
still build; idle workers and resource orders receive a soft exploration
preference when fewer than two workers are harvesting. Other position actions
retain normal map coordinates.

Build-site coordinates for every building, including the first town hall, are
limited to sites `AiCanBuildAt` reports legal during staged target selection.
With no hall, an accepted locally preferred first-hall order reserves only
that builder until the hall finishes, the order aborts, or a bounded timeout
expires. Other selectable actors remain available. Busy actors are not offered
build/train catalog choices except that a worker harvesting resources may
build. Build/train choices require current dependencies, affordability, supply,
and unit limits. Lua previews no-target orders directly and offers entity
orders only when an actual target slot passes `AiCanPublishCommandBatch`.
Resource-location checks a real forest tile; movement, patrol, explore,
attack-ground, and unload use an on-map representative tile for their
action-stage capability check. Build and position-spell actions rely on the
engine catalog at the action stage rather than scanning the entire map for
each entry. Their X choices require an actual legal Y, and all final Y and
entity choices preview the complete command with its actual target.
Candidate identities and `wait` stay unchanged; available combat training and
its idle producer still receive an exploration preference rather than a forced
order.

First-hall completion refunds the actual unit owner, rather than the current
observer player; normal forced transforms charge the destination's cost.
Native human/orc opening teacher runs at seeds 4273/4274 observed first-hall
`Ident` changes to ordinary halls at cycles 3200/3072, respectively, then
resumed production. Neither run proves the learned policy makes these choices.

Stratagus independently revalidates the command at publication and execution;
a formerly legal target or affordable order can become stale. A rejected
publication still incurs the bounded −5 training penalty, not a reward.
Intermediate selections receive zero immediate reward and later PPO credit.

Production reward reads the player's cumulative `TrainedUnits` and
`CompletedBuildings` counters; Stratagus excludes walls from the completed
building counter. At the first observation, or when loading an older reward
book without these fields, both counters start at their current totals:
existing units and buildings do not create retroactive credit. Each later
positive delta earns +8 per trained unit and +20 per completed non-wall building;
counter decreases rebase at the new value without subtracting reward or
double-counting previous completions. These bonuses join existing resource,
kill, razing, and damage progress in the same four-word reward header's
`enemy_progress` field; protocol width and other reward weights remain intact.
Only completed production earns the bonus, never an accepted/published order.
Completion can arrive several staged decisions after the order and the reward
is deferred to the next actor observation, so PPO credit remains delayed and
is not a per-order attribution signal.

Native strategic AI managers remain suppressed for `war1gus-ai`, but ordinary
unit-level combat remains active: idle aggressive mobile units acquire visible
enemies within reaction range, stand-ground units attack within weapon range,
and attack orders can reacquire nearby targets. This does not send idle armies
across the map; the policy must still move them into contact or issue attacks.
Other unsolicited resource management, wandering, and autocast remain disabled.

Runtime evaluation batches the entity and candidate encoders into reusable
per-player CPU buffers and projects the shared context once per request. PPO
packs trajectory features once per batch and evaluates all observations through
batched Flux layers. Fused entity-pooling/reference and categorical-reduction
derivatives avoid allocating a full-batch gradient for each observation.
Activations are recomputed after every optimizer update; GAE, clipping,
optimizer behavior, and the default four full-batch epochs are unchanged.
Weights and features remain Float32. The wire format is 22 header, 19 entity
and 13 candidate words; the entity encoder produces 64 features, including
13 semantic goal-reference features. The header encoder adds 16 features
for workers and their assignments, construction, production, available
supply, nearby roads, troops and enemy forces. The 136 candidate features
include 10 scalar transforms, 19 kind one-hots, 27 verb one-hots,
32 action-identity hash bits, 27 offered-verb-mask bits, 16 tactical features
for orders, target properties, affordability and relative distances, four
economic features and one reserve feature. The economic features distinguish
missing road connections once gathering starts, extensions near a hall that
cannot recruit, an unfinished building of the proposed type, and an unstaffed
resource. The reserve feature marks an idle actor offering attack while
at least three friendly troops are idle.
All are derived from the same observation, including for historical
demonstrations. Candidate word 8 is the verb ID,
words 9–10 are gold/wood cost, word 11 is ready count for a unit-type
argument (zero otherwise), word 12 is the signed bootstrap score, and word
13 is the root actor's offered-action mask. At actor selection, each of its
27 bits reflects a positive semantic verb offered by that actor's exact
action-menu preflight; Wait, paging, and deeper stages carry zero. The mask
only describes existing legal choices: no choices are removed. Gold and wood
normalize by 20,000; ready count normalizes by 32.
Checkpoint v10/catalog v10/policy v8 rejects legacy files on normal load.
Explicit v7, v8 or v9 migration preserves learned weights and initializes new
columns to zero. Older v4/v5/v6 migrations discard obsolete numeric identity,
reference and goal encodings and are not inference-preserving.
Migration resets the PPO optimizer, leaves its source untouched, preserves
the saved PPO update count and records provenance. State4 demonstration corpora must be
freshly recollected as state5, not padded or implicitly converted.
Batched arithmetic can differ from scalar evaluation by Float32 rounding.
TCP frames are bulk-decoded, and each selected index is sent in one four-byte
write with `TCP_NODELAY`. Terminal messages are validated without materializing
unused observation records.
Terminal states retain the full 19-word record for every observed entity,
with zero candidates. At the configured cycle timeout the native callback
sends that complete terminal snapshot and final reward so the Julia episode
is finalized; a timeout is not merely a launcher-side kill.

Normal-play asynchronous polling skips world snapshots while waiting for or
discarding a reply. New requests and usable replies still take fresh snapshots
before selecting or validating actors and targets. The engine's action catalog
retains its sorted order while borrowing registered identifiers instead of
copying their strings.

Normal games use deterministic inference from the saved policy. Training uses
stochastic on-policy PPO with a value head: rewarded trajectories improve the
policy that generated them. A single background worker trains each PPO batch
while request handlers continue selecting actions with the last published
inference policy. Collection pauses during the update, so no partial
fragment crosses policy generations or
becomes a stale backlog. When training completes, the worker atomically
publishes the new policy. Shutdown waits for submitted work to finish and saves
the final published state. A checkpoint includes model and optimizer state plus
protocol, observation shape, catalog, reward, policy, and PPO compatibility
metadata.

GPU training reuses one background worker and its GPU queues until shutdown.
It uploads the initial or restored policy and optimizer once and keeps them
on the GPU across PPO updates. Each update uploads its packed
trajectory batch and publishes a new CPU copy of the trained policy. Optimizer
buffers return to the CPU only for checkpoints and league snapshots. A manual
save waits for any GPU update in progress so weights and optimizer state match.
CPU training uses an isolated copy for each update. Action selection and
frozen-opponent evaluation always run on the CPU, and checkpoints remain
portable between GPU-enabled and CPU-only hosts.

### Explicit checkpoint migration and offline imitation

Run these commands from `scripts/ai/war1gus`, using private output paths:

```sh
julia --project=. migrate_checkpoint.jl SOURCE_V9.jls PRIVATE_V10.jls
julia --project=. offline_fit.jl FRESH_STATE5_DEMONSTRATIONS.jsonl PRIVATE_V10.jls TRAINED_V10.jls --epochs 3
```

The source and destination must differ, and neither tool overwrites an existing
destination. Migrate the frozen opponent separately before using it with this
policy. Explicit migration accepts compatible v4 through v9 checkpoints and
writes v10; normal loading never migrates checkpoints or demonstration data
implicitly. Start the first offline fit from a v10 checkpoint.
Later fits can take the previous fitted v10 output as their source
for iterative refinement, always writing a distinct fresh destination.
Demonstration JSONL events must supply freshly collected full state5 packed
states and zero-based selected indices; old state4 rows cannot be padded.
`offline_fit.jl` accepts `.jsonl`, `.jsonl.zst` and packed `.w1replay.zst` files.
Optional `--wait-stride N` keeps the first and every Nth subsequent actor
Wait in each input game, without dropping productive decisions or their
target stages. The default (`1`) keeps every row.
The offline fit reserves at least one training example per semantic stratum
(stage, verb, product, and structurally referenced actor unit type) before
drawing an approximately sized held-out set. Singleton capabilities remain in
training rather than disappearing into held-out evaluation; only strata with
multiple examples contribute held-out rows. Sampling balances stages. When
actor-stage demonstrations contain both Wait and productive choices, each gets
half of actor-stage draws, regardless of corpus frequency. Productive actor
choices then balance verb, product, and actor unit type before sampling a row;
action and target stages likewise balance verb, product or spell, and actor
type. Unit type is the full hash of the referenced entity, not an actor slot or
entity ordinal; actor Wait has no attributed type. Targets and map coordinates
remain examples within a command, not separate strata. More productive actor
examples can expose initiation opportunities, but raising their share also
risks acting when Wait would preserve an ongoing order.
For runs with at least two epochs, `--final-learning-rate` can reduce the
supervised learning rate linearly to a positive final value. Omitting it
keeps the learning rate constant.
The fitter reports held-out categorical loss and accuracy after every epoch
and trains only the actor on full authoritative candidate catalogs.
The critic receives no fabricated
targets; supervised Adam is separate from the fresh, standard PPO optimizer
state saved alongside the portable fitted policy. Fit does not modify its
source, promote the output automatically, or script inference.
Keep gameplay evaluation and outcome-based capability checks separate from the demonstration collector.

The staged teacher collects examples through normal five-cycle callbacks,
using effect-backed identifiers to track orders across multiple cycles.
Model-only evaluation does not invoke the teacher or collect demonstrations.
Neither the offline fitter nor this collection procedure proves improved
learned gameplay or complete capability coverage; assess those through
separate outcome-based evaluations.

In collection, the tactical teacher preserves its own accepted attack order
while the actor remains in native Attack6 and has not yet damaged the selected
target. Proximity alone does not switch that actor to stand-ground; matching
native actor-and-target damage releases the hold, as does a departed attack or
unavailable target. This affects teacher proposals only, not model actions,
native autoattack, or the strict proof rules below.

For additional economy teacher data, `--scenario economy-diverse --size 128`
uses the same economy teacher in collection and greedy checkpoint evaluator in
evaluation; the existing `economy` scenario is unchanged. Seed-controlled
corners host four real active players, with 12–16 shuffled mine alternatives
and local, edge, and central forests. The report's `initial_context` records
the actual initial units and player resources rather than inferring them from
the generated map. Native 128-tile cases with seeds 4300–4306 completed;
seed 4300 measured 42 active entities across four players. These are scenario
and teacher-path observations, not evidence of learned economy capability.

### Train and evaluate basic match competence

Run `competence.jl` from `scripts/ai/war1gus`.
Use the project's Julia environment, the patched Stratagus engine with `-H`,
the compiled model server, the matching War1gus launcher and an extracted
runtime. Set `HOME` to a private directory and `TMPDIR` outside the checkout.
Use new run directories and install `zstd` (included in `nix develop`).
`competence.jl` creates one temporary copy of the extracted game assets
per run, not one per parallel game. Maps, logs and writable game state
remain isolated. The installed data is never modified.
For reproducible CPU fitting, use one Julia and BLAS thread.

```sh
export JULIA_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export WAR1GUS_EXPERIMENTS=/mnt/network_share/war1gus
# Check the share before creating anything; don't fill the system disk if it is offline.
mountpoint -q /mnt/network_share || exit 1
mkdir -p "$WAR1GUS_EXPERIMENTS/ai-training/runs"
RUN="$(mktemp -d "$WAR1GUS_EXPERIMENTS/ai-training/runs/phase3-XXXXXXXX")"
TRAIN_RUN="$RUN/train" REFINED_RUN="$RUN/refine" EVAL_RUN="$RUN/comparison"
julia --project=. competence.jl train "$DATA" "$ENGINE" "$AI_BINARY" \
  "$BASELINE" "$TRAIN_RUN"
julia --project=. competence.jl refine "$DATA" "$ENGINE" "$AI_BINARY" \
  "$BASELINE" "$REFINED_RUN" "$TRAIN_RUN"
julia --project=. competence.jl evaluate "$DATA" "$ENGINE" "$AI_BINARY" \
  "$TRAIN_RUN/candidate.jls" "$EVAL_RUN" "$REFINED_RUN/candidate.jls" "$LAUNCHER" 32000
zstd -dc "$EVAL_RUN/comparison.json.zst"
```

Training starts from a v10 PPO checkpoint. Eight teacher games produce the
first fit. Twelve further games hand control from that policy to the teacher
at different opening stages; only the teacher's verified corrections become
labels. Forty additional teacher games vary the openings. The final fit
starts again from the baseline using all 60 training games, never evaluation
decisions. `first.json.zst` and `candidate.json.zst` record corpus sources,
fit metrics and checkpoint hashes. The final fit uses `--normalize-inputs true`:
only training rows determine feature scales, which are folded into saved
encoder weights. Inference and PPO use the same state5 observations.

`refine` reuses those 60 game files in place. It collects 32 more openings
without roads, varying map size and worker count, then eight longer games
against the scripted AI. It fits all 100 games jointly from the original PPO
`$BASELINE` over 16 epochs, reducing the learning rate from 0.0015 to 0.00015.
The fit reads every productive decision and every third actor Wait per game;
the full labels remain available. To compare the first fit against the PPO
baseline instead, omit `refine` and evaluate `$BASELINE` against
`$TRAIN_RUN/candidate.jls`.

For **repeated fitting** without running the teacher again, create a replay
once from those two training directories. This also works with v7–v9 state5
collections; migrate the source PPO checkpoint separately. Use a fresh
destination for each refit:

```sh
julia --project=. competence.jl replay "$TRAIN_RUN" "$REFINED_RUN" "$RUN/replay"
julia --project=. competence.jl refit "$BASELINE" "$RUN/replay" "$RUN/refit"
julia --project=. competence.jl develop "$DATA" "$ENGINE" "$AI_BINARY" \
  "$RUN/refit/candidate.jls" "$RUN/dev"
```

`replay` reads only the 100 scheduled training games in order. It writes a
Zstandard stream of validated state5 words, selections, stage and command
labels, with game boundaries and a separate source and replay SHA-256
manifest. No model-specific features, engine logs or evaluation games go
into the replay. Keep the original reports and corpora as evidence. `refit`
checks the replay digest and applies the same joint fit as `refine`.
For alternative hyperparameters, pass `training.w1replay.zst` directly to
`offline_fit.jl`. `develop` plays twelve shorter, teacher-free games
(seeds 19940–19947 and 62376–62379, 10400 cycles) for model selection,
including four starts without a hall. Choose the candidate before the
paired evaluation; imitation accuracy alone is not a gameplay measure.
Fit reports include `nonwait_accuracy` and `nonwait_count` so repeated
Wait labels cannot hide missed orders.
`--wait-stride` reduces the number of stored actor Wait examples read by
`offline_fit.jl`; `--wait-share` sets the fraction sampled among actor choices
when both classes exist (0–1, default 0.5). The skirmish recipe uses a stride
of 12 and a share of 0.125. Neither setting changes the legal actions in play.

For a policy intended for **Solo Game**, start from a trained v10 checkpoint.
`skirmish` adds 24 worker-only openings (one or five workers, several resource
budgets) and eight reinforcement games against the scripted AI. The model
plays the opening in those eight games; only the teacher's verified orders
after the handoff become demonstrations. The fit reuses the existing replay
and writes just the new games to a separate `practice/` shard.

```sh
julia --project=. competence.jl skirmish "$DATA" "$ENGINE" "$AI_BINARY" \
  "$TRAINED" "$RUN/solo" "$RUN/replay"
julia --project=. competence.jl calibrate "$DATA" "$ENGINE" "$AI_BINARY" \
  "$RUN/solo/candidate.jls" "$RUN/levels" 10400
zstd -dc "$RUN/levels/calibration.json.zst"
```

For longer games, `finish` continues the trained skirmish checkpoint with
four full teacher matches against classic opponents and eight games with
a model-to-teacher handoff after 10,000–14,500 cycles. The new replay is
in `finishing/`. Pass the existing 100-game `replay/` and 32-game `practice/`
directories in that order. Both stay read-only.
If the model wins or loses before the scheduled handoff, the round retains
the audited, label-free episode under `-prefix-only` and replays that opening
once, handing off at half the observed terminal cycle. `sources.json.zst`
records both attempts. A failed audit, missing handoff or second early ending
still stops collection. Only the completed teacher game enters the replay.

```sh
julia --project=. competence.jl finish "$DATA" "$ENGINE" "$AI_BINARY" \
  "$SKIRMISH_CHECKPOINT" "$RUN/finish" "$REPLAY" "$PRACTICE"
julia --project=. competence.jl endgame "$DATA" "$ENGINE" "$AI_BINARY" \
  "$RUN/finish/candidate.jls" "$RUN/late-dev"
```

`finish` keeps previous games in training and holds out whole games from
the new shard, including every stage of each command. `fit.heldout_games`
lists one-based game numbers within the eligible games. For a standalone
multi-game replay use `offline_fit.jl --game-split true` after the three
positional paths. The default split remains by semantic stratum.

Reuse all three replay shards without launching the game or collecting any
more data. Use the same starting checkpoint, not the output of `finish`.
`refit` checks the compressed replay digests and rejects shared game hashes.

```sh
julia --project=. competence.jl refit "$SKIRMISH_CHECKPOINT" \
  "$REPLAY" "$PRACTICE" "$RUN/finish/finishing" "$RUN/late-refit"
```

To retain earlier opening skills, `finish` saves the midpoint between the
starting checkpoint and the fully fitted model. `fit.epochs` describes
the training run; `fit.output_heldout` scores the actual saved weights.
For a standalone fit, `--update-fraction` controls how far to move toward
the fitted weights (greater than 0 and at most 1; default 1). This changes
neither the checkpoint format nor the amount of work at inference.

For a separate full-update experiment, `--position-only true` fits without
seat number, elapsed cycles, total entity count, lifetime economy/combat
totals or last reward. The resulting
policy still sees the actual entities, current resources, forces, orders
and legal choices. No special inference mode is needed.

`endgame` is a teacher-free development screen: eight 24,000-cycle games
across both races, openings and opponents, separate from promotion matches.
Compare `progress.road_orders` and `progress.cancellations` alongside
victories and combat results. These count accepted orders, not completed
buildings or actual expenditure.

For **difficulty profiles**, use the checkpoint from `finish` to play 24
openings, expansions and sieges before handing control to the teacher.
`recover` writes only those new games. `profiles` trains offline, reserving
whole games from the new shard for validation. When the teacher waits and
a producer offers only a cancellation, the fit also learns to leave that
job running. The `backout` scores in `profiles.json.zst` measure these
inferred choices separately from the teacher's actual `decisions`.

```sh
julia --project=. competence.jl recover "$DATA" "$ENGINE" "$AI_BINARY" \
  "$FINISHED" "$RUN/recovery"
julia --project=. competence.jl profiles "$FINISHED" "$REPLAY" "$PRACTICE" \
  "$FINISHING" "$RUN/recovery/replay" "$RUN/profiles"
julia --project=. competence.jl calibrate "$DATA" "$ENGINE" "$AI_BINARY" \
  "$RUN/profiles/hard.jls" "$RUN/levels" 14400 \
  "$RUN/profiles/easy.jls" "$RUN/profiles/normal.jls"
```

For **settlement and construction training** use the three files in
`$PROFILES` (`easy.jls`, `normal.jls`, `hard.jls`). For an older
triplet, migrate each file to v10 first. `expand` collects 24 new games.
Hard plays the opening; only verified decisions after the teacher takes over
enter the replay. `economy` reuses the four earlier shards, reserves whole
games from the fifth for validation, and fits the shared economic decisions
without changing the three scoring heads. It distinguishes first connections
from extensions and unfinished farms and barracks from completed buildings.

```sh
julia --project=. competence.jl expand "$DATA" "$ENGINE" "$AI_BINARY" \
  "$PROFILES/hard.jls" "$RUN/expansion"
julia --project=. competence.jl economy "$PROFILES" "$REPLAY" "$PRACTICE" \
  "$FINISHING" "$RECOVERY" "$RUN/expansion/replay" "$RUN/economy"
julia --project=. competence.jl towns "$DATA" "$ENGINE" "$AI_BINARY" \
  "$RUN/economy/hard.jls" "$RUN/towns"
julia --project=. competence.jl calibrate "$DATA" "$ENGINE" "$AI_BINARY" \
  "$RUN/economy/hard.jls" "$RUN/economy-levels" 14400 \
  "$RUN/economy/easy.jls" "$RUN/economy/normal.jls"
julia --project=. export_skirmish.jl "$RUN/economy/hard.jls" "$RUN/skirmish.w1policy" \
  "$RUN/economy/easy.jls" "$RUN/economy/normal.jls"
```

`$RECOVERY` is the `recovery/replay` directory. `towns` benchmarks eight
separate 18,000-cycle games without a starting hall: each race starts with
one worker and five workers against both passive and classic opponents.
Run it again with the original Hard checkpoint and a different output
directory for a paired comparison. These games are not used for training.

`calibrate` compares all three levels on the same eight fixtures per level,
using the gameplay pacing code. Omit the Easy and Normal checkpoints to
measure pacing alone. Compare each profile's checkpoint digest, orders per
1000 cycles, recruits, kills, completed skill sets and wins. Successful
orders must respect the level's minimum interval. These games do not count
for promotion.
For individual `curriculum.jl evaluate --scenario match` runs use
`--difficulty easy|normal|hard`. With either evaluation or collection,
`--starting-hall 0 --starting-roads 0` starts all four players without a hall.

For **Hard against Classic**, `pressure` searches for a better balance
between further road spending and fighting. Hard learns how to score
halls with multiple nearby roads when construction is available but
recruitment is not. It also learns from teacher waits on producers offering
only a cancellation and nonattacking buildings offering only stand-ground.
No order is forced or prohibited. These inferred comparisons are counted
separately and never inserted into a replay.
The incumbent and five alternatives play against three Classic players
with no teacher, exploration or rendering. Each gets four 18,000-cycle
starts, the two roadless Classic `endgame` layouts at 24,000 cycles, and
the two standard Classic layouts extended to 48,000 cycles. These are
development games, not an independent win-rate estimate.

```sh
julia --project=. competence.jl pressure "$DATA" "$ENGINE" "$AI_BINARY" \
  "$RUN/economy/hard.jls" "$RUN/pressure" "$REPLAY" "$PRACTICE" \
  "$FINISHING" "$RECOVERY" "$RUN/expansion/replay"
for policy in economy pressure; do
  julia --project=. competence.jl classic "$DATA" "$ENGINE" "$AI_BINARY" \
    "$RUN/$policy/hard.jls" "$RUN/classic-$policy"
done
```

`pressure.json.zst` ranks the trials by wins with all five skills, fewer
defeats, more complete games, less order churn, fewer remaining enemy units
(including buildings) and faster wins, in that order. Churn counts cancellations
and consecutive stand-ground orders to the same actor. Ties keep the smaller
update. Only the selected `hard.jls` is retained, unchanged if the incumbent
wins. `classic` compares the two policies on eight separate 48,000-cycle
starts, one per race and seat. A process deadline is an error, not an
in-game timeout.
Recheck `towns`, `calibrate` and the regular paired evaluation before
exporting. Use the original Easy and Normal files alongside the new Hard
file; neither the shared weights nor the gameplay cooldowns change.

For **late-game troop deployment**, `siege` collects twelve more Classic
games. Hard plays until the handoff, then the teacher demonstrates decisions
on eight large roadless maps and four standard maps. `deploy` trains on
missed attacks when at least three troops were idle. The teacher chose
an idle attacker, but the model waited or chose an actor without an attack
option. Choosing another attacker is not a miss. Only Hard's reserve weights
change. This leaves early recruitment, action and target menus, and the
Easy and Normal policies untouched.

```sh
julia --project=. competence.jl siege "$DATA" "$ENGINE" "$AI_BINARY" \
  "$RUN/pressure/hard.jls" "$RUN/siege"
julia --project=. competence.jl deploy "$DATA" "$ENGINE" "$AI_BINARY" \
  "$RUN/pressure/hard.jls" "$RUN/deploy" "$REPLAY" "$PRACTICE" \
  "$FINISHING" "$RECOVERY" "$RUN/expansion/replay" "$RUN/siege/replay"
for policy in pressure deploy; do
  julia --project=. competence.jl fronts "$DATA" "$ENGINE" "$AI_BINARY" \
    "$RUN/$policy/hard.jls" "$RUN/fronts-$policy"
done
```

`deploy` compares the incumbent with progressively larger updates (1, 2, 4)
on ten 48,000-cycle starts, including both standard Classic `endgame` starts.
It stops at the first update that adds a complete victory without losing an
existing one, adding a defeat, losing a complete opening or increasing churn
on any start. The incumbent and that candidate then play eight separate
matches. Any such regression there keeps the original `hard.jls`, without
trying another update on those maps. `deploy.json.zst` records the trials,
the check and the selection. `fronts` uses eight further starts across
both map sizes, both races and all four seats. Compare the two `fronts`
runs and repeat `classic` and `calibrate` before exporting a new bundle.

**Storage:** `competence.jl` and `curriculum.jl --scenario match` use zstd
for reports, corpora, summaries and match logs. Live `.jls` checkpoints
stay in the binary format the game loads. Keep `capabilities.result.json.zst`
and `demonstrations.jsonl.zst`
together: an accepted label appears only in the corpus, with a numbered
reference in the report. `curriculum.jl repromote` checks the corpus digest
and restores event order before rescoring. The native transcript is compressed
as it arrives and discarded only after a successful report. Failed games
retain their transcript for diagnosis. Training streams the game files in
order without writing a combined dataset. Earlier uncompressed training
directories are also accepted. `zstd -dc FILE.zst` streams a file to stdout.

Evaluation freezes both policies. Each plays 16 games on eight held-out seeds
(47440–47447), each with the same seat and opponent on two starts: 64×64
with three workers and a road, and 128×128 with five workers and no road.
Each start covers both races, all four seats and both opponent types.
`baseline/results.json.zst` and `candidate/results.json.zst` link
to native reports. The independent `progress.gates` require both resource
deposits, two separate worker training completions, a finished farm and
barracks, a trained footman/grunt, and damage to an enemy from an explicit
attack. A command alone earns no credit. `complete` means all five in one
game. Timeouts are not wins. A separate tournament on the held-out
Middle Ground observer map plays each seat once against three frozen copies
of the other checkpoint, then reverses the policies on the identical schedule.
The generated `combat` totals include all native frontline births, kills
and razings; tournament `activity` counts production and combat across seats.
These diagnostics never replace an order-linked gate or a win.

`comparison.json.zst` marks a candidate eligible only after a complete victory for
each race against each opponent type, at least one complete victory on each
start, **and** a nonzero winning rate higher than the baseline's in the
reversed tournament. This is a minimum gameplay gate,
not a statistical strength estimate. No command installs a checkpoint, changes
the source policy, or promotes on imitation accuracy.

### Generated four-player match trajectories

`--scenario match` is a separate collection/evaluation path, not a capability
fixture. By default every seat starts with a normal completed town hall, three
workers, one neutral road near its hall, 2000 gold, 1000 wood, its own nearby
neutral mine and forest, and no seeded army or research. The seeded/reflected
64- or 128-tile map has four active computer players; the engine's native
free-for-all rule makes every pair hostile after map loading (a queued Lua
diplomacy request at map load is not enough). The selected seat uses
`war1gus-ai`; by default the other three use the existing native
`wc1-land-attack` AI, not teacher scripts or extra inference servers.
Both `collect` and `evaluate` with `--scenario match` use the engine's `-H`
simulation loop and require a matching zero-frame terminal receipt.
`--opponent-ai passive` binds all three nonselected seats to `wc1-passive`
instead. Its Lua script issues no orders, but native resource management,
construction and unit reactions can still occur. It is not a frozen model.
`--opponent-ai classic` remains the default; passive is rejected for all
other scenarios and modes. Race alternates by seat relative to the selected seat.
`--starting-workers` applies to all four forces. `--starting-roads 0` removes
all four initial neutral road units without changing road construction rules;
its default of 1 retains the original match opening and is the only setting
for other scenarios. `--gold` and `--wood` remain explicit overrides; all
existing fixture defaults and setup remain unchanged.

In **collect**, the teacher uses live harvest/cargo, supply and legal
construction state to assign fresh workers to missing resources and keep
footmen/grunts in production. With sufficient income, spare supply and troops
it can add a second barracks. Idle troops prioritize nearby threats and
enemy production buildings. These decisions only generate demonstrations;
they never choose the evaluated model's actions.
Ordinary buildings require a road-adjacent footprint;
when an affordable needed farm or barracks has none, the idle hall may extend
the road only at a native-legal site, then retry construction. It does not
seed forces, publish arbitrary cycle-triggered orders, remove Wait, or modify
the native candidate menu. In **evaluate**, no
teacher proposal/event hook is installed: the specified v10 checkpoint selects
actions greedily on the same generated setup. Both paths bind the selected
seat as local player and end on its non-wall elimination, native zero-opponent
victory, ordinary draw callback, or cycle timeout. The match report requires
an observed native receipt for all three starting opponents before accepting
any terminal result as complete. The recorded
`match_play.terminal_receipts`, `frontline_spawns`, `owned_combat_damage`,
each seat's native `end_stats`, and
per-opponent deposits/construction/spawns/position changes are observed
receipts, not synthetic capability proofs. `initial_context` records the four
actual starting rosters/resources, forest count and mine inventory, with each
map-configured AI type distinguished from measured opponent effects. For
collection, `collection.requested_opponent_ai_type` records the CLI selection
(`classic` or `passive`); neither field asserts actual opponent activity. Its
`starting_roster` records requested workers/neutral roads per force, observed
workers/halls/other forces and neutral road positions; mismatched native
openings make the match incomplete. Roads are neutral units, not owned by a
starting force. The 257 capability keys are unchanged. Only
accepted-teacher → native-publication → actual-effect checks admit
demonstrations; a train/attack proposal or a terminal outcome alone cannot
promote a training row. Attack and attack-ground proof requires an observed
native attack order followed by local-actor damage before the next accepted
native publication for that actor, even when the next attack reissues the
same target. A rejected publication does not end the current attack's proof
window. Re-promotion applies this attribution to original immutable
observations; it does not change model decisions or the native match.

For a fresh passive-opponent **training** match (not a heldout evaluation),
choose a new private output path and an unused collection checkpoint:

```sh
HOME="$PRIVATE_HOME" TMPDIR="$PRIVATE_HOME/tmp" julia --project=. curriculum.jl collect \
  --scenario match --opponent-ai passive --race human --seat 0 --seed 5601 \
  --size 128 --starting-workers 5 --starting-roads 0 \
  --gold 2000 --wood 1000 --cycles 24000 --prefix-cycles 0 \
  --runtime "$PRIVATE_RUNTIME" --checkpoint "$PRIVATE_CHECKPOINT_855994" \
  --engine "$PRIVATE_ENGINE" --binary "$PRIVATE_AI_BINARY" \
  --output "$NORMAL_ROOT/passive-human-seat0-seed5601"
```

For training-only recovery on an independently generated match, optionally add
`--prefix-cycles N` to **collect --scenario match** (integer `0 <= N < --cycles`;
default `0` retains the teacher-only collector). A positive threshold runs the
specified checkpoint through ordinary synchronous, read-only greedy model
inference until the first actor root at or after native cycle `N`. If the model
has a staged actor/action/target/coordinate selection in progress, it completes
that plan first; no staged selection, pending reply, native world resource,
terrain, unit or order is reset at takeover. The existing teacher then starts
at that root, possibly in the *same* native cycle. This is a recovery-state
training collector, **not** learned-policy evaluation: its native terminal
outcome includes both model and teacher play, and teacher-selected orders
must never be reported as actions the learned policy selected.

For example, with an independently generated map and frozen private checkpoint:

```sh
HOME="$PRIVATE_HOME" TMPDIR="$PRIVATE_HOME/tmp" julia --project=. curriculum.jl collect \
  --scenario match --race orc --seat 1 --seed 5406 \
  --size 128 --starting-workers 5 --starting-roads 0 --cycles 24000 \
  --prefix-cycles 320 \
  --runtime "$PRIVATE_RUNTIME" --checkpoint "$PRIVATE_V10" \
  --engine "$PRIVATE_ENGINE" --binary "$PRIVATE_AI_BINARY" \
  --output "$NORMAL_ROOT/prefix-orc-seat1-seed5406-cycle320"
```

Choose a new output directory and a threshold with time left for native
teacher effects. The `collection` report records actual valid model-step
receipts, the actor-root/pending-free handoff's event index, cycle, player and
origin, physical checkpoint SHA-256 before/after, actual native outcome and
the precise failure reason. `model_identity.checkpoint_used_for_inference`
reports actual valid model steps even when an early terminal or missing handoff
invalidates collection. An unreadable checkpoint, model unavailable, no valid
model step, missing/duplicate handoff, early terminal, failed greedy/terminal
model receipts, changed checkpoint or no post-handoff native-effect-backed
teacher chain cannot yield a successful hybrid corpus. Promotion excludes all
pre-handoff model actions/effects and mixed-stage teacher chains by event order,
not by excluding the entire handoff cycle. Prefix rows never become expert
labels. Re-promotion retains the same handoff boundary; `evaluate` remains
pure greedy model play and `--prefix-cycles 0` remains teacher-only.

Use **private** HOME, runtime, checkpoint and output paths. The extracted
runtime must not contain `heldout`, `goldrush`, or
`4-middle-ground-ai-observer` in its path for collect. Do not use any
heldout map, layout, saved state or model decision for training. Keep each
new match run apart from the complete capability corpus and do not overwrite
the existing 257-fixture reports. The command matrix below balances two
races and all four seats with independent layout/Lua seeds:

| Race | Seat | Seed |
| --- | ---: | ---: |
| human | 0 | 5301 |
| human | 1 | 5302 |
| human | 2 | 5303 |
| human | 3 | 5304 |
| orc | 0 | 5305 |
| orc | 1 | 5306 |
| orc | 2 | 5307 |
| orc | 3 | 5308 |

From `scripts/ai/war1gus`, with all environment variables pointing to
existing private paths and `$MATCH_ROOT` a new private directory:

```sh
: "${PRIVATE_HOME:?private HOME required}"
: "${PRIVATE_RUNTIME:?non-heldout extracted data required}"
: "${PRIVATE_ENGINE:?native Stratagus binary required}"
: "${PRIVATE_AI_BINARY:?compiled War1gusAI binary required}"
: "${PRIVATE_V10:?private compatible collection identity checkpoint required}"
: "${MATCH_EVAL_V10:?private checkpoint for independent greedy evaluation required}"
: "${MATCH_ROOT:?new private output directory required}"
for mode in collect evaluate; do
  for row in 'human 0 5301' 'human 1 5302' 'human 2 5303' 'human 3 5304' \
             'orc 0 5305' 'orc 1 5306' 'orc 2 5307' 'orc 3 5308'; do
    set -- $row
    race=$1 seat=$2 seed=$3
    checkpoint=$PRIVATE_V10
    if [ "$mode" = evaluate ]; then checkpoint=$MATCH_EVAL_V10; fi
    HOME="$PRIVATE_HOME" julia --project=. curriculum.jl "$mode" \
      --scenario match --race "$race" --seat "$seat" --seed "$seed" \
      --size 64 --starting-workers 3 --cycles 24000 \
      --runtime "$PRIVATE_RUNTIME" --checkpoint "$checkpoint" \
      --engine "$PRIVATE_ENGINE" --binary "$PRIVATE_AI_BINARY" \
      --output "$MATCH_ROOT/$mode-$race-seat$seat-seed$seed"
  done
done
```

For a separate, independently generated 128-tile **five-worker, no-initial-road**
opening distribution, first smoke the human seat 0 and orc seat 1 commands,
then collect the remaining six only if the four initial worker rosters and
zero road units are observed, both teacher and native opponents construct
roads and military, and actual combat effects appear. Do not use protected
heldout layouts or states. The default three-worker, 64-tile, one-road recipe
above remains unchanged. With a new `$NORMAL_ROOT` under private HOME:

| Race | Seat | Independent seed |
| --- | ---: | ---: |
| human | 0 | 5401 |
| human | 1 | 5402 |
| human | 2 | 5403 |
| human | 3 | 5404 |
| orc | 0 | 5405 |
| orc | 1 | 5406 |
| orc | 2 | 5407 |
| orc | 3 | 5408 |

```sh
: "${NORMAL_ROOT:?new private output directory required}"
for mode in collect evaluate; do
  for row in 'human 0 5401' 'human 1 5402' 'human 2 5403' 'human 3 5404' \
             'orc 0 5405' 'orc 1 5406' 'orc 2 5407' 'orc 3 5408'; do
    set -- $row
    race=$1 seat=$2 seed=$3
    checkpoint=$PRIVATE_V10
    if [ "$mode" = evaluate ]; then checkpoint=$MATCH_EVAL_V10; fi
    HOME="$PRIVATE_HOME" TMPDIR="$PRIVATE_HOME/tmp" julia --project=. curriculum.jl "$mode" \
      --scenario match --race "$race" --seat "$seat" --seed "$seed" \
      --size 128 --starting-workers 5 --starting-roads 0 --cycles 24000 \
      --runtime "$PRIVATE_RUNTIME" --checkpoint "$checkpoint" \
      --engine "$PRIVATE_ENGINE" --binary "$PRIVATE_AI_BINARY" \
      --output "$NORMAL_ROOT/$mode-$race-seat$seat-seed$seed"
  done
done
```

The larger map may lengthen travel even though mines and woods are nearby;
24,000 native cycles are an initial horizon supported by observed 64-tile
frontline spawning and damage at roughly cycles 5,300–6,200, not a guarantee
of combat or victory on 128 tiles. Extend based on native effect receipts if
needed, never wall-clock runtime. Greedy evaluation remains teacher-free and
must use a separately chosen checkpoint; its receipts and the 257-key
capability proof remain separate from teacher collection.

`--cycles 24000` is a **native-cycle horizon**, not a wall-clock target:
at the engine's nominal 30 game cycles/second this is about 13⅓ minutes
of simulated game time. It is not a promise of a win or of 13⅓ minutes
of real execution; the driver separately enforces a 1200-second launcher
deadline. Confirm a teacher smoke has completed, with genuine
`unit_spawn_effect` for footmen/grunts and (for combat claims)
`execution_damage`/enemy effects before scaling to eight runs. If 24000
cycles cannot expose sustained combat, choose a longer horizon from measured
gameplay rather than claiming a no-damage timeout succeeded. A timeout is
recorded as a timeout, never a win.
Inspect `capabilities.result.json.zst` for native publication, job, order
and damage receipts; `match_play` is a summary, not a replacement for
the causal proof in the events. Failed runs retain `engine.stdout.zst`.

The collection teacher completes a pending train/build/summon trial only from
the matching native producer/caster, product, owner, and (for spells) cast
receipt. A new unit can replace one that died before the next observation:
`command_effect.before` and `.after` report actual live counts and may therefore
be equal or lower despite a linked `unit_spawn_effect`. This releases the
producer without mistaking a different producer's unit for the pending job.
Missing an effect until `effect-timeout` retires that trial but does not
permanently blacklist the actor/product; the next attempt still requires the
ordinary native legality preflight. Rejected native publications and
structurally invalid construction sites retain their existing rejection gates.

Teacher collection is **not learned gameplay**. To compare actual improvement,
fit a *fresh destination* v10 checkpoint using completed effect-backed state5
rows (retaining the original corpus and reports), then run the same eight
`evaluate` settings for baseline and trained checkpoints in different output
directories. Compare wins versus native opponents, combat receipts, sustained
economy/production, and losses/timeouts per race/seat; retain the original
257-key capability evaluation separately. Limitations: the generated open
forest battlefield and native-opponent mix do not stand in for arbitrary maps
or humans; teacher world queries are more privileged than packed model state5
observations, so copied demonstrations need not generalize; an attack command
does not imply damage or victory; no match run proves complete capability
coverage. The protected heldout observer remains evaluation-only.

### Native saved-game cancellation and corpus re-promotion

Use a private extracted runtime, a private v10 checkpoint, and fresh result
directories for each run. Runtime overlay copies current source files but
excludes the installed `scripts/ai/war1gus` package: installed Julia bundles
and checkpoints are not copied. Supply the selected policy executable explicitly
with `--binary`; it remains outside the overlay. The same checkpoint can be
supplied to both modes; collection records its digest for audit but its
`model_identity` explicitly reports `selection: teacher` and
`checkpoint_used_for_inference: false`. Collection is **not** evidence that the
checkpoint learned cancellations.

```sh
: "${AI_ROOT:?Set AI_ROOT to scripts/ai/war1gus}"
: "${PRIVATE_RUNTIME:?Set PRIVATE_RUNTIME to a private extracted War1gus data directory}"
: "${PRIVATE_V10:?Set PRIVATE_V10 to a private v10 checkpoint}"
: "${PRIVATE_ENGINE:?Set PRIVATE_ENGINE to the native Stratagus executable}"
: "${PRIVATE_AI_BINARY:?Set PRIVATE_AI_BINARY to the War1gusAI executable}"
: "${PROOF_ROOT:?Set PROOF_ROOT to a private directory for new runs}"
julia --project="$AI_ROOT" "$AI_ROOT/curriculum.jl" collect --scenario cancellation \
  --race human --seat 0 --seed 41 --runtime "$PRIVATE_RUNTIME" \
  --checkpoint "$PRIVATE_V10" --engine "$PRIVATE_ENGINE" \
  --binary "$PRIVATE_AI_BINARY" --output "$PROOF_ROOT/human-collect"
julia --project="$AI_ROOT" "$AI_ROOT/curriculum.jl" evaluate --scenario cancellation \
  --race human --seat 0 --seed 41 --runtime "$PRIVATE_RUNTIME" \
  --checkpoint "$PRIVATE_V10" --engine "$PRIVATE_ENGINE" \
  --binary "$PRIVATE_AI_BINARY" --output "$PROOF_ROOT/human-evaluate"

```

Repeat collection for orc with a distinct output directory and `--race orc`;
use fresh paths for every run. The cancellation scenario starts a bounded native
preparation process using the teacher, pays for and advances active construction,
training, and research jobs, then saves them with the engine. A fresh process
invokes `StartSavedGame`; its `GameStarting` hook runs after native state
restoration, reinstalls the observer, and checks the player, actor slots,
resources, and worker containment against preparation. The budget is relative
to restored `GameCycle`, not cycle zero. Evaluate removes teacher hooks and
scripted publications before greedy checkpoint inference.

Strict collection proof ties each accepted publication to a native executed
`AiBatch` with matching player, sequence, actor, and verb, and to the actual
refund receipt for its job. It neither assumes fixed network lag nor credits
an unexecuted duplicate publication. Native human seed 4281 and orc seed 4282
teacher roundtrips passed: each had three cancellations, one publication and
one executed batch per cancellation, and six training rows (two staged
decisions per command). These establish the native teacher collection path,
not learned capability or use of all actions by the model. Only effect-linked
model publications in a model-only evaluation could establish learned
cancellation execution.

Re-score existing completed collection logs without overwriting the original
reports or demonstrations:

```sh
julia --project="$AI_ROOT" "$AI_ROOT/curriculum.jl" repromote \
  --reports "$PROOF_ROOT/human-collect/capabilities.result.json" \
            "$PROOF_ROOT/orc-collect/capabilities.result.json" \
  --output "$PROOF_ROOT/repromoted"
```

`repromote` requires distinct original run directories and a new output
directory; it writes independently promoted demonstrations and source hashes.
Compressed input reports yield compressed `demonstrations.jsonl.zst` and
`promotion.json.zst` outputs; plain reports retain their original format.
For native cancellation collections, re-promotion reuses the archived
`native_preparation.ready` and `native_execution.batches` receipts; missing or
incomplete cancellation context is rejected rather than inferred from refund
events alone. An executed batch must still match its publication and refund.
Research promotion requires an exact changed-`Allow` completion snapshot
attributed to the original actor/job **before** a successor publication; the
later periodic capability snapshot alone cannot assign the successor's
research to the earlier teacher decision. Completion still needs an actual
matching unit-stat change or a strict spell-unlock witness. Re-promotion
cannot turn teacher demonstrations into model success. Full-capability
coverage and improved learned gameplay remain unproved acceptance conditions;
evaluate the same checkpoint on held-out outcome and capability tests rather
than counting teacher effects.

Model-only **evaluation** can attribute a later 128-cycle `Allow=A→R`
snapshot to an earlier research publication when the original producer
entered research and visibly exited to idle before its next, different job.
The completed job must retain its actor identity and ownership, have no
executed cancellation or replacement, and have no unresolved competing
publication for the same upgrade before the snapshot. A prior attempt with
an observed research entry and matching native cancellation receipt does not
block a later retry.
Its original publication still
needs the matching unit-stat change or unchanged-precondition spell-unlock
witness. This does not relax the exact-completion rule for teacher promotion,
nor credit initial `Allow=R` setup, catalog availability, or a queued order.

For the model-only spell-unlock witness, evaluation records every eligible
caster/target pair while the upgrade is still `Allow=A`: an owned idle,
full-mana caster and an eligible nonbuilding unit target (or the caster's
position for position spells). An alternative pair qualifies only if its own
native publication preflight was false before `A→R`, then true afterward
with the same actor, target, and unchanged preconditions, mana, health,
execution count, and diagnostic-drop count. No actor or target is discovered
after unlock. This witness supplements, never replaces, the original
research actor's publication, native job entry, and exit evidence above.

### Focused native magic and owned controls

For a focused magic fixture, pass `--scenario magic --magic-spell SPELL`
with optional `--magic-preference manual|auto` (default `manual`) and
`--magic-actor UNIT` (for example `unit-medivh` for hero summons). The `auto`
preference requires a native `cast-auto` capability and invokes native
automatic target selection once; it is not a persistent autocast toggle.
Focused automatic-spell effects have been verified through native execution
and matching effect receipts, including invisibility on an ordinary allied
land unit using its AI-cast override and ordinary Lua ally flags (the old
air-unit-only exclusion no longer applies). This verifies fixture/native
execution, not learned spell selection or held-out gameplay improvement.

For a particular owned order use `--scenario control --control-key KEY`, where
`KEY` exactly matches an `owned_actor` key in the selected race's capability
roster; this flag is required only with `control`, and cross-race or unknown
keys are rejected. For example, collect and independently evaluate a human
trained actor's move opportunity with private paths:

```sh
julia --project="$AI_ROOT" "$AI_ROOT/curriculum.jl" collect --scenario control \
  --control-key human:owned-trained:unit-footman:move \
  --race human --seat 0 --seed 41 --runtime "$PRIVATE_RUNTIME" \
  --checkpoint "$PRIVATE_V10" --engine "$PRIVATE_ENGINE" \
  --binary "$PRIVATE_AI_BINARY" --output "$PROOF_ROOT/footman-control-collect"
julia --project="$AI_ROOT" "$AI_ROOT/curriculum.jl" evaluate --scenario control \
  --control-key human:owned-trained:unit-footman:move \
  --race human --seat 0 --seed 41 --runtime "$PRIVATE_RUNTIME" \
  --checkpoint "$PRIVATE_V10" --engine "$PRIVATE_ENGINE" \
  --binary "$PRIVATE_AI_BINARY" --output "$PROOF_ROOT/footman-control-evaluate"
```

Control preparation runs without a model server, makes a native save, then
restores that same opportunity for both collection and greedy read-only model
evaluation. Initially owned trained/hero roster actors are setup units:
`owned-trained` is a roster category, **not** proof they were produced.
Actual training and summoning have separate capability keys. Summoned actors
instead require a real paid native spell during preparation; the caster's
current mana is explicitly set to its native maximum and its requisite
`Allow=R` is installed before casting. For the orc owned `unit-the-dead`
move/stop controls, the map kills an enemy footman at the caster's actual
native cast target to provide a real corpse for `spell-raise-dead`; it never
spawns the owned summon as an initial unit. Neither natural mana regeneration
nor a learned summon is implied. Stop opportunities begin in an executed Move
order, or StandGround for immobile wounded Lothar. Preparation retains a
ready receipt, native save plus SHA-256, and preparation/engine logs; the
temporary runtime overlay and its replay data are removed after the run.
On restore, actor and order must match the receipt. Focused teacher
publications require native execution and matching effects for promotion;
focused Wait and selected-index-zero labels are discarded rather than made
negative examples. The full action menus and ordinary autoattack behavior
remain unchanged. Evaluation has no teacher commands after restore and
queries the selected greedy checkpoint; neither this fixture nor a promoted
teacher corpus demonstrates complete trained capability coverage.
Prepared-control evaluation also requires a model `end` request at the native
action sequence, terminal reward decomposition, read-only `episode_finalized`,
and `server_stop`; native timeout and exit status alone cannot prove that
terminal inference was recorded. The model child drains and closes its JSONL
writer before exit; `engine.model.jsonl` is written directly, not copied from
the temporary runtime.

## Julia tests

Run the standalone curriculum tests in `nix develop` without loading Flux or CUDA:

```sh
julia --project=. test/curriculum_tests.jl
```

The native save checks use `gzip`; teacher interaction tests use Lua 5.1.
These tests replay observations and exercise generated maps without launching Stratagus.

From this submodule directory, run the Julia suite on Windows or Linux:

```sh
julia --project=. -e "using Pkg; Pkg.test()"
```

The suite uses temporary files and the checked-in War1gus maps. It does not
require the game build, shell launcher, or a GPU.

## Build and play

Each repository has an independent flake for x86-64 Linux. Use Nix 2.27
or newer with `nix-command` and `flakes` enabled. To enable them just for
the current terminal:

```sh
export NIX_CONFIG="${NIX_CONFIG:-}
extra-experimental-features = nix-command flakes"
```

### War1gus: build and launch the game

Start in the **War1gus root**, not this AI directory. For a fresh checkout,
initialize the submodules once. Skip that step when working on uncommitted
submodule changes. Nix only sees files tracked by Git in each repository.

```sh
git submodule update --init --recursive
nix build
nix run
nix flake check
```

The default build provides `result/bin/war1gus` and `result/bin/war1tool`
with the matching Stratagus engine and packaged AI. Nothing is installed
system-wide and no build step updates branches or calls `sudo`. For the
first launch, select your original Warcraft `DATA.WAR` or compatible GOG
installer when prompted. Alternatively, run `nix run . -- /path/to/DATA.WAR`
to extract and exit, then `nix run` to play. Keep original and extracted
assets outside the checkout and Nix store.

The launcher refreshes the packaged Lua scripts and maps on subsequent
launches, preserving `scripts/wc1-config.lua`, extracted media and training
state. The default data directory is `$XDG_DATA_HOME/stratagus/data.War1gus`
(or `~/.local/share/stratagus/data.War1gus`). `WAR1GUS_DATA_DIR` overrides
the **sync destination** for an already extracted data set; use `-d` when
passing a custom data directory to the engine.

To build individual components from War1gus without replacing `result`:

```sh
nix build --no-link .#stratagus
nix build --no-link .#war1gus-ai
nix build --no-link .#launcher   # engine, launcher and extractor, no Julia build
nix run .#war1tool -- -h
```

### Stratagus: standalone engine

From the **Stratagus root** (`stratagus/` in War1gus):

```sh
nix build
nix flake check
nix run . -- -d /absolute/path/to/extracted-data
```

The engine needs a data directory containing `scripts/stratagus.lua`.
`result/bin` includes `stratagus`, `png2stratagus` and FreePats for MIDI.
`result/include` provides the launcher headers. A standalone engine build
uses its locked `third-party` input, not the local dependency checkout.

### Incremental C++ builds and CLion

From the **War1gus root**:

```sh
nix develop
cmake -S . -B build/nix -G Ninja -DCMAKE_BUILD_TYPE=Debug
cmake --build build/nix
build/nix/war1tool -V
```

With direnv installed, `direnv allow` in War1gus loads its shell automatically.
For engine development, start a separate terminal at the **Stratagus root**:

```sh
git submodule update --init third-party
nix develop
cmake -S . -B build-nix -G Ninja -DCMAKE_BUILD_TYPE=RelWithDebInfo
cmake --build build-nix --target stratagus png2stratagus
./build-nix/stratagus -d /absolute/path/to/extracted-data
```

Repeat the appropriate `cmake --build` command after edits. Use non-vendored
CMake defaults; the engine shell supplies `TIMIDITY_CFG`. For CLion, run
the following from each C++ repository root outside `nix develop`:

```sh
mkdir -p build
nix print-dev-env > build/clion-env.sh
nix develop -c bash -c 'type -P cmake ninja cc c++ gdb'
```

In **Settings → Build, Execution, Deployment → Toolchains**, create a
separate System toolchain for each project. Select `build/clion-env.sh`
under **Add environment → From file**. Set CMake, Ninja, C compiler, C++
compiler and GDB to the printed paths, not `/usr/bin` or bundled tools.
Choose that toolchain in a new Ninja CMake profile with a fresh build
directory, then reset the cache and reload. Regenerate the environment and
refresh the paths after dependency updates. For Stratagus, add `-d` and
the extracted data path to the run configuration. Use `nix run` from
War1gus for the complete game with the packaged AI and runtime sync.

### Dependency updates and local overrides

War1gus uses the checked-out flakes in `stratagus/` and `scripts/ai/war1gus/`.
Git submodule commits pin their sources; both follow the parent Nixpkgs
lock. Publish changes to each fork before publishing updated parent gitlinks.
Use `nix flake update nixpkgs` for an intentional toolchain update. When
changing Stratagus's `third-party` revision, update its URL in the engine
flake and run `nix flake lock` there and in the parent.

To try another checkout without editing the locks, from **War1gus**:

```sh
nix run --override-input stratagus path:/absolute/path/to/stratagus
nix run --override-input war1gus-ai path:/absolute/path/to/war1gus-ai
```

Once both forks publish their flakes, the parent can instead pin GitHub
directly: use `github:roryl23/stratagus/add-war1gus-ai` and
`github:roryl23/war1gus-ai/main` as the input URLs, remove
`self.submodules`, and run `nix flake lock` in War1gus.

### War1gusAI: standalone server

From the **War1gusAI root** (`scripts/ai/war1gus/` in War1gus), building
or running the server doesn't require the game, engine, GPU or game assets.

```sh
nix build
printf 'stop\n' | nix run . -- --host 127.0.0.1 --port 49871
nix flake check
nix develop
```

`nix build` creates `result/bin/War1gusAI`. `nix run` starts the same server;
a `stop` line or end of input shuts it down. The flake check exercises that
lifecycle with a temporary state directory. In `nix develop`, use `bash run.sh`
to run edited Julia sources without rebuilding the application. The shell
provides Julia, CMake, gzip, zstd and Lua 5.1. Julia writes development
caches to `.julia/` and reads packages from the same immutable depot as the
application build. The complete Julia test suite above also needs War1gus maps.

`nix build .#depot` fetches the pinned Julia 1.12.7 environment, including
the `Manifest.toml` dependencies and Linux artifacts. The first download is
large because it includes CUDA and Intel oneAPI. PackageCompiler then runs offline with a
generic x86-64 CPU target and CPU-only warmup. Changes to the model do not
refetch the depot. After a dependency update, refresh the depot hash in
`package.nix`: use `lib.fakeHash` for `outputHash`, build `.#depot`, then
replace it with the reported `got` hash. If a package is newer than the
pinned General registry snapshot, update its tree and fetch hash first.

The project selects CUDA 12.9 even on builders without a GPU. NVIDIA training
requires a compatible NVIDIA driver visible at runtime. AMDGPU.jl is optional
and not in the default manifest. To use it on a supported ROCm system, run
`julia --project=. -e 'using Pkg; Pkg.add("AMDGPU")'` in the development shell,
refresh the depot hash for the changed manifest and rebuild the application.

### Play and train with War1gus

When this repository is checked out as the War1gus AI submodule, run the game
from the enclosing repository as described [above](#war1gus-build-and-launch-the-game).
The coordinator requires a matching engine with the `simulation_end` benchmark
record, `-H` headless mode, and synchronous socket readiness.
Building the AI alone cannot upgrade the engine.

```sh
AI_ROOT=$PWD
WAR1GUS_ROOT=$(git rev-parse --show-superproject-working-tree)
test -n "$WAR1GUS_ROOT" || exit 1
(cd "$WAR1GUS_ROOT" && nix build && nix run)
```

For isolated native invocations, resolve the engine, runtime (`-d`), startup
script, AI binary, and checkpoint to absolute paths before changing the
engine's working directory to the War1gus root. Stratagus resolves native
resources relative to its current directory before processing `-d`; an
absolute `-d` alone does not repair a launch from an unrelated cwd.

Choose **Single Player Game → Solo Game** and select a learned AI level
instead of **Map Default**. The three levels share a v10 model but score
orders with different learned weights. After a successful order, Easy
waits 150 simulation cycles and Normal waits 60; Hard has no additional
delay. Resource costs, unit stats and legal actions are identical.
Map Default keeps the map's AI.

The opt-in `--skirmish=easy|normal|hard` server reads the bundled inference
weights, not your training state. `--skirmish` selects Hard. To try a single
model at every pace set `WAR1GUS_AI_CHECKPOINT` to a trusted, compatible
`.jls` file. An invalid override fails rather than substituting random weights.
To prepare a new bundle from `profiles`:

```sh
julia --project=. export_skirmish.jl "$RUN/profiles/hard.jls" NEW_FILE \
  "$RUN/profiles/easy.jls" "$RUN/profiles/normal.jls"
```

Each level has its own scoring vector and input weights for road density,
stand-ground, cancellation and idle reserves. The exporter rejects
differences in any other weights. Omit both trailing paths to bundle one
checkpoint at all three levels. Install the approved file
as `src/skirmish.w1policy` and rebuild the game and AI together. No
optimizer or training corpus is required at play time.

The coordinator uses `War1gusAI` next to `--launcher` in the War1gus
Nix build, falling back to `result/bin/War1gusAI` next to `rollout.lua` for
standalone builds. `curriculum.jl` defaults to this repository's
`result/bin/War1gusAI` and accepts `--binary` and `--engine`.
Set `WAR1GUS_AI_BINARY` to override the executable for all three. Rebuild
the server and launcher together before using the rollout coordinator.
The child process starts only when an AI player needs it and closes when the
game ends. `--train` enables online training; `--reset-train` deliberately
removes the selected checkpoint and its sibling league before training.

Training automatically selects a usable NVIDIA CUDA device first, then a
supported AMDGPU device, and uses the CPU if neither backend initializes
successfully. An installed package by itself does not imply that its GPU can
train: backend initialization failures fall back to CPU, but failures during
a selected GPU PPO update remain errors. Set
`WAR1GUS_AI_TRAIN_DEVICE=cpu` on the process starting the game or coordinator
to force CPU training even when a GPU is available. Other accepted values are
`auto` (the default), `cuda`, `amdgpu`, and `oneapi`; selecting an unavailable
backend falls back to CPU rather than selecting another GPU family. Direct
Julia callers can use the same names as symbols, for example
`create_trainer(mode=War1gusAI.MODE_TRAIN, training_device=:oneapi)`.
Normal inference and read-only evaluations always use the CPU.

Intel GPU training is opt-in. Set `WAR1GUS_AI_TRAIN_DEVICE=oneapi` on the game
or coordinator. The Linux build includes the Intel Level Zero compute runtime;
the user needs access to the GPU render node (`/dev/dri/renderD*`). Compare
steady-state `ppo_update.duration_ms` and collected steps per second against
`cpu` on the same workload before choosing a backend. The first GPU update
includes kernel compilation.

The `training_device_selected` log event records the requested and selected
backends and any initialization fallback reason; `ppo_update` records the
backend used for each completed update.

Normal play sends one nonblocking request per AI player at a time, advancing
the staged choice across responses while gameplay continues. A late response
is accepted only while its actor and target still exist; responses older than
499 cycles are discarded.
Only the multiplayer host runs the Julia policy. It queues each accepted
decision as an atomic network command batch; clients execute the same batch
without opening an AI connection. Replays execute recorded batches without
starting Julia. `--train`, `--reset-train`, `--league-train`, and
`--league-evaluate` retain synchronous decisions and terminal reward delivery.
The synchronous engine adapter waits for socket readiness instead of sleeping
between successful protocol stages; a stalled startup/connection has a bounded
120-second deadline and reports the endpoint on failure. This does not enable
asynchronous decisions during training.
For a command-line network lobby with two humans and one AI, pass `ai=1`
alongside `numplayers=2` in the server's `-G` options.

### Julia threads

The packaged `War1gusAI` launcher exports `JULIA_NUM_THREADS=2` when the
variable is unset, allowing network-facing inference and background PPO work
to make progress concurrently. An explicit environment value takes precedence;
for example:

```sh
JULIA_NUM_THREADS=4 "$AI_ROOT/result/bin/War1gusAI" --train
```

The packaged launcher and `run.sh` also default `OPENBLAS_NUM_THREADS=1` when
unset. The policy's small matrix operations otherwise incur unnecessary BLAS
thread-pool overhead. Set `OPENBLAS_NUM_THREADS` explicitly to override this
default; it is independent of the Julia threads used for request handling and
background PPO updates.

## Rollout training

The rollout coordinator runs unattended benchmark matches. For both `train`
and `evaluate`, choose one display mode:

- **`--headless`** runs the native offline simulation (`-H`) without a window,
  renderer, audio device, menu, or frame-rate synchronization. No display server
  or SDL dummy drivers are needed. The engine still uses the extracted game
  data, normal map scripts, pathfinding, visibility, combat and AI decisions.
- `--fast-forward` keeps graphics and audio but throttles display and input.
- Without either flag the benchmark renders normally.

Use a matching launcher and engine. Headless scenarios need a Lua
`CustomStartup` that starts a new offline map and stops it by trigger, not a
menu, saved game or network session. The bundled `rollout.lua` does this.
Changing display mode does not require a checkpoint reset.

Each match trains one mutable policy seat and samples frozen opponents from a
bounded snapshot league. Default map and child-seed schedules are reproducible.
In both modes, maps rotate in seeded order. Each map rotates through its own
shuffled computer-seat roster from the `.smp`
`DefinePlayerTypes` declaration, excluding explicit non-`war1gus-ai` assignments
in its `.sms` setup. Observer and absent seats are never scheduled. Unsupported
rosters and maps without eligible computer seats fail before checkpoint reset.
Training must use `--workers 1`, because its checkpoint and league are shared
mutable state. Unset `WAR1GUS_AI_READ_ONLY` before training; the coordinator
rejects a conflicting read-only setting before any reset.

Rollout loss and the AI's defeat reward use the same survival rule as engine
opponent counts: a player with no non-wall units is defeated even if owned walls
remain. A player still owning a non-wall unit is not eliminated by this rule.
After an opponent has been observed, eliminating all its non-wall units wins;
otherwise a surviving match reaches its configured cycle timeout.

The Linux coordinator reads `/proc/sys/net/ipv4/ip_local_port_range` and assigns
distinct non-ephemeral AI server ports (up to 20,000 matches). Separate run
roots spread their ports across the available range without changing map,
seed, or seat schedules. If the host exposes too few non-ephemeral ports for
the requested schedule, the run fails before launching matches. The coordinator
checks each port before launch and records `child_failure` if it is occupied.
If the server still fails to start or stops responding, synchronous training
and evaluation requests fail with the AI endpoint in the engine log after at
most 120 seconds, rather than blocking game cycles indefinitely.

`--wall-timeout-seconds` limits each match's elapsed launcher time, including
AI startup, to 7200 seconds (two hours) by default. Set a larger value if a
slow 18000-cycle match needs it. On expiry the coordinator kills the launcher
process group, including the Julia AI server and other descendants, reaps
the launcher, emits `child_timeout` with its log path, and continues the
remaining schedule. Failed matches make the coordinator exit nonzero.

When alternatives exist, training samples each AI seat from a 20% policy and
80% non-wait exploration mixture. While no hall exists, workers and first-hall
actions receive eight times the baseline exploration weight. Legal first-hall
sites within 12 tiles of a gold mine and no farther from their builder than
that builder's nearest mine plus eight tiles receive 32 times the baseline
weight; other legal sites remain selectable. Every other candidate also
retains nonzero probability, and the preference disappears when a hall
foundation exists. `wait` remains selectable. Only the mutable seat
contributes PPO trajectories, whose likelihoods and entropy use the exact
sampling mixture. Inference and league evaluation remain greedy.

For an isolated **experimental** training run, set
`WAR1GUS_AI_TRAIN_TEMPERATURE=20` on the launcher/coordinator process. Only the
mutable training seat then samples `softmax(candidate_scores / 20)`; its stored
behavior log probability, PPO likelihood ratio, and entropy all use that same
tempered policy. The temperature is validated as a finite positive number and
fixed when the trainer starts, including across background PPO updates. Leaving
the variable unset retains the original 20% policy / 80% weighted non-wait
mixture without changing checkpoint format. In league training, frozen
opponents **still use that original mixture** under both settings; only the
mutable seat changes. Normal inference and read-only league evaluation remain
greedy, including when the temperature variable is set; the separate
`--training-mixture` read-only diagnostic continues to sample the original
mixture, not the temperature policy. The coordinator freezes its selected
training temperature when parsing the run and records `action_selection` plus
numeric `training_temperature` on each `schedule` event; `trainer_seed`,
`league_configuration`, `decision_scores` (when verbose), and `ppo_update`
also expose the selected policy and/or temperature for auditing. Compare only
separately cloned copies of the same checkpoint, frozen opponent snapshot,
runtime, and explicit schedule; never train or sync against the installed
extracted data.

The controlled T=20 trial is **not recommended as the default** and its
checkpoint was **not promoted**. With the same starting checkpoint, frozen
opponent, engine, runtime, and explicit schedules (16 training matches per
arm, then eight greedy held-out matches per arm), the temperature arm learned
to choose non-wait in all 20 of 20 applicable saved states where the mixture
arm still chose wait. Across nine actor states, mean wait-minus-nonwait score
gap changed from 35.77 initially to 34.06 for the mixture arm and −3.59 for
T=20. This fixed the measured gradient/greedy-collapse mechanism but did
**not** produce deployable gameplay: both arms timed out in all eight greedy
held-out matches with no gathering, production, or kills. During training,
the mixture arm gathered 26,002 resources, trained 154 units, completed 72
buildings, and made 13 kills, versus 7,262 resources, 38 units, 15 buildings,
and four kills for T=20; the latter lost four training matches versus zero
for the mixture arm. Published build/stop actions in the temperature arm did
not result in completed production during held-out evaluation. The retained
trial measurements are in
`ai-training/temperature-experiment-iiY9ApEX/results.json`. The opt-in
remains solely for reproducibility; the original mixture stays the default.

The coordinator treats `--data-dir` as an extracted template. It copies the
runtime once per invocation to a temporary directory, then refreshes source
Lua and maps there with CMake before validating maps or resetting a checkpoint.
Allow space for one copy in `TMPDIR` outside the checkout. The launcher uses
this copy, not the installed runtime, and each match has isolated preferences.
Use relative map names to select maps in the synchronized copy.

Set the War1gus data directory for your installation, then start a fresh
coordinator run with the Forest observer map. The checkpoint and its sibling
league are persistent mutable training state; `mktemp` creates a fresh unique
`<run-id>` state and output directory beneath `ai-training/runs/` for each
coordinator invocation.

```sh
WAR1GUS_DATA_DIR="$HOME/.local/share/stratagus/data.War1gus"
: "${WAR1GUS_EXPERIMENTS:?Set WAR1GUS_EXPERIMENTS to the mounted experiment root}"
mkdir -p "$WAR1GUS_EXPERIMENTS/ai-training/runs"
TRAIN_RUN_DIR="$(mktemp -d "$WAR1GUS_EXPERIMENTS/ai-training/runs/$(date -u +%Y%m%dT%H%M%S)-XXXXXX")"

julia --project="$AI_ROOT" "$AI_ROOT/orchestrate.jl" train \
  --launcher "$WAR1GUS_ROOT/result/bin/war1gus" \
  --data-dir "$WAR1GUS_DATA_DIR" \
  --rollout-config "$AI_ROOT/rollout.lua" \
  --map 'maps/Forest1AI-Observer(3).smp' \
  --matches 100 --workers 1 --timeout-cycles 18000 \
  --wall-timeout-seconds 7200 --seed 1 \
  --state-root "$TRAIN_RUN_DIR" \
  --checkpoint "$WAR1GUS_EXPERIMENTS/ai-training/checkpoint.jls" \
  --output "$TRAIN_RUN_DIR/train.jsonl"
```

This example intentionally omits `--reset`. That continues the model,
optimizer, and checkpoint-sibling `league/` state from
`$WAR1GUS_EXPERIMENTS/ai-training`, but it does **not** resume an interrupted coordinator
schedule or its individual matches. A fresh run directory preserves every
prior coordinator stream and match log. Reusing a run root or output path
fails instead of truncating existing artifacts; create a new run directory.

Use `--reset` only when intentionally discarding the selected checkpoint and
league; it requires an explicit `--checkpoint` and removes that checkpoint and
its sibling `league/` directory.

## Evaluation

Evaluation does not update the selected checkpoint or opponent snapshot. Pin
**both** `--checkpoint` and `--league-snapshot` to immutable files for a
controlled comparison; the snapshot prevents league drift. Keep pinned
opponents outside the writable training league. Use a fresh run directory
for each checkpoint or variant. Evaluation
reports per-map outcomes, win rate, elimination time, exact production and loss
counts, resource totals, and combat/asset efficiencies in its JSON Lines output.

By default, evaluation uses the policy's greedy action, not training's 80%
exploration mixture. A map with preplaced workers and town halls can still
remain idle when the policy ranks `wait` first; that is a deployable-policy
failure, not a reason to count exploratory training wins as held-out wins.
Add `--training-mixture` to `orchestrate.jl evaluate` only for a **read-only
exploratory diagnostic**: both the evaluated player and frozen opponents use
the same 80% training-mixture sampler (sampling non-wait actions 80% of the
time). It never trains or writes a checkpoint or snapshot. Its outcomes are
not evidence of a learned deterministic/deployment policy. Coordinator
schedule records and evaluation aggregates label `action_selection` as
`training_mixture` or `greedy`; compare results only within the same mode.

For matched comparisons, write a UTF-8 TSV schedule with an exact
`map<TAB>train_player<TAB>seed` header (literal tab separators) and one row per
match in launch order. Map names must exactly match a selected `--held-out-map`
(for training, a selected `--map`); seats must be eligible computer seats on
that map, and seeds must be distinct positive Int32 integers. There must be
exactly `--matches` rows. `--schedule FILE` works with both `evaluate` and
`train`; generated scheduling remains the default when it is omitted.
`--seed` remains required for the CLI but does not affect an explicit schedule.
The same schedule and run-root path generate the same match IDs, child seeds,
map/seat assignments, and ports regardless of checkpoint or worker order.
Use fresh, distinct run roots in practice; root-dependent ports may then differ.

This example covers all four trainable seats of a held-out observer map.
Choose the same schedule, opponent file, cycle limit, launcher, and runtime
version for each checkpoint being compared:

```sh
WAR1GUS_DATA_DIR="$HOME/.local/share/stratagus/data.War1gus"
: "${EVAL_CHECKPOINT:?Set EVAL_CHECKPOINT to an immutable checkpoint copy}"
: "${EVAL_OPPONENT:?Set EVAL_OPPONENT to an immutable opponent snapshot}"
: "${WAR1GUS_EXPERIMENTS:?Set WAR1GUS_EXPERIMENTS to the mounted experiment root}"
mkdir -p "$WAR1GUS_EXPERIMENTS/ai-evaluation/runs"
EVALUATION_RUN_DIR="$(mktemp -d "$WAR1GUS_EXPERIMENTS/ai-evaluation/runs/$(date -u +%Y%m%dT%H%M%S)-XXXXXX")"
printf 'map\ttrain_player\tseed\n%s\t0\t904001\n%s\t1\t904002\n%s\t2\t904003\n%s\t3\t904004\n%s\t0\t904101\n%s\t1\t904102\n%s\t2\t904103\n%s\t3\t904104\n' \
  'maps/4-middle-ground-AI-Observer(5).smp' \
  'maps/4-middle-ground-AI-Observer(5).smp' \
  'maps/4-middle-ground-AI-Observer(5).smp' \
  'maps/4-middle-ground-AI-Observer(5).smp' \
  'maps/4-middle-ground-AI-Observer(5).smp' \
  'maps/4-middle-ground-AI-Observer(5).smp' \
  'maps/4-middle-ground-AI-Observer(5).smp' \
  'maps/4-middle-ground-AI-Observer(5).smp' > "$EVALUATION_RUN_DIR/schedule.tsv"

julia --project="$AI_ROOT" "$AI_ROOT/orchestrate.jl" evaluate --fast-forward \
  --launcher "$WAR1GUS_ROOT/result/bin/war1gus" \
  --data-dir "$WAR1GUS_DATA_DIR" \
  --rollout-config "$AI_ROOT/rollout.lua" \
  --held-out-map 'maps/4-middle-ground-AI-Observer(5).smp' \
  --schedule "$EVALUATION_RUN_DIR/schedule.tsv" \
  --matches 8 --workers 4 --timeout-cycles 180000 \
  --wall-timeout-seconds 7200 --seed 2 \
  --state-root "$EVALUATION_RUN_DIR" \
  --checkpoint "$EVAL_CHECKPOINT" \
  --league-snapshot "$EVAL_OPPONENT" \
  --output "$EVALUATION_RUN_DIR/evaluate.jsonl"
```
The command above measures the default **greedy** deployment policy. For a
separate exploratory diagnostic on a fresh run root,
repeat it with `--training-mixture` after `evaluate` and a distinct JSONL
output; never combine its outcomes with greedy evaluation.

For phase/seat comparisons, add rows covering each selected map and each
eligible seat at each phase, keeping the opponent snapshot and seed for a
given row fixed across checkpoints. Run each checkpoint with its own cloned
data and fresh state/output root, passing the **same TSV file**. Training
ablations can likewise use explicit schedules with the same child seeds and
seats, changing only the intended map treatment; start each isolated run
from its own copy of the same checkpoint and pinned opponent snapshot.

For a short pipeline check, use `--headless` and `WAR1GUS_AI_TRAIN_DEVICE=cpu`.
Train two matches against fresh state, then evaluate that checkpoint against the initial league
snapshot on a fixed, seat-balanced schedule. The second match's
`checkpoint_before_sha256` and `updates_before` must match the first match's
`checkpoint_after_sha256` and `updates_after`. A short timeout can verify
restoration and throughput, not strategic skill.

For a parity check, replay the same greedy evaluation schedule and pinned
policies with and without `--headless`. Compare each terminal result and
`match_complete.performance.sync_hash` and `sync_seed` (the engine's end-of-game
synchronization hash and RNG state). `frames` must be zero headless.
`simulation_ms` measures the game loop including AI calls; `cycles_per_second`
uses the entire match wall time. Asynchronous PPO updates can finish at
different cycles, so independent training runs need not agree.

`rollout_terminal` reports `produced_units` (successful training completions),
`completed_buildings` (finished construction), `lost_units`, and
`lost_buildings` (actual deaths/destructions). These per-game cumulative counts
exclude map-start assets, ownership transfers, and walls. The aggregate
`total_production` sums the first two and `own_losses` sums the latter two;
`asset_efficiency` divides kills plus razings by `own_losses`, and
`combat_efficiency` divides kills by `own_losses` (zero if no own losses).
The older `total_units`/`total_buildings` fields are ownership totals, not
production counts; surviving `units`/`buildings` cannot reconstruct true losses.

## Rewards and logs

Enemy progress rewards only actual enemy HP damage credited to this player,
weighted by the target non-wall unit or building's gold-plus-wood cost divided
by its maximum HP. The per-player cumulative asset-cost damage counter is
available as `GetPlayerData(playerIndex, "TotalEnemyAssetDamage")` (in asset-cost
units, with 1/1024 precision). Progress retains the existing
`600 / initialEnemyAsset` scale. Other players' damage, shield-only hits, and
overkill earn no HP-damage progress; a credited lethal hit includes the target's
remaining HP. Enemy healing or rebuilding no longer subtracts asset progress.
Older reward books initialize the damage observation when first read.
Gathering earns +1 per 100 combined gold and wood gathered, measured from
cumulative player resource counters relative to the first tracked observation;
the reward is the difference between successive whole-hundred scores, so
small gains accumulate without an initial windfall. Counter drops are treated
as resets, not negative gathering. Each increase in cumulative kills earns +10
per kill, and each increase in cumulative razings earns +50 per razing; counter
drops do not earn rewards. These positive event rewards share the existing
`enemy_progress` reward-component header and log field for protocol
compatibility, rather than appearing as separate components.
Own asset loss and elapsed-time buckets remain negative, and victory or defeat
adds the terminal reward component. An engine-rejected published order adds
`-5` to the next actor-stage reward; expired responses do not incur this penalty.
Intermediate selections receive deferred credit, not an immediate reward.
These shaping rewards do not guarantee that farming resources or combat is
more profitable than winning.
Compact logs report errors, server lifecycle, trainer and league configuration,
league assignments, snapshots, episode finalization, and PPO worker
scheduling/completion information, including low-frequency queue and timing
fields. Gradient work and periodic
checkpoint or league-snapshot file I/O run in that worker rather than on the
request-response path; gameplay continues with the most recently published
policy during an update. `WAR1GUS_AI_VERBOSE_LOG=1` also emits high-frequency
diagnostics: Julia `network_request`, `network_response`,
`decision_scores` (candidate scores, kinds, preferences, bootstrap scores,
selected index, policy generation, and whether the decision is collectable),
`reward_decomposition`, complete `training_sample` events, and per-collected-step
`credit_assignment` records (selected candidate kind/action, reward, old value,
raw and normalized GAE advantage, terminal flag, fragment step/length and
bootstrap value), plus Lua reward, action, `war1gus-ai.publish` command-verb, and
`war1gus-ai.outcomes` records. At each actor-stage observation, `war1gus-ai.outcomes`
reports `player`, `observation_cycle` (`GameCycle`), cumulative
`total_resources_gold`/`total_resources_wood` (`TotalResources` deposited gold
and wood), `trained_units` (`TrainedUnits`), `completed_buildings`
(`CompletedBuildings`), `total_kills`, `total_razings`, and
`total_enemy_asset_damage`. Training and construction counts reflect completed
production, not merely requested commands. A Lua `wait` marked `accepted` ends
the selection stage without publishing an order; `published=true` reports order
submission, not its later execution or a completed resource deposit, unit, or
building.

`credit_assignment` records the PPO advantage assigned to each collected
decision, including its player, `game_cycle`, and the trajectory-fragment
boundary and bootstrap value used for that advantage. Compare its cycle to the
`observation_cycle` in `war1gus-ai.outcomes` for the same player, then follow
later outcomes to observe deposits, production, and combat; neither an accepted
selection nor a published order alone establishes that these outcomes occurred.

The JSONL writer swaps two reusable queue buffers under the queue lock, then
writes and flushes each batch off-lock before recycling its buffer. Event
serialization also stays outside that lock; shutdown closes queue admission
before draining accepted events.

Full `training_sample` records are diagnostics, not a training-data format.
Separate opt-in `war1gus-ai.demonstration` events carry packed state and
selected catalog index for the explicit offline fitter. PPO still trains from
bounded in-memory trajectory batches; exactly one update may be in flight.
Online checkpoints persist PPO state; ordinary gameplay JSONL logs are not
replayed automatically for training.

For coordinator runs, live files are under that invocation's run directory:

- The coordinator stream is
  `$WAR1GUS_EXPERIMENTS/ai-training/runs/<run-id>/train.jsonl` or
  `$WAR1GUS_EXPERIMENTS/ai-evaluation/runs/<run-id>/evaluate.jsonl`. It contains the
  schedule and match results, not copied child event streams.
- Each match has
  `$WAR1GUS_EXPERIMENTS/ai-training/runs/<run-id>/matches/<match-id>/ai.jsonl` (or the
  equivalent evaluation path) for AI JSON events.
- Each match's `launcher.log` receives child launcher output. A successful
  match requires a native terminal result, a matching model configuration,
  decisions and finalization for each AI session, and clean server shutdown.
  Training must persist completed PPO updates. Evaluation must leave the
  checkpoint unchanged. A failed run exits nonzero; do not compare an
  `evaluation_aggregate` with `complete=false` to a complete schedule.
- `training_record` and `evaluation_record` contain native outcomes.
  `match_complete.performance` reports wall time from launch through shutdown,
  startup time to AI server readiness, cycles and all-seat decisions per wall
  second, learner decisions, collected/discarded steps, PPO update timing,
  update counts and checkpoint hashes. `episode_finalized.trained` means the
  seat submitted steps, not that it received terminal credit. See
  `terminal_collected` separately: an update in flight can exclude the last
  decision. `collected_steps_per_second` counts only steps in completed updates.

To follow logs for training match directories that already exist, run:

```sh
tail -q -f "$WAR1GUS_EXPERIMENTS"/ai-training/runs/*/matches/*/ai.jsonl \
  "$WAR1GUS_EXPERIMENTS"/ai-training/runs/*/matches/*/launcher.log
```

The shell expands this glob before `tail` starts, so it sees only match
directories that exist when invoked; re-run it to include later matches. For a
direct, non-coordinated AI launch, set `WAR1GUS_AI_LOG_PATH` to choose the JSON
log file. When it is set, Julia writes events only to that file and does not
mirror them to stdout; otherwise the packaged application logs to
`$XDG_STATE_HOME/war1gus/War1gusAI.log` (default
`~/.local/state/war1gus/War1gusAI.log`) and mirrors events to stdout.
