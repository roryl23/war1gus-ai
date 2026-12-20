# Bind a proof to the actual publication object. Variants are new events, not
# mutations of a publication already present in the stream.
evidence_variant(event; changes...) = merge(event, obj(; changes...))

function model_research_job_events()
    key = "human:research:upgrade-human-CatapultAmmo1"
    job = obj(type="war1gus-ai.publish", published=true, cycle=62, sequence=12, actor=6,
              actor_ident="unit-human-blacksmith", player=0, verb="research",
              argument_value="upgrade-human-CatapultAmmo1", actor_current_action=1)
    entry = obj(type="order_effect", cycle=65, actor=6, before_action=1, after_action=12)
    leave = obj(type="order_effect", cycle=4260, actor=6, before_action=12, after_action=1)
    successor = evidence_variant(job; cycle=4267, sequence=853, argument_value="upgrade-human-LightArmor1")
    next_entry = evidence_variant(entry; cycle=4270)
    allow = obj(type="capability_effect", key=key, cycle=4352, before="A", after="R")
    stat = obj(type="research_stat_effect", key=key, cycle=4352, actor=13,
               field="PiercingDamage", before=0, after=20)
    witness = obj(type="unit_effect", cycle=4352, target=13, owner=0,
                  field="PiercingDamage", before=0, after=20)
    key, [job, entry, leave, successor, next_entry, witness, stat, allow]
end

@testset "Curriculum evidence gates" begin
    mktempdir() do dir
        output = joinpath(dir, "report.json")
        evaluate(events; kwargs...) = C.report(events, "human", "evaluate", output; kwargs...)
        collect_report(events; kwargs...) = C.report(events, "human", "collect", output; kwargs...)
        variant = evidence_variant

        @testset "First hall requires spending and a completed hall: $race" for (race, roster) in MANIFEST["normal_races"]
            foundation = roster["first_hall"]
            key = "$race:build-at:$foundation"
            events = [
                obj(type="war1gus-ai.publish", published=true, verb="build-at", argument_type=foundation,
                    argument_x=17, argument_y=19, actor=28, player=0, cycle=128),
                obj(type="order_effect", actor=28, cycle=129, before_action=1, after_action=17),
                obj(type="construction_start_effect", actor=28, unit=70, ident=foundation, x=17, y=19, cycle=129),
                obj(type="unit_spawn_effect", actor=-1, unit=70, owner=0, ident=foundation, x=17, y=19, cycle=130),
                obj(type="unit_effect", target=70, field="Ident", before=foundation,
                    after="unit-$race-town-hall", cycle=131),
            ]
            @test key in C.report(events, race, "evaluate", output)["uncovered"]
            insert!(events, 2, obj(type="resource_spend", cycle=129))
            @test key in C.report(events, race, "evaluate", output)["proved"]
        end

        @testset "Road requires spending and a neutral unit at the published site" begin
            key = "human:build-at:unit-road"
            publication = obj(type="war1gus-ai.publish", published=true, cycle=128, actor=28,
                              verb="build-at", argument_type="unit-road", argument_x=17, argument_y=19)
            worker = obj(type="order_effect", actor=28, cycle=129, before_action=1, after_action=17)
            effect = obj(type="terrain_effect", key=key, attempt_cycle=128, cycle=256,
                         x=17, y=19, before=0, after=1)
            spend = obj(type="resource_spend", cycle=192)
            start = obj(type="construction_start_effect", actor=28, unit=70, ident="unit-road",
                        x=17, y=19, cycle=129)
            spawn = obj(type="unit_spawn_effect", actor=-1, unit=70, owner=15, ident="unit-road",
                        x=17, y=19, cycle=200)
            misplaced = variant(spawn; x=18)
            @test key in evaluate([publication, worker, effect, start, spawn])["uncovered"]
            @test key in evaluate([publication, worker, spend, start, misplaced])["uncovered"]
            @test key in collect_report([publication, worker, effect, spend, start, spawn])["proved"]
            attempt = obj(type="teacher_attempt", accepted=true, cycle=120, attempt_cycle=120,
                          attempt_id="road", actor=28, verb="build-at")
            issued = obj(type="teacher_publication", accepted=true, cycle=128, attempt_cycle=120,
                         attempt_id="road", demonstration_id="road", actor=28, verb="build-at")
            labels = [demonstration(120, "road"), demonstration(124, "road")]
            corpus = joinpath(dir, "road.jsonl")
            staged = [attempt, publication, issued, worker, spend, start]
            @test C.promote_corpus([staged..., misplaced, effect, labels...], corpus) == 0
            @test C.promote_corpus([staged..., spawn, effect, labels...], corpus) == 2
        end

        @testset "Attack damage must link the published actor and target" begin
            key = "human:owned-trained:unit-footman:attack"
            publication = obj(type="war1gus-ai.publish", published=true, verb="attack", cycle=128,
                              actor=7, actor_ident="unit-footman", argument_target=31)
            order = obj(type="order_effect", cycle=129, actor=7, ident="unit-footman",
                        before_action=1, after_action=6)
            hit = obj(type="execution_damage", cycle=140, actor=8, target=31, amount=5)
            @test key in evaluate([publication, order, hit])["uncovered"]
            @test key in evaluate([publication, order, variant(hit; actor=7, target=32)])["uncovered"]
            events = [publication, order, variant(hit; actor=7)]
            @test key in evaluate(events)["proved"]
            dropped = obj(type="execution_dropped", cycle=141, count=1)
            @test key in evaluate([events..., dropped])["uncovered"]
        end

        @testset "Only accepted native orders supersede attack proof" begin
            key = "human:owned-trained:unit-footman:attack"
            attack = obj(type="war1gus-ai.publish", published=true, cycle=100, player=0,
                         actor=7, actor_ident="unit-footman", verb="attack", argument_target=31)
            entry = obj(type="order_effect", cycle=101, actor=7, before_action=1, after_action=6)
            reissue = variant(attack; cycle=120)
            leave = obj(type="order_effect", cycle=118, actor=7, before_action=6, after_action=1)
            second_entry = variant(entry; cycle=121)
            hit = obj(type="execution_damage", cycle=140, actor=7, target=31, amount=5)
            proved(events, publication) = key in C.report(events, "human", "collect", nothing;
                                                           publication_event=publication)["proved"]
            # A same-action reissue has no observed 6 -> 6 entry to claim a hit.
            @test !proved([attack, entry, reissue, hit], attack)
            @test !proved([attack, entry, reissue, hit], reissue)
            events = [attack, entry, leave, reissue, second_entry, hit]
            @test !proved(events, attack)
            @test proved(events, reissue)
            stop = variant(reissue; verb="stop")
            @test !proved([attack, entry, stop, variant(leave; cycle=121), hit], attack)
            @test proved([attack, entry, variant(stop; published=false), hit], attack)
            @test !proved([attack, entry, variant(reissue; argument_target=32), hit], attack)
        end

        @testset "Damage spells exclude attacks and competing damage spells" begin
            key = "human:cast:spell-rain-of-fire"
            publication = obj(type="war1gus-ai.publish", published=true, verb="cast-position",
                              cycle=128, actor=7, player=0, actor_current_action=1,
                              argument_spell="spell-rain-of-fire", argument_x=20, argument_y=20)
            spell = obj(type="execution_spell", cycle=130, actor=7, target=-1,
                        spell="spell-rain-of-fire", x=20, y=20, automatic=false)
            damage = obj(type="execution_damage", cycle=131, actor=7, target=31, amount=5, x=21, y=20)
            affected = obj(type="unit_effect", cycle=132, target=31, owner=2,
                           field="HitPoints", before=20, after=15)
            events = [publication, spell, damage, affected]
            @test key in evaluate(events)["proved"]
            attack = obj(type="order_effect", cycle=129, actor=7, after_action=6)
            @test key in evaluate([events..., attack])["uncovered"]
            hail = variant(spell; spell="spell-hail", cycle=129)
            @test key in evaluate([events..., hail])["uncovered"]
            freeze = variant(spell; spell="spell-freeze", cycle=120)
            @test key in evaluate([freeze, events...])["proved"]
            @test key in evaluate([variant(hail; cycle=100), events...])["uncovered"]
        end

        @testset "Autocast requires automatic execution and a changed target" begin
            key = "human:cast-auto:spell-slow"
            publication = obj(type="war1gus-ai.publish", published=true, verb="cast-auto",
                              cycle=128, actor=72, player=0, argument_value="spell-slow")
            execution = obj(type="execution_spell", cycle=130, actor=72, target=31,
                            spell="spell-slow", automatic=false)
            automatic = variant(execution; automatic=true)
            effect = obj(type="unit_effect", cycle=132, target=31, owner=2, field="Slow", before=0, after=800)
            @test key in evaluate([publication, execution, effect])["uncovered"]
            @test key in evaluate([publication, automatic])["uncovered"]
            @test key in evaluate([publication, automatic, effect])["proved"]
        end

        @testset "Research requires changed stats or native spell availability" begin
            stat_key = "human:research:upgrade-sword1"
            research = obj(type="war1gus-ai.publish", published=true, cycle=128, actor=9,
                           player=0, verb="research", argument_value="upgrade-sword1")
            completed = obj(type="capability_effect", key=stat_key, before="A", after="R", cycle=200)
            stat = obj(type="research_stat_effect", key=stat_key, field="PiercingDamage",
                       actor=7, before=2, after=3, cycle=200)
            working = obj(type="order_effect", cycle=129, actor=9, before_action=1, after_action=12)
            observed = obj(type="unit_effect", cycle=200, target=7, owner=0,
                           field="PiercingDamage", before=2, after=3)
            @test stat_key in evaluate([research, working, completed])["uncovered"]
            @test stat_key in evaluate([research, working, completed, stat])["uncovered"]
            @test stat_key in evaluate([research, working, completed, stat, observed])["proved"]

            spell_key = "human:research:upgrade-freeze"
            freeze = variant(research; argument_value="upgrade-freeze")
            unlocked = variant(completed; key=spell_key)
            cast = obj(type="war1gus-ai.publish", published=true, cycle=220, actor=14, player=0,
                       verb="cast-unit", argument_spell="spell-freeze", argument_target=31)
            execution = obj(type="execution_spell", cycle=221, actor=14, target=31,
                            spell="spell-freeze", automatic=false)
            effect = obj(type="unit_effect", cycle=230, target=31, owner=2, field="Slow", before=0, after=800)
            events = [freeze, working, unlocked, cast, execution]
            @test spell_key in evaluate(events)["uncovered"]
            push!(events, effect)
            cast_proof = evaluate(events)
            @test "human:cast:spell-freeze" in cast_proof["proved"]
            @test spell_key in cast_proof["uncovered"]
            unchanged = "actor14:unit-sorceress:full-mana;target31:enemy:Slow0"
            unlock = obj(type="research_spell_availability_effect", key=spell_key,
                         upgrade="upgrade-freeze", spell="spell-freeze", player=0, mode="evaluate",
                         cycle=200, baseline_cycle=1, actor=14, actor_ident="unit-sorceress",
                         verb="cast-unit", target_kind="enemy-unit", target=31, target_owner=2,
                         before=false, after=true, allow_before="A", allow_after="R",
                         mana_before=100, mana_after=100, hp_before=40, hp_after=40,
                         target_hp_before=60, target_hp_after=60, spell_executions_before=0,
                         spell_executions_after=0, diagnostic_drops_before=0, diagnostic_drops_after=0,
                         precondition_same=true, precondition_before=unchanged, precondition_after=unchanged)
            @test spell_key in evaluate([events..., unlock])["proved"]
        end

        @testset "Publication alone cannot prove training" begin
            command = obj(type="war1gus-ai.publish", published=true, verb="train",
                          argument_value="unit-peasant", cycle=128)
            result = evaluate([command])
            @test isempty(result["proved"])
            @test "human:train:unit-peasant" in result["uncovered"]
        end

        @testset "Report metadata does not relabel historical evidence" begin
            historical = evaluate([obj(type="war1gus-ai.demonstration", state=[3, 0], cycle=128)])
            @test historical["learning_contract"] === nothing
            contract = MANIFEST["learning_contract"]
            names = ("state_protocol", "header_words", "header_features", "entity_words", "entity_features",
                     "candidate_words", "candidate_features", "catalog_version", "policy_version",
                     "checkpoint_version")
            @test map(name -> contract[name], names) == (5, 22, 38, 19, 64, 13, 136, 10, 8, 10)
            current = evaluate(Dict{String,Any}[]; learning_contract=contract)
            @test current["learning_contract"] == contract
        end

        @testset "Catalog rejects unclassified available actions" begin
            options = [
                obj(type="curriculum_catalog", actor="unit-peasant", verb="build-at", argument="unit-human-farm"),
                obj(type="curriculum_catalog", actor="unit-conjurer", verb="cast-auto", argument="spell-invisibility"),
                obj(type="curriculum_catalog", actor="unit-medivh", verb="cast-auto", argument="spell-summon-spiders"),
            ]
            closed = obj(type="curriculum_catalog_end", count=length(options), player=0, rebalanced_stats=true)
            specs = C.capabilities("human")
            @test C.audit_catalog([options..., closed], "human", specs, 0)["ok"]
            @test !C.audit_catalog(options, "human", specs, 0)["ok"]
            unknown = obj(actor="unit-sorceress", verb="cast-unit", argument="spell-unknown")
            unseen = variant(unknown; type="curriculum_catalog")
            result = evaluate([options..., unseen, variant(closed; count=length(options)+1)];
                              completed=true, expected_player=0, initial_resources=obj(gold=2000, wood=1000),
                              map_size=128)
            @test !result["completed"]
            @test !result["full_coverage"]
            @test result["initial_resources"] == obj(gold=2000, wood=1000)
            @test result["map_size"] == 128
            @test result["catalog_audit"]["unclassified"] == [unknown]
        end

        @testset "Saved cargo alone is not return-goods proof" begin
            key = "human:order:return-goods"
            ready = obj(type="curriculum_precondition_ready", cycle=80, player=0, actor=18,
                        held=100, resource_id=1, source="saved-unit-cargo")
            publication = obj(type="war1gus-ai.publish", published=true, cycle=128, actor=18,
                              player=0, verb="return-goods", actor_resources_held=100)
            deposit = obj(type="resource_deposit_effect", cycle=145, actor=18, player=0,
                          resource="gold", amount=100)
            setup = collect_report([ready])
            @test setup["offline_preconditions"] == [ready]
            @test key in setup["uncovered"]
            @test key in collect_report([ready, publication, variant(deposit; actor=19)])["uncovered"]
            @test key in collect_report([ready, publication, deposit])["proved"]
            empty_worker = variant(publication; actor_resources_held=0)
            @test key in collect_report([ready, empty_worker, deposit])["uncovered"]
            catalog = [obj(type="curriculum_catalog", actor="unit-peasant", verb="train", argument="unit-peasant"),
                       obj(type="curriculum_catalog_end", count=1, player=0, rebalanced_stats=true)]
            evaluation = evaluate([ready, catalog...]; completed=true, expected_player=0)
            @test evaluation["completed"]
            @test key in evaluation["uncovered"]
            scripted = variant(ready; source="real-harvest-then-stop")
            @test !evaluate([scripted, catalog...]; completed=true, expected_player=0)["completed"]
        end

        @testset "Move and repair require changed actor fields, not order transitions" begin
            move = obj(type="war1gus-ai.publish", published=true, cycle=128, actor=7, verb="move")
            order = obj(type="order_effect", cycle=130, actor=7, before_action=1, after_action=5)
            moved = obj(type="actor_effect", cycle=131, actor=7, before_x=10, before_y=10, after_x=11, after_y=10)
            key = "human:order:move"
            @test key in evaluate([move, order])["uncovered"]
            @test key in evaluate([move, variant(moved; after_x=10)])["uncovered"]
            @test key in evaluate([move, moved])["proved"]

            repair = variant(move; verb="repair", argument_target=19)
            repairing = variant(order; after_action=19)
            target_order = variant(repairing; actor=19, cycle=131)
            healed = obj(type="actor_effect", cycle=132, actor=19, before_hp=50, after_hp=60)
            key = "human:order:repair"
            @test key in evaluate([repair, repairing, target_order])["uncovered"]
            @test key in evaluate([repair, repairing, variant(healed; after_hp=50)])["uncovered"]
            @test key in evaluate([repair, repairing, healed])["proved"]
        end

        @testset "Explore requires uninterrupted movement or arrival at the chosen point" begin
            key = "human:order:explore"
            explore = obj(type="war1gus-ai.publish", published=true, cycle=128, actor=7,
                          verb="explore", argument_x=18, argument_y=20)
            moving = obj(type="order_effect", cycle=130, actor=7, before_action=1, after_action=5)
            moved = obj(type="actor_effect", cycle=131, actor=7, before_x=10, before_y=10, after_x=11, after_y=10)
            @test key in evaluate([explore, moving])["uncovered"]
            @test key in evaluate([explore, moved])["uncovered"]
            @test key in evaluate([explore, moving, moved])["proved"]
            arrival = variant(moved; after_x=18, after_y=20)
            @test key in evaluate([explore, arrival])["proved"]
            @test key in evaluate([variant(arrival; cycle=128), explore])["uncovered"]
            interrupted = obj(type="war1gus-ai.publish", published=true, cycle=130, actor=7, verb="stop")
            @test key in evaluate([explore, moving, interrupted, moved])["uncovered"]
        end

        @testset "Long research belongs to the completed job, not its cancelled predecessor" begin
            key = "human:research:upgrade-sword1"
            job = obj(type="war1gus-ai.publish", published=true, cycle=128, actor=9, player=0,
                      verb="research", argument_value="upgrade-sword1", actor_current_action=1)
            entered = obj(type="order_effect", cycle=130, actor=9, before_action=1, after_action=12)
            exited = obj(type="order_effect", cycle=8920, actor=9, before_action=12, after_action=1)
            finished = obj(type="capability_effect", key=key, cycle=9000, before="A", after="R")
            stat = obj(type="research_stat_effect", key=key, cycle=9000, actor=7,
                       field="PiercingDamage", before=2, after=3)
            unit = obj(type="unit_effect", cycle=9000, target=7, owner=0,
                       field="PiercingDamage", before=2, after=3)
            @test key in evaluate([job, entered, exited, finished, stat, unit])["proved"]
            next_tier = variant(job; cycle=9000, argument_value="upgrade-sword2")
            @test key in evaluate([job, entered, exited, stat, unit, finished, next_tier])["proved"]
            reissue = variant(job; cycle=9000)
            credit(events, cycle) = key in C.report(events, "human", "collect", nothing;
                                                     publication_cycle=cycle)["proved"]
            @test !credit([job, entered, exited, reissue, stat, unit, finished], 128)
            @test key in evaluate([job, finished, stat, unit])["uncovered"]
            cancelled = variant(exited; cycle=4000)
            @test key in evaluate([job, entered, cancelled, finished, stat, unit])["uncovered"]
            immediate = variant(exited; cycle=130)
            @test key in evaluate([job, entered, immediate, finished, stat, unit])["uncovered"]
            retry = variant(job; cycle=4992)
            resumed = variant(entered; cycle=4994)
            events = [job, entered, cancelled, retry, resumed, exited, finished, stat, unit]
            @test !credit(events, 128)
            @test credit(events, 4992)
            attempt = obj(type="teacher_attempt", cycle=115, attempt_cycle=115, attempt_id="research-1",
                          accepted=true, actor=9, verb="research")
            second_attempt = variant(attempt; cycle=4976, attempt_cycle=4976, attempt_id="research-2")
            receipt = obj(type="teacher_publication", cycle=128, attempt_cycle=115, attempt_id="research-1",
                          demonstration_id="research-1", accepted=true, actor=9, verb="research")
            second_receipt = variant(receipt; cycle=4992, attempt_cycle=4976, attempt_id="research-2",
                                     demonstration_id="research-2")
            waiting = obj(type="teacher_wait", cycle=6000, attempt_cycle=4976, publication_cycle=4992,
                          attempt_id="research-2", demonstration_id="wait-2", actor=9, accepted=true)
            changed = obj(type="command_effect", cycle=9000, attempt_cycle=4976, publication_cycle=4992,
                          attempt_id="research-2", actor=9, key=key)
            staged = [attempt, job, receipt, entered, cancelled, second_attempt, retry, second_receipt,
                      resumed, waiting, exited, finished, stat, unit, changed, demonstration(115, "research-1"),
                      demonstration(4976, "research-2"), demonstration(6000, "wait-2"; selected=0)]
            corpus = joinpath(dir, "research.jsonl")
            @test C.promote_corpus(staged, corpus, "human") == 2
            @test [parse_json_object(line)["cycle"] for line in eachline(corpus)] == [4976, 6000]
        end

        @testset "Completed model research survives a different job before the snapshot" begin
            key, events = model_research_job_events()
            job, entry, leave, successor, next_entry, witness, stat, allow = events
            proved(stream) = key in evaluate(stream)["proved"]
            @test proved(events)
            # Collection cannot promote a label based on evaluation inference.
            @test key ∉ collect_report(events)["proved"]
            wrong = obj(type="command_effect", cycle=4261, key=key, actor=6,
                        publication_cycle=4267, before="A", after="R")
            @test key ∉ collect_report([events[1:3]..., wrong, events[4:end]...])["proved"]
            cancel = variant(job; cycle=4300, verb="cancel-research", argument_value=nothing)
            @test proved([events[1:5]..., cancel, events[6:end]...])
            @test !proved([job, entry, variant(successor; cycle=4200), leave, next_entry, witness, stat, allow])
            @test !proved([job, entry, variant(cancel; cycle=4200), events[3:end]...])
            birth = obj(type="unit_birth", cycle=4240, slot=6, ident="unit-human-blacksmith", owner=1)
            @test !proved([job, entry, birth, events[3:end]...])
            changed = obj(type="unit_effect", cycle=4240, target=6, field="Ident",
                          before="unit-human-blacksmith", after="unit-human-barracks")
            @test !proved([job, entry, changed, events[3:end]...])
            @test !proved([events[1:end-1]..., variant(allow; before="R")])
            @test !proved([events[1:4]..., variant(job; cycle=4290, actor=7), events[5:end]...])
            late(event) = variant(event; cycle=4400)
            @test !proved([events[1:5]..., late(witness), late(stat), late(allow)])
        end

        @testset "Overlapping producers of the same upgrade invalidate research" begin
            key, events = model_research_job_events()
            job, entry, leave, successor, next_entry, witness, stat, allow = events
            prior = variant(job; cycle=50, sequence=10, actor=7)
            prior_entry = variant(entry; cycle=53, actor=7)
            prior_exit = variant(leave; cycle=4259, actor=7)
            prior_next = variant(successor; cycle=4264, actor=7)
            competing = [prior, prior_entry, job, entry, prior_exit, leave, prior_next, successor,
                         next_entry, witness, stat, allow]
            @test key ∉ evaluate(competing)["proved"]
            # An earlier queued job with no observed entry might still be pending.
            @test key ∉ evaluate([prior, events...])["proved"]
        end

        @testset "Rejected cancellation leaves research intact" begin
            key, events = model_research_job_events()
            rejected = variant(events[1]; cycle=4200, verb="cancel-research", argument_value=nothing, published=false)
            @test key in evaluate([events[1:2]..., rejected, events[3:end]...])["proved"]
        end

        @testset "Retry requires a native cancellation tied to the earlier research job" begin
            key, events = model_research_job_events()
            prior = variant(events[1]; cycle=30, sequence=6, actor=7)
            entry = variant(events[2]; cycle=33, actor=7)
            cancel = variant(prior; cycle=50, verb="cancel-research", argument_value=nothing)
            receipt = obj(type="research-cancelled", cycle=52, actor=7, owner=0, ident="upgrade-human-CatapultAmmo1")
            leave = obj(type="order_effect", cycle=53, actor=7, before_action=12, after_action=1)
            @test key in evaluate([prior, entry, cancel, receipt, leave, events...])["proved"]
            @test key ∉ evaluate([prior, cancel, receipt, leave, events...])["proved"]
            reused = obj(type="unit_birth", cycle=51, slot=7, owner=0, ident="unit-human-blacksmith")
            @test key ∉ evaluate([prior, entry, cancel, reused, receipt, leave, events...])["proved"]
        end

        @testset "Early native research completion survives the next tier before polling" begin
            key = "human:research:upgrade-sword1"
            attempt = obj(type="teacher_attempt", accepted=true, cycle=120, attempt_cycle=120,
                          attempt_id="sword1", actor=9, verb="research")
            publication = obj(type="war1gus-ai.publish", published=true, cycle=128, actor=9, player=0,
                              verb="research", argument_value="upgrade-sword1", actor_current_action=1)
            receipt = obj(type="teacher_publication", accepted=true, cycle=128, attempt_cycle=120,
                          attempt_id="sword1", demonstration_id="sword1", actor=9, verb="research")
            entry = obj(type="order_effect", cycle=130, actor=9, before_action=1, after_action=12)
            leave = variant(entry; cycle=7258, before_action=12, after_action=1)
            completed = obj(type="command_effect", cycle=7260, publication_cycle=128, attempt_id="sword1",
                            actor=9, key=key, before="A", after="R")
            next_tier = variant(publication; cycle=7265, argument_value="upgrade-sword2")
            stat = obj(type="research_stat_effect", key=key, cycle=7296, actor=11,
                       field="PiercingDamage", before=1, after=2)
            witness = obj(type="unit_effect", cycle=7296, target=11, owner=0,
                          field="PiercingDamage", before=1, after=2)
            allow = obj(type="capability_effect", key=key, cycle=7296, before="A", after="R")
            prefix = [attempt, publication, receipt, entry, leave]
            suffix = [next_tier, stat, witness, allow, demonstration(120, "sword1")]
            events = [prefix..., completed, suffix...]
            @test key in collect_report(events)["proved"]
            @test C.promote_corpus(events, joinpath(dir, "corpus.jsonl"), "human") == 1
            wrong = variant(completed; publication_cycle=7265)
            @test key ∉ collect_report([prefix..., wrong, suffix...])["proved"]
            @test key ∉ collect_report([prefix..., variant(completed; before="R"), suffix...])["proved"]
            @test key ∉ collect_report([prefix..., completed, next_tier, stat, allow])["proved"]
        end

        @testset "Spell research requires a native unlock under unchanged preconditions" begin
            key = "human:research:upgrade-healing"
            publication = obj(type="war1gus-ai.publish", published=true, cycle=128, actor=9, player=0,
                              verb="research", argument_value="upgrade-healing", actor_current_action=1)
            entered = obj(type="order_effect", cycle=129, actor=9, before_action=1, after_action=12)
            completed = obj(type="capability_effect", cycle=9000, key=key, before="A", after="R")
            snapshot = "actor:7:unit-cleric:mana100:hp40;target:17:unit-footman:hp45:x14:y21"
            unlock = obj(type="research_spell_availability_effect", cycle=9000, baseline_cycle=1,
                         mode="evaluate", key=key, upgrade="upgrade-healing", spell="spell-healing",
                         player=0, actor=7, actor_ident="unit-cleric", verb="cast-unit", target=17,
                         before=false, after=true, target_kind="wounded-ally", allow_before="A", allow_after="R",
                         mana_before=100, mana_after=100, hp_before=40, hp_after=40, target_hp_before=45,
                         target_hp_after=45, spell_executions_before=0, spell_executions_after=0,
                         diagnostic_drops_before=0, diagnostic_drops_after=0, precondition_same=true,
                         precondition_before=snapshot, precondition_after=snapshot)
            events = [publication, entered, completed]
            @test key in evaluate(events)["uncovered"]
            @test key in evaluate([events..., unlock])["proved"]
            @test key in collect_report([events..., variant(unlock; mode="collect")])["proved"]
            @test key in collect_report([events..., unlock])["uncovered"]
            alterations = [obj(before=true), obj(after=false), obj(player=1), obj(actor_ident="unit-conjurer"),
                           obj(attempt_cycle=256), obj(baseline_cycle=256), obj(mode="collect"),
                           obj(target_kind="owned-unit"), obj(allow_after="A"), obj(mana_after=99),
                           obj(spell_executions_after=1), obj(precondition_after="actor:7:changed-health"),
                           obj(precondition_same=false)]
            @testset "Rejected unlock: $change" for change in alterations
                @test key in evaluate([events..., merge(unlock, change)])["uncovered"]
            end
        end

        @testset "Long construction and training require the original native job" begin
            build = obj(type="war1gus-ai.publish", published=true, cycle=128, actor=3, player=0,
                        verb="build-at", argument_type="unit-human-farm", argument_x=17, argument_y=19)
            working = obj(type="order_effect", cycle=129, actor=3, before_action=1, after_action=17)
            start = obj(type="construction_start_effect", cycle=130, actor=3, unit=70,
                        ident="unit-human-farm", x=17, y=19)
            built = obj(type="unit_spawn_effect", cycle=9000, actor=3, unit=70,
                        ident="unit-human-farm", owner=0, x=17, y=19)
            key = "human:build-at:unit-human-farm"
            @test key in evaluate([build, working, start, built])["proved"]
            @test key in evaluate([build, working, variant(start; unit=71), built])["uncovered"]
            reissued = variant(build; cycle=4096)
            @test key ∉ C.report([build, working, start, reissued, built], "human", "collect", nothing;
                                 publication_cycle=128)["proved"]
            train = obj(type="war1gus-ai.publish", published=true, cycle=128, actor=9, player=0,
                        verb="train", argument_value="unit-peasant", actor_current_action=1)
            entered = obj(type="order_effect", cycle=130, actor=9, before_action=1, after_action=10)
            newborn = obj(type="unit_spawn_effect", cycle=9000, actor=9, unit=80, ident="unit-peasant", owner=0)
            key = "human:train:unit-peasant"
            @test key in evaluate([train, entered, newborn])["proved"]
            interrupted = variant(entered; cycle=4000, before_action=10, after_action=1)
            @test key in evaluate([train, entered, interrupted, newborn])["uncovered"]
        end

        @testset "Match receipts are observed, not inferred from publications" begin
            initial = obj(scenario="match", units=Dict{String,Any}[], players=[obj(player=i) for i in 0:3])
            events = [obj(type="teacher_publication", verb="train", accepted=true, actor=9, cycle=128),
                      obj(type="curriculum_end", cycle=300, outcome="timeout")]
            receipts() = collect_report(events; expected_player=0, initial_context=initial)["match_play"]
            result = receipts()
            @test result["terminal_receipts"] == [obj(cycle=300, outcome="timeout")]
            @test result["frontline_spawns"] == 0
            @test result["owned_combat_damage"] == 0
            @test isempty(result["end_stats"])
            push!(events, obj(type="unit_spawn_effect", owner=0, unit=12, ident="unit-footman"),
                  obj(type="execution_damage", actor=12, amount=7))
            result = receipts()
            @test result["frontline_spawns"] == 1
            @test result["owned_combat_damage"] == 7
            push!(events, obj(type="unit_spawn_effect", owner=1, unit=12, ident="unit-grunt"),
                  obj(type="execution_damage", actor=12, amount=9))
            @test receipts()["owned_combat_damage"] == 7
        end

        @testset "Match opening requires native workers and roads for four forces" begin
            players = [obj(player=seat, race=isodd(seat) ? "human" : "orc", active_units=6) for seat in 0:3]
            units = [obj(owner=p["player"], ident="unit-" * p["race"] * "-town-hall", active=true) for p in players]
            for p in players, _ in 1:5
                worker = p["race"] == "human" ? "unit-peasant" : "unit-peon"
                push!(units, obj(owner=p["player"], ident=worker, active=true))
            end
            push!(units, obj(owner=15, ident="unit-gold-mine", active=true))
            context = obj(scenario="match", players=players, units=units)
            opening = C.match_starting_roster(context, 5, 0)
            @test opening["valid"] === true
            @test opening["requested_workers_per_force"] == 5
            @test opening["requested_neutral_roads_per_force"] == 0
            @test isempty(opening["observed_neutral_roads"])
            @test all(force["observed_halls"] == 1 && force["observed_workers"] == 5 &&
                      force["observed_other_units"] == 0 for force in opening["forces"])
            @test C.match_starting_roster(context, 5, 1)["valid"] === false
            roads = [obj(owner=15, ident="unit-road", active=true, x=12+10*seat, y=15+10*seat) for seat in 0:3]
            roster(observed, requested) = C.match_starting_roster(variant(context; units=observed), 5, requested)
            with_roads = roster([units; roads], 1)
            @test with_roads["valid"] === true
            @test length(with_roads["observed_neutral_roads"]) == 4
            @test roster([units; roads], 0)["valid"] === false
            @test roster([units; roads[1:end-1]], 1)["valid"] === false
            @test roster([units..., variant(roads[1]; owner=1)], 0)["valid"] === false
            @test roster(units[1:end-2], 0)["valid"] === false
            @test roster([units..., obj(owner=0, ident="unit-grunt", active=true)], 0)["valid"] === false
        end

        @testset "Follow requires a native order and both units moving" begin
            key = "human:order:follow"
            publication = obj(type="war1gus-ai.publish", published=true, cycle=100,
                              verb="follow", actor=7, argument_target=8)
            order = obj(type="order_effect", cycle=101, actor=7, before_action=1, after_action=3)
            leader = obj(type="actor_effect", cycle=103, actor=8, before_x=20, before_y=20, after_x=21, after_y=20)
            follower = obj(type="actor_effect", cycle=104, actor=7, before_x=10, before_y=20,
                           after_x=11, after_y=20, after_action=3)
            proved(events) = key in evaluate(events)["proved"]
            @test !proved([publication, order])
            @test !proved([publication, order, follower])
            @test !proved([publication, order, leader])
            @test !proved([publication, order, variant(leader; actor=7), follower])
            @test proved([publication, order, leader, follower])
            replacement = variant(publication; cycle=102, verb="stop")
            @test !proved([publication, order, replacement, leader, follower])
        end
    end
end
