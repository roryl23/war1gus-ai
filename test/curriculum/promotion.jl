promotion_rows(path) = C.read_artifact(io -> [parse_json_object(line) for line in eachline(io)], path)
promotion_cycles(path) = [row["cycle"] for row in promotion_rows(path)]
v7_learning_contract() = obj(state_protocol=5, header_words=22, entity_words=19, entity_features=64,
                             candidate_words=13, candidate_features=115, catalog_version=10,
                             policy_version=5, checkpoint_version=7)

@testset "Wait demonstration requires a later pending job effect" begin
    mktempdir() do dir
        issued = obj(type="teacher_attempt", accepted=true, cycle=128, attempt_cycle=128,
                     attempt_id="train-1", actor=28, verb="train")
        publication = obj(type="war1gus-ai.publish", published=true, cycle=143, actor=28,
                          player=0, verb="train", argument_value="unit-peasant")
        receipt = obj(type="teacher_publication", accepted=true, cycle=143, attempt_cycle=128,
                      attempt_id="train-1", demonstration_id="train-1", actor=28, verb="train")
        working = obj(type="order_effect", cycle=144, actor=28, before_action=1, after_action=10)
        waiting = obj(type="teacher_wait", accepted=true, cycle=192, attempt_cycle=128,
                      publication_cycle=143, attempt_id="train-1", demonstration_id="wait-1", actor=28)
        labels = [demonstration(128, "train-1"), demonstration(133, "train-1"),
                  demonstration(138, "train-1"), demonstration(192, "wait-1"; selected=0)]
        events = [issued, publication, receipt, working, waiting, labels...]
        output = joinpath(dir, "corpus.jsonl")
        @test C.promote_corpus(events, output) == 0
        effect = obj(type="command_effect", key="human:train:unit-peasant", attempt_cycle=128,
                     publication_cycle=143, attempt_id="train-1", actor=28, cycle=256)
        spawn = obj(type="unit_spawn_effect", cycle=256, actor=28, unit=70, ident="unit-peasant", owner=0)
        @test C.promote_corpus([events..., spawn, effect], output) == 4
        @test promotion_cycles(output) == [128, 133, 138, 192]
        # Focused passes omit other productive commands, so their Wait labels
        # are partial-oracle negatives even when the job completes.
        focused_wait = merge(waiting, obj(focused=true))
        @test C.promote_corpus([issued, publication, receipt, working, focused_wait,
                                labels..., spawn, effect], output) == 3
        @test promotion_cycles(output) == [128, 133, 138]
        @test C.promote_corpus([issued, publication, merge(receipt, obj(focused=true)), working,
                                focused_wait, labels..., demonstration(133, "train-1"; selected=0),
                                spawn, effect], output) == 3
        @test all(row["selected"] != 0 for row in promotion_rows(output))
        @test C.promote_corpus([events..., spawn, effect, demonstration(257, "train-1")], output) == 4
        @test C.promote_corpus([events..., spawn, merge(effect, obj(attempt_id="other"))], output) == 3
        idle = obj(type="order_effect", cycle=200, actor=28, before_action=10, after_action=1)
        @test C.promote_corpus([events..., idle, merge(spawn, obj(cycle=400)),
                                merge(effect, obj(cycle=400))], output) == 0
        @test C.promote_corpus([issued, publication, merge(receipt, obj(accepted=false)), working,
                                waiting, labels..., spawn, effect], output) == 0
        @test C.promote_corpus([issued, merge(publication, obj(cycle=128)), receipt, working,
                                waiting, labels..., spawn, effect], output) == 0
        @test C.promote_corpus([merge(issued, obj(accepted=false)), publication, receipt, working,
                                waiting, labels..., spawn, effect], output) == 0
    end
end

@testset "Failed demonstrations are not promoted; stale and invented states are rejected" begin
    mktempdir() do dir
        output = joinpath(dir, "corpus.jsonl")
        @test C.promote_corpus([demonstration(128, "failed")], output) == 0
        @test read(output, String) == ""
        label = demonstration(128, "stale")
        good = label["state"]
        actor_mask = 22 + 19 + 13 + 13
        for state in ([3, 0], good[1:end-1], [4; good[2:end]],
                      [good[1:actor_mask-1]; 0; good[actor_mask+1:end]],
                      [good[1:actor_mask-1]; 1 << 27; good[actor_mask+1:end]],
                      [good[1:22+19+12]; 1; good[22+19+14:end]],
                      [good[1:22+19]; 1; good[22+19+2:end]])
            @test_throws ArgumentError C.promote_corpus([merge(label, obj(; state))], output)
        end
    end
end

@testset "Observed root offers use the exact semantic verb bit range" begin
    label = demonstration(128, "root")
    actor_mask = 22 + 19 + 13 + 13
    label["state"][actor_mask] = (1 << 0) | (1 << 26)
    C.validate_demonstration(label)
    label["state"][actor_mask - 12] = 14
    @test_throws ArgumentError C.validate_demonstration(label)
end

@testset "Combine rejects collection as model proof" begin
    mktempdir() do dir
        source = joinpath(dir, "teacher.json")
        write_json(source, obj(schema=1, mode="collect", proved=["human:train:unit-peasant"]))
        @test_throws ArgumentError C.combine([source], joinpath(dir, "combined.json"))
    end
end

@testset "Combine requires one completed greedy checkpoint" begin
    mktempdir() do dir
        first_path, second_path = joinpath(dir, "first.json"), joinpath(dir, "second.json")
        output = joinpath(dir, "combined.json")
        identity = obj(checkpoint_sha256="a"^64, selection="greedy", mode="league-evaluate",
                       read_only=true, eval_training_mixture=false, rebalanced_stats=true)
        audit = obj(ok=true, entries=1, unclassified=String[])
        evaluation = obj(schema=1, mode="evaluate", completed=true, catalog_audit=audit, model_identity=identity)
        write_json(first_path, merge(evaluation, obj(proved=["human:train:unit-peasant"])))
        orc = merge(evaluation, obj(proved=["orc:train:unit-peon"]))
        other = merge(identity, obj(checkpoint_sha256="b"^64))
        write_json(second_path, merge(orc, obj(model_identity=other)))
        @test_throws ArgumentError C.combine([first_path, second_path], output)
        write_json(second_path, orc)
        result = C.combine([first_path, second_path], output)
        @test issubset(["human:train:unit-peasant", "orc:train:unit-peon"], result["proved"])
        @test result["model_identity"] == identity
        compressed = second_path * ".zst"
        write_json(compressed, orc)
        mixed = C.combine([first_path, compressed], output)
        @test mixed["proved"] == result["proved"]
        @test mixed["capabilities"]["orc:train:unit-peon"]["evidence_reports"] == [compressed]

        # Even identical digests cannot merge legacy, unversioned and current model proofs.
        archived = v7_learning_contract()
        write_json(first_path, merge(evaluation, obj(learning_contract=archived)))
        @test_throws ArgumentError C.combine([first_path, second_path], output)
        @test_throws ArgumentError C.combine([second_path, first_path], output)
        write_json(second_path, merge(orc, obj(learning_contract=archived)))
        @test C.combine([first_path, second_path], output)["learning_contract"] == archived
        write_json(second_path, merge(orc, obj(learning_contract=MANIFEST["learning_contract"])))
        @test_throws ArgumentError C.combine([first_path, second_path], output)
        write_json(second_path, merge(orc, obj(learning_contract=archived,
            model_identity=merge(identity, obj(required_checkpoint_version=8)))))
        @test_throws ArgumentError C.combine([second_path], output)
    end
end

@testset "Combined evaluations never mix difficulty settings, even hard and unpaced" begin
    mktempdir() do dir
        first_path, second_path = joinpath(dir, "first.json"), joinpath(dir, "second.json")
        output = joinpath(dir, "combined.json")
        identity = C.curriculum_identity("evaluate", "a"^64)
        evaluation = obj(schema=1, mode="evaluate", completed=true, catalog_audit=obj(ok=true),
                         initial_context=obj(scenario="match"), model_identity=identity)
        function paced(level, cooldown)
            event = obj(; type="war1gus-ai.difficulty", level, cooldown)
            return merge(evaluation, obj(events=[event], model_identity=merge(identity, obj(; difficulty=level, cooldown))))
        end
        hard = paced("hard", 0)
        write_json(first_path, hard)
        for other in (evaluation, paced("normal", C.DIFFICULTY_COOLDOWNS["normal"]))
            write_json(second_path, other)
            @test_throws ArgumentError C.combine([first_path, second_path], output)
        end
        for invalid in (merge(hard, obj(events=[])), merge(hard, obj(model_identity=identity)),
                        merge(hard, obj(events=repeat(hard["events"], 2))), paced("easy", 0))
            write_json(second_path, invalid)
            @test_throws ArgumentError C.combine([second_path], output)
        end
        write_json(second_path, merge(hard, obj(proved=["orc:train:unit-peon"])))
        combined = C.combine([first_path, second_path], output)
        @test combined["model_identity"] == hard["model_identity"]
        @test combined["proved"] == ["orc:train:unit-peon"]
    end
end

@testset "Re-promotion rejects incomplete runs and preserves the source" begin
    mktempdir() do dir
        source = joinpath(dir, "original", "capabilities.result.json")
        mkpath(dirname(source))
        report = obj(schema=1, mode="collect", completed=false, race="human",
                     learning_contract=MANIFEST["learning_contract"], events=Any[])
        write_json(source, report)
        destination = joinpath(dir, "recovered")
        @test_throws ArgumentError C.repromote([source], destination)
        report["completed"] = true
        archived = v7_learning_contract()
        v8 = merge(archived, obj(header_features=38, candidate_features=131, policy_version=6, checkpoint_version=8))
        @test C.compatible_learning_contract(v8, obj(required_checkpoint_version=8))
        @test !C.compatible_learning_contract(v8, obj(required_checkpoint_version=9))
        @test !C.compatible_learning_contract(merge(v8, obj(candidate_features=135)), nothing)
        v9 = merge(v8, obj(candidate_features=135, policy_version=7, checkpoint_version=9))
        @test C.compatible_learning_contract(v9, obj(required_checkpoint_version=9))
        @test !C.compatible_learning_contract(v9, obj(required_checkpoint_version=10))
        @test !C.compatible_learning_contract(merge(v9, obj(candidate_features=136)), nothing)
        for contract in (merge(MANIFEST["learning_contract"], obj(state_protocol=4, candidate_words=12)),
                         merge(archived, obj(candidate_features=131)), merge(archived, obj(header_features=22)),
                         merge(archived, obj(catalog_version=9)), merge(archived, obj(policy_version=6)),
                         delete!(copy(archived), "entity_features"), nothing)
            report["learning_contract"] = contract
            write_json(source, report)
            @test_throws ArgumentError C.repromote([source], destination)
            @test !ispath(destination)
        end
        report["learning_contract"] = MANIFEST["learning_contract"]
        write_json(source, report)
        original_sha = C.checkpoint_digest(source)
        result = C.repromote([source], destination)
        @test result[1]["source_sha256"] == original_sha
        @test C.checkpoint_digest(source) == original_sha
        @test read(joinpath(destination, "original", "demonstrations.jsonl"), String) == ""
    end
end

function _hybrid_train_events()
    step = obj(type="war1gus-ai.prefix-step", cycle=2, player=0, sequence=0,
               selection=1, stage="actor", origin="model")
    prefix_publication = obj(type="war1gus-ai.publish", published=true, cycle=4, actor=28,
                             player=0, verb="train", sequence=0, argument_value="unit-peasant",
                             actor_current_action=1)
    prefix_spawn = obj(type="unit_spawn_effect", cycle=8, actor=28, unit=70, ident="unit-peasant", owner=0)
    handoff = obj(type="war1gus-ai.prefix-handoff", cycle=10, player=0, threshold=10, model_steps=1,
                  last_sequence=0, stage="actor", root=true, pending_free=true, origin="model-to-teacher")
    attempt = obj(type="teacher_attempt", accepted=true, cycle=10, attempt_cycle=10,
                  attempt_id="teacher-1", actor=28, verb="train")
    publication = merge(prefix_publication, obj(cycle=15, sequence=1))
    decision = obj(type="teacher_publication", accepted=true, cycle=15, attempt_cycle=10,
                   attempt_id="teacher-1", demonstration_id="teacher-1", actor=28, verb="train")
    labels = [demonstration(10, "teacher-1"; stage="actor", verb="train"),
              demonstration(15, "teacher-1"; stage="action", verb="train")]
    start = obj(type="order_effect", cycle=16, actor=28, before_action=1, after_action=10)
    spawn = merge(prefix_spawn, obj(cycle=25, unit=71))
    effect = obj(type="command_effect", key="human:train:unit-peasant", cycle=25,
                 attempt_cycle=10, publication_cycle=15, attempt_id="teacher-1", actor=28)
    terminal = obj(type="curriculum_end", cycle=40, outcome="timeout")
    return [step, prefix_publication, prefix_spawn, handoff, attempt, publication,
            decision, labels..., start, spawn, effect, terminal]
end

@testset "Hybrid promotes complete teacher train from the first handoff cycle" begin
    mktempdir() do dir
        events = _hybrid_train_events()
        receipt = C.prefix_handoff_receipt(events, 0, 10)
        @test receipt["valid"] && receipt["handoff_index"] == 3
        path = joinpath(dir, "hybrid.jsonl")
        @test C.promote_corpus(events, path, "human"; handoff_index=receipt["handoff_index"]) == 2
        @test promotion_cycles(path) == [10, 15]
        @test all(row["demonstration_id"] == "teacher-1" for row in promotion_rows(path))
    end
end

@testset "Compact hybrid reports preserve rejected and prefix rows across mixed re-promotion" begin
    mktempdir() do dir
        compact = mkdir(joinpath(dir, "compact"))
        source = joinpath(compact, "capabilities.result.json.zst")
        corpus = joinpath(compact, "demonstrations.jsonl.zst")
        plain = joinpath(mkdir(joinpath(dir, "plain")), "capabilities.result.json")
        events = _hybrid_train_events()
        insert!(events, 4, demonstration(10, "teacher-1"; stage="actor", verb="train"))
        insert!(events, 10, demonstration(11, "unproved"))
        original = obj(; schema=1, mode="collect", completed=true, race="human", events,
                       model_identity=obj(checkpoint_used_for_inference=true),
                       learning_contract=MANIFEST["learning_contract"],
                       collection=obj(type="model-prefix-then-teacher", prefix_cycles=10, handoff_player=0,
                                      handoff_index=4, failure_reason=nothing,
                                      checkpoint_sha256_before="same", checkpoint_sha256_after="same"))
        write_json(plain, original)
        positions = Int[]
        promoted = C.promote_corpus(events, corpus, "human"; handoff_index=4, promoted_positions=positions)
        archived = v7_learning_contract()
        report = merge(original, obj(events=copy(events), promoted_records=promoted,
                       learning_contract=archived,
                       model_identity=obj(checkpoint_used_for_inference=true, required_checkpoint_version=7)))
        C.compact_receipts!(report, corpus, positions)
        write_json(source, report)
        @test !isfile(joinpath(compact, "demonstrations.jsonl"))
        @test !isfile(joinpath(compact, "capabilities.result.json"))
        stored = read_json(source)["events"]
        @test positions == [9, 11]
        @test stored[4] == events[4] && stored[10] == events[10]
        @test [stored[i]["row"] for i in positions] == [1, 2]
        @test all(i -> !haskey(stored[i], "state"), positions)
        labels = C.read_artifact(corpus) do io
            [parse_json_object(line) for line in eachline(io)]
        end
        @test labels == events[positions]
        @test C.read_capability_report(source)["events"] == events
        output = joinpath(dir, "recovered")
        results = C.repromote([plain, source], output)
        @test [r["promoted_records"] for r in results] == [2, 2]
        @test [r["learning_contract"] for r in results] == [MANIFEST["learning_contract"], archived]
        for (index, (name, suffix)) in enumerate((("plain", ""), ("compact", ".zst")))
            @test promotion_rows(joinpath(output, name, "demonstrations.jsonl" * suffix)) == labels
            @test read_json(joinpath(output, name, "promotion.json" * suffix)) == results[index]
        end

        rejected = joinpath(dir, "rejected")
        function reject(altered)
            rm(source)
            write_json(source, altered)
            @test_throws ArgumentError C.repromote([plain, source], rejected)
            @test !ispath(rejected)
        end
        reject(merge(report, obj(completed=false)))
        reject(merge(report, obj(model_identity=obj(checkpoint_used_for_inference=true, required_checkpoint_version=8))))
        reject(delete!(copy(report), "corpus_sha256"))
        reject(merge(report, obj(promoted_records=1)))
        for (index, change) in ((9, obj(row=2)), (11, obj(row=1)), (9, obj(row=true)), (9, obj(position=4)))
            modified = copy(stored)
            modified[index] = merge(modified[index], change)
            reject(merge(report, obj(events=modified)))
        end
        bytes = read(corpus)
        write(corpus, bytes[1:end-1])
        reject(report)
        # Even a matching digest cannot authorize fewer, extra or non-label rows.
        for rows in (labels[1:1], [labels..., labels[1]], [events[1], labels[2]])
            rm(corpus)
            C.write_artifact(corpus) do io
                for row in rows
                    println(io, json_value(row))
                end
            end
            reject(merge(report, obj(corpus_sha256=C.checkpoint_digest(corpus))))
        end
        elsewhere = joinpath(dir, "other.jsonl.zst")
        write(elsewhere, bytes)
        rm(corpus)
        reject(merge(report, obj(corpus="../other.jsonl.zst")))
        symlink(elsewhere, corpus)
        reject(report)
    end
end

@testset "Hybrid rejects a model Hail missile as teacher damage" begin
    mktempdir() do dir
        handoff = _hybrid_train_events()[4]
        prefix_cast = obj(type="war1gus-ai.publish", cycle=1, player=0, actor=28, verb="cast-position",
                          published=true, argument_spell="spell-hail", argument_x=20, argument_y=20)
        prefix_hail = obj(type="execution_spell", cycle=2, actor=28, target=-1,
                          spell="spell-hail", x=20, y=20, automatic=false)
        attempt = obj(type="teacher_attempt", cycle=10, attempt_cycle=10, attempt_id="spell-1",
                      actor=28, verb="cast-position", accepted=true)
        publication = obj(type="war1gus-ai.publish", cycle=25, player=0, actor=28, verb="cast-position",
                          published=true, argument_spell="spell-rain-of-fire", argument_x=20,
                          argument_y=20, actor_current_action=1)
        decision = obj(type="teacher_publication", cycle=25, attempt_cycle=10, attempt_id="spell-1",
                       demonstration_id="spell-1", actor=28, verb="cast-position", accepted=true)
        labels = [demonstration(cycle, "spell-1"; stage, verb="cast-position")
                  for (cycle, stage) in ((10, "actor"), (15, "action"), (20, "x"), (25, "y"))]
        cast = merge(prefix_hail, obj(cycle=26, spell="spell-rain-of-fire"))
        hit = obj(type="execution_damage", cycle=30, actor=28, target=31, amount=5, x=21, y=20)
        damaged = obj(type="unit_effect", cycle=31, target=31, owner=2, field="HitPoints", before=20, after=15)
        events = [prefix_cast, prefix_hail, handoff, attempt, publication, decision, labels..., cast, hit, damaged]
        corpus = joinpath(dir, "spells.jsonl")
        @test C.promote_corpus(events, corpus, "human"; handoff_index=2) == 0
        # The old model execution is exclusion evidence, not a teacher label.
        # Without it the teacher chain has native command/effect proof.
        @test C.promote_corpus([events[1], events[3:end]...], corpus, "human"; handoff_index=1) == 4
    end
end

@testset "Hybrid requires a complete post-handoff actor-root chain" begin
    mktempdir() do dir
        events = _hybrid_train_events()
        path = joinpath(dir, "partial.jsonl")
        @test C.promote_corpus([events[1:7]..., events[9:end]...], path, "human"; handoff_index=3) == 0
        @test C.promote_corpus([events[1:8]..., events[10:end]...], path, "human"; handoff_index=3) == 0
        # The root shares the handoff cycle but precedes the handoff receipt.
        pre_handoff_root = [events[1:3]..., events[8], events[4:7]..., events[9:end]...]
        @test C.promote_corpus(pre_handoff_root, path, "human"; handoff_index=4) == 0
        @test read(path, String) == ""
    end
end

@testset "Hybrid rejects prefix-only and mixed teacher chains" begin
    mktempdir() do dir
        events = _hybrid_train_events()
        output = joinpath(dir, "filtered.jsonl")
        @test C.promote_corpus([events[1:4]..., events[end]], output, "human"; handoff_index=3) == 0
        # A prefix spawn cannot prove a subsequent teacher publication.
        @test C.promote_corpus([events[1:10]..., events[end]], output, "human"; handoff_index=3) == 0
        early = merge(events[5], obj(cycle=9, attempt_cycle=9))
        @test C.promote_corpus([events[1:4]..., early, events[6:end]...], output, "human"; handoff_index=3) == 0
        other = merge(events[end-1], obj(attempt_id="model-1"))
        @test C.promote_corpus([events[1:end-2]..., other, events[end]], output, "human"; handoff_index=3) == 0
        @test C.promote_corpus([events[1:9]..., merge(events[3], obj(cycle=25)), events[end-1:end]...],
                               output, "human"; handoff_index=3) == 0
    end
end

@testset "Hybrid receipts fail closed for duplicate handoff or early terminal" begin
    events = _hybrid_train_events()
    @test C.prefix_handoff_receipt([events[1:4]..., events[4], events[5:end]...], 0, 10)["reason"] == "duplicate-handoff"
    @test C.prefix_handoff_receipt([events[1:3]..., events[end]], 0, 10)["reason"] == "early-terminal"
    @test C.prefix_handoff_receipt([events[4], events[end]], 0, 10)["reason"] == "no-model-steps"
    busy = merge(events[4], obj(pending_free=false))
    @test C.prefix_handoff_receipt([events[1:3]..., busy, events[5:end]...], 0, 10)["reason"] == "invalid-root-handoff-receipt"
    unavailable = obj(type="war1gus-ai.lifecycle", event="processor-unavailable")
    @test C.prefix_handoff_receipt([unavailable, events[end]], 0, 10)["reason"] == "model-unavailable"
end

@testset "Only a cleanly completed model prefix can move the handoff earlier" begin
    metadata = obj(failure_reason="early-terminal", native_run_completed=true,
                   checkpoint_unchanged=true, native_outcome="victory", prefix_cycles=1000)
    ended = [obj(type="curriculum_end", cycle=915)]
    @test C.early_finish_cycle(metadata, ended) == 915
    @test C.early_finish_cycle(merge(metadata, obj(native_outcome="defeat")), ended) == 915
    for invalid in (obj(failure_reason="missing-handoff"), obj(native_run_completed=false),
                    obj(checkpoint_unchanged=false), obj(native_outcome="timeout"), obj(prefix_cycles=915))
        @test isnothing(C.early_finish_cycle(merge(metadata, invalid), ended))
    end
    for event in ("war1gus-ai.prefix-handoff", "teacher_attempt", "war1gus-ai.demonstration")
        @test isnothing(C.early_finish_cycle(metadata, [obj(type=event), ended...]))
    end
end

@testset "Hybrid model audit requires a greedy checkpoint and actual terminal" begin
    mktempdir() do dir
        events = _hybrid_train_events()
        checkpoint = joinpath(dir, "checkpoint.bin")
        model = [obj(type="league_configuration", snapshot_override=checkpoint,
                     action_selection="greedy", read_only=true),
                 obj(type="network_request", request_kind="step", player=0),
                 obj(type="network_request", request_kind="end", player=0, sequence=1),
                 obj(type="reward_decomposition", session_id=0, sequence=1, terminal=true),
                 obj(type="episode_finalized", player=0, sequence=1, trained=false),
                 obj(type="server_stop")]
        receipt = C.prefix_handoff_receipt(events, 0, 10)
        delivered = [events[1:end-1]..., obj(type="war1gus-ai.lifecycle", player=0, event="timeout"), events[end]]
        @test isnothing(C.prefix_model_audit(delivered, model, checkpoint, 0, receipt))
        @test C.prefix_model_audit(events, model, checkpoint, 0, receipt) == "native-terminal-not-delivered"
        @test C.prefix_model_audit(events, model[1:1], checkpoint, 0, receipt) == "model-step-request-missing"
    end
end

@testset "Hybrid re-promotion preserves handoff boundary and source" begin
    mktempdir() do dir
        source = joinpath(dir, "source", "capabilities.result.json")
        mkpath(dirname(source))
        events = _hybrid_train_events()
        original = obj(; schema=1, mode="collect", completed=true, race="human", events,
                       model_identity=obj(checkpoint_used_for_inference=true),
                       learning_contract=MANIFEST["learning_contract"],
                       collection=obj(type="model-prefix-then-teacher", prefix_cycles=10, handoff_player=0,
                                      handoff_index=3, failure_reason=nothing,
                                      checkpoint_sha256_before="same", checkpoint_sha256_after="same"))
        write_json(source, original)
        digest = C.checkpoint_digest(source)
        result = C.repromote([source], joinpath(dir, "repromoted"))
        @test result[1]["promoted_records"] == 2
        @test C.checkpoint_digest(source) == digest
        corpus = joinpath(dir, "repromoted", "source", "demonstrations.jsonl")
        @test promotion_cycles(corpus) == [10, 15]
        invalid = joinpath(dirname(source), "invalid", "capabilities.result.json")
        mkpath(dirname(invalid))
        original["events"] = [events[1:4]..., events[4], events[5:end]...]
        write_json(invalid, original)
        destination = joinpath(dir, "rejected")
        @test_throws ArgumentError C.repromote([invalid], destination)
        @test !ispath(destination)
    end
end
