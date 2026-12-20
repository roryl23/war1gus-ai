function cancellation_ready()
    return obj(cycle=128, player=0, builder=7, builder_contained=true, foundation=19,
               trainer=3, researcher=6, building_ident="unit-human-farm", trainee="unit-peasant",
               upgrade="upgrade-sword1", x=17, y=19, gold=4700, wood=3600, slots="3:hall:0,6:smith:0")
end

@testset "Cancel-build needs native foundation removal" begin
    mktempdir() do dir
        key = "human:order:cancel-build"
        start = obj(type="construction_start_effect", cycle=100, actor=7, unit=19, owner=0,
                    ident="unit-human-farm", x=17, y=19)
        publication = obj(type="war1gus-ai.publish", published=true, cycle=128, actor=19,
                          player=0, verb="cancel-build", actor_current_action=13)
        became_idle = obj(type="order_effect", cycle=130, actor=19, before_action=13, after_action=1)
        cancelled = obj(type="construction-cancelled", cycle=130, actor=19, unit=19, owner=0,
                        ident="unit-human-farm", x=17, y=19, refund_gold=375, refund_wood=225)
        output = joinpath(dir, "cancel.json")
        evaluate(events) = C.report(events, "human", "evaluate", output)
        @test key in evaluate([start, publication, became_idle])["uncovered"]
        @test key in evaluate([start, publication, merge(cancelled, obj(unit=20))])["uncovered"]
        @test key in evaluate([start, publication, cancelled])["proved"]
        completed = obj(type="unit_spawn_effect", cycle=110, unit=19, ident="unit-human-farm", owner=0)
        @test key in evaluate([start, completed, publication, cancelled])["uncovered"]
    end
end

@testset "Prepared cancellations require matching native refund receipts" begin
    mktempdir() do dir
        ready = cancellation_ready()
        restored = merge(ready, obj(type="curriculum_restore_ready", teacher_hooks=false))
        publications = [
            obj(type="war1gus-ai.publish", published=true, cycle=135, sequence=0, actor=19,
                player=0, verb="cancel-build", actor_current_action=13),
            obj(type="war1gus-ai.publish", published=true, cycle=145, sequence=1, actor=3,
                player=0, verb="cancel-training", actor_current_action=10, actor_ident="unit-human-town-hall"),
            obj(type="war1gus-ai.publish", published=true, cycle=155, sequence=2, actor=6,
                player=0, verb="cancel-research", actor_current_action=12, actor_ident="unit-human-blacksmith"),
        ]
        receipts = [
            obj(type="construction-cancelled", cycle=136, actor=19, unit=19, owner=0,
                ident="unit-human-farm", x=17, y=19, refund_gold=375, refund_wood=225),
            obj(type="training-cancelled", cycle=146, actor=3, owner=0, ident="unit-peasant",
                progress=10, refund_gold=400, refund_wood=0),
            obj(type="research-cancelled", cycle=156, actor=6, owner=0, ident="upgrade-sword1",
                progress=10, refund_gold=800, refund_wood=50),
        ]
        executed = [obj(cycle=receipt["cycle"], player=0, sequence=i-1, actor=receipt["actor"],
                        verb=publication["verb"], source="native-replay.log", line=i)
                    for (i, (publication, receipt)) in enumerate(zip(publications, receipts))]
        output = joinpath(dir, "prepared-cancels.json")
        expected = Set("human:order:cancel-$verb" for verb in ("build", "training", "research"))
        function proved(events; snapshot=ready, batches=executed)
            result = C.report(events, "human", "evaluate", output; prepared=snapshot, executed_batches=batches)
            return intersect(expected, result["proved"])
        end

        @test isempty(proved([restored, publications...]))
        @test proved([restored, publications..., receipts...]) == expected
        @test isempty(proved([publications..., receipts...]))
        @test isempty(proved([merge(restored, obj(gold=9999)), publications..., receipts...]))
        for (index, bad) in ((2, obj(actor=99)), (2, obj(ident="unit-footman")), (2, obj(progress=0)),
                             (3, obj(owner=2)), (3, obj(ident="upgrade-sword2")), (3, obj(progress=0)),
                             (3, obj(refund_gold=0, refund_wood=0)))
            modified = copy(receipts)
            modified[index] = merge(receipts[index], bad)
            invalid = "human:order:$(publications[index]["verb"])"
            actual = proved([restored, publications..., modified...])
            @test issubset(actual, setdiff(expected, [invalid]))
            @test invalid ∉ actual
        end
        idle = obj(type="order_effect", cycle=146, actor=3, before_action=10, after_action=1)
        @test "human:order:cancel-training" ∉ proved([restored, publications[2], idle])
        @test isempty(proved([restored, publications..., receipts...]; batches=Dict{String,Any}[]))
        wrong = [executed[1], merge(executed[2], obj(sequence=91)), executed[3]]
        @test proved([restored, publications..., receipts...]; batches=wrong) ==
              setdiff(expected, ["human:order:cancel-training"])
    end
end

@testset "Repromotion preserves native cancellation proof" begin
    mktempdir() do dir
        ready = cancellation_ready()
        events = [merge(ready, obj(type="curriculum_restore_ready", teacher_hooks=false))]
        source_log = "private-user/wc1/logs/log_of_stratagus_native.log"
        batches = Dict{String,Any}[]
        jobs = (("cancel-build", 19, 13, "unit-human-farm", "construction-cancelled", "unit-human-farm"),
                ("cancel-training", 3, 10, "unit-human-town-hall", "training-cancelled", "unit-peasant"),
                ("cancel-research", 6, 12, "unit-human-blacksmith", "research-cancelled", "upgrade-sword1"))
        for (i, (verb, actor, action, ident, receipt_type, cancelled_ident)) in enumerate(jobs)
            sequence = i - 1
            cycle = 135 + sequence * 10
            identity = "cancel-$sequence"
            push!(events,
                obj(type="teacher_attempt", accepted=true, cycle=cycle-5, attempt_cycle=cycle-5,
                    attempt_id=identity, actor=actor, verb=verb),
                obj(type="war1gus-ai.publish", published=true, cycle=cycle, sequence=sequence,
                    actor=actor, player=0, verb=verb, actor_current_action=action, actor_ident=ident),
                obj(type="teacher_publication", accepted=true, cycle=cycle, attempt_cycle=cycle-5,
                    attempt_id=identity, demonstration_id=identity, actor=actor, verb=verb),
                demonstration(cycle-5, identity; stage="actor", verb, actor),
                demonstration(cycle-4, identity; stage="action", verb, actor),
                obj(type=receipt_type, cycle=cycle+1, actor=actor, owner=0, ident=cancelled_ident,
                    progress=10, unit=actor, x=17, y=19, refund_gold=375, refund_wood=225))
            push!(batches, obj(cycle=cycle+1, player=0, sequence=sequence, actor=actor,
                               verb=verb, source=source_log, line=i))
        end
        original = obj(schema=1, mode="collect", completed=true, race="human",
                       learning_contract=MANIFEST["learning_contract"], events=events,
                       native_preparation=obj(ready=ready),
                       native_execution=obj(sources=[obj(path=source_log, sha256="a"^64)], batches=batches))
        function replay(name, report)
            source = joinpath(mkdir(joinpath(dir, name)), "capabilities.result.json")
            write_json(source, report)
            destination = joinpath(dir, "$name-replayed")
            results = C.repromote([source], destination)
            labels = [parse_json_object(row) for row in eachline(joinpath(destination, name, "demonstrations.jsonl"))]
            return results[1]["promoted_records"], labels
        end

        count, labels = replay("complete", original)
        @test count == 6
        @test [label["demonstration_id"] for label in labels] ==
              ["cancel-0", "cancel-0", "cancel-1", "cancel-1", "cancel-2", "cancel-2"]
        @test [(label["stage"], label["command"]["verb"], label["command"]["actor"]) for label in labels] ==
              [(stage, verb, actor) for (verb, actor) in (("cancel-build", 19), ("cancel-training", 3), ("cancel-research", 6))
               for stage in ("actor", "action")]
        wrong = [batches[1], merge(batches[2], obj(sequence=91)), batches[3]]
        wrong_batch = merge(original, obj(native_execution=merge(original["native_execution"], obj(batches=wrong))))
        count, labels = replay("wrong-batch", wrong_batch)
        @test count == 4
        @test all(label -> label["demonstration_id"] != "cancel-1", labels)
        partial = delete!(copy(original), "native_execution")
        absent = delete!(copy(partial), "native_preparation")
        wrong_ready = merge(original, obj(native_preparation=obj(ready=merge(ready, obj(trainer=99)))))
        for (name, report) in (("missing", absent), ("partial", partial), ("wrong-ready", wrong_ready))
            source = joinpath(mkdir(joinpath(dir, name)), "capabilities.result.json")
            write_json(source, report)
            destination = joinpath(dir, "$name-replayed")
            @test_throws "native cancellation" C.repromote([source], destination)
            @test !ispath(destination)
        end
    end
end

@testset "Repromotion preserves prepared owned control without cancellation context" begin
    mktempdir() do dir
        source = joinpath(mkdir(joinpath(dir, "owned-control")), "capabilities.result.json")
        key = "human:owned-hero:unit-wounded-lothar:stop"
        events = [
            obj(type="curriculum_control_restore_ready", cycle=128, key=key, actor=3, action=10, teacher_hooks=false),
            obj(type="teacher_attempt", accepted=true, cycle=130, attempt_cycle=130, attempt_id="stop", actor=3, verb="stop"),
            obj(type="war1gus-ai.publish", published=true, cycle=135, actor=3, player=0, verb="stop", actor_ident="unit-wounded-lothar"),
            obj(type="teacher_publication", accepted=true, cycle=135, attempt_cycle=130, attempt_id="stop",
                demonstration_id="stop", actor=3, verb="stop"),
            demonstration(130, "stop"; stage="actor", verb="stop", actor=3),
            demonstration(131, "stop"; stage="action", verb="stop", actor=3),
            obj(type="order_effect", cycle=136, actor=3, before_action=10, after_action=1),
        ]
        ready = obj(type="curriculum_control_preparation_ready", cycle=128, key=key, actor=3, action=10, player=0)
        write_json(source, obj(schema=1, mode="collect", completed=true, race="human",
                               learning_contract=MANIFEST["learning_contract"], events=events,
                               native_preparation=obj(ready=ready, save_sha256="b"^64)))
        destination = joinpath(dir, "replayed")
        result = C.repromote([source], destination)
        @test result[1]["promoted_records"] == 2
        corpus = joinpath(destination, "owned-control", "demonstrations.jsonl")
        labels = [parse_json_object(row) for row in eachline(corpus)]
        @test [(label["stage"], label["command"]["verb"]) for label in labels] == [("actor", "stop"), ("action", "stop")]
    end
end

@testset "Native replay dispatch selects first publication, not queued duplicate" begin
    mktempdir() do dir
        ready = cancellation_ready()
        restored = merge(ready, obj(type="curriculum_restore_ready", teacher_hooks=false))
        first = obj(type="war1gus-ai.publish", published=true, cycle=140, sequence=7, actor=3,
                    player=0, verb="cancel-training", actor_current_action=10, actor_ident="unit-human-town-hall")
        duplicate = merge(first, obj(cycle=150, sequence=8))
        receipt = obj(type="training-cancelled", cycle=151, actor=3, owner=0, ident="unit-peasant",
                      progress=33, refund_gold=350, refund_wood=0)
        replay = mkpath(joinpath(dir, "private-user", "wc1", "logs"))
        source = joinpath(replay, "log_of_stratagus_native.log")
        write(source, "Log( { GameCycle = 151, AiBatch = { Player = 0, Sequence = 7, " *
              "Commands = { { Verb = \"cancel-training\", Actor = 3, X = 0, Y = 0, " *
              "Target = 0 }, } }, Action = \"ai-command-batch\", Flush = 0 } )\n")
        batches, provenance = C.native_executed_batches(dir, ready)
        @test batches == [obj(cycle=151, player=0, sequence=7, verb="cancel-training", actor=3, source=source, line=1)]
        @test provenance == [obj(path=source, sha256=C.checkpoint_digest(source))]
        events = [restored, first, duplicate, receipt]
        key = "human:order:cancel-training"
        @test key in C.report(events, "human", "evaluate", joinpath(dir, "proof.json");
                              prepared=ready, executed_batches=batches, publication_event=first)["proved"]
        @test key ∉ C.report(events, "human", "evaluate", nothing;
                             prepared=ready, executed_batches=batches, publication_event=duplicate)["proved"]
        attempt1 = obj(type="teacher_attempt", accepted=true, cycle=135, attempt_cycle=135,
                       attempt_id="first", actor=3, verb="cancel-training")
        attempt2 = merge(attempt1, obj(cycle=145, attempt_cycle=145, attempt_id="duplicate"))
        teacher1 = obj(type="teacher_publication", accepted=true, cycle=140, attempt_cycle=135,
                       attempt_id="first", demonstration_id="first", actor=3, verb="cancel-training")
        teacher2 = merge(teacher1, obj(cycle=150, attempt_cycle=145, attempt_id="duplicate", demonstration_id="duplicate"))
        timeline = [restored, attempt1, first, teacher1, demonstration(135, "first"),
                    attempt2, duplicate, teacher2, demonstration(145, "duplicate"), receipt]
        corpus = joinpath(dir, "demonstrations.jsonl")
        @test C.promote_corpus(timeline, corpus, "human"; prepared=ready, executed_batches=batches) == 1
        @test [parse_json_object(line)["demonstration_id"] for line in eachline(corpus)] == ["first"]

        run = mkdir(joinpath(dir, "dispatch"))
        compressed = joinpath(run, "demonstrations.jsonl.zst")
        positions = Int[]
        count = C.promote_corpus(timeline, compressed, "human"; prepared=ready, executed_batches=batches,
                                 promoted_positions=positions)
        report = obj(schema=1, mode="collect", completed=true, race="human", promoted_records=count,
                     learning_contract=MANIFEST["learning_contract"], events=copy(timeline),
                     native_preparation=obj(ready=ready), native_execution=obj(sources=provenance, batches=batches))
        C.compact_receipts!(report, compressed, positions)
        path = joinpath(run, "capabilities.result.json.zst")
        write_json(path, report)
        @test read_json(path)["events"][9] == timeline[9]
        @test C.read_capability_report(path)["events"] == timeline
        output = joinpath(dir, "replayed")
        @test only(C.repromote([path], output))["promoted_records"] == 1
        @test promotion_rows(joinpath(output, "dispatch", "demonstrations.jsonl.zst")) == [timeline[5]]
    end
end

@testset "Native save audit requires paid progress and contained builder" begin
    mktempdir() do dir
        ready = obj(cycle=128, player=0, builder=7, foundation=19, trainer=3, researcher=6,
                    building_ident="unit-human-farm", trainee="unit-peasant", upgrade="upgrade-sword1",
                    x=17, y=19, gold=4700, wood=3600, live_server=false)
        prepared = obj(trainer="unit-human-town-hall", trainee="unit-peasant", researcher="unit-human-blacksmith")
        save = joinpath(dir, "cancel-ready.sav.gz")
        function write_save(text)
            open(pipeline(`gzip -c`; stdout=save), "w") do stream
                write(stream, text)
            end
        end
        content = """
            local oldCreateUnit = CreateUnit
            GameCycle = 128
            DefineAllow("upgrade-sword1", "AAAAAAAA")
            Player(0, "name", "Native (human) player", "ai-name", "war1gus-ai",
             "resources", {"gold", 4700, "wood", 3600},
             "timers", {15})
            Unit(7, {"type", "unit-peasant", "player", 0, "removed",
             "orders", {{"action-build"}}})
            Unit(19, {"type", "unit-human-farm", "player", 0, "tile", {17, 19},
             "units-contained", {"U0007"},
             "orders", {{"action-built", "worker", "U0007", "progress", 18, "frame", 1}}})
            Unit(3, {"type", "unit-human-town-hall", "player", 0,
             "orders", {{"action-train", "type", "unit-peasant", "ticks", 12}}})
            Unit(6, {"type", "unit-human-blacksmith", "player", 0,
             "orders", {{"action-research", "upgrade", "upgrade-sword1"}}})
            """
        write_save(content)
        audit = C.saved_job_audit(save, ready, prepared)
        @test (audit["foundation_progress"], audit["training_ticks"], audit["research_timer"], audit["contained_slots"]) ==
              (18, 12, 15, [7])
        for damage in ("\"progress\", 18" => "\"progress\", 0", "\"ticks\", 12" => "\"ticks\", 0",
                       "\"timers\", {15}" => "\"timers\", {0}", "\"units-contained\", {\"U0007\"}" => "",
                       "\"worker\", \"U0007\"" => "\"worker\", \"U0008\"",
                       "\"resources\", {\"gold\", 4700" => "\"resources\", {\"gold\", 4701")
            write_save(replace(content, damage))
            @test_throws ArgumentError C.saved_job_audit(save, ready, prepared)
        end
    end
end
