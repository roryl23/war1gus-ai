@testset "Refinement replay does not ingest holdout or development games" begin
    mktempdir() do root
        for (group, cases) in pairs(Competence.initial_rounds()), case in cases
            dir = mkpath(joinpath(root, String(group), Competence.game_name(case...)))
            write(joinpath(dir, "demonstrations.jsonl"), "training\n")
        end
        candidate = first(Competence.replay_sources(root))
        C.pack_log(candidate)
        for group in ("holdout", "pressure", "teacher")
            dir = mkpath(joinpath(root, group, "orc-1-8347-classic"))
            write(joinpath(dir, "demonstrations.jsonl"), "not training\n")
        end
        sources = Competence.replay_sources(root)
        @test all(path -> C.read_artifact(io -> read(io, String), path) == "training\n", sources)
        for (group, cases) in pairs(Competence.transfer_rounds()), case in cases
            dir = mkpath(joinpath(root, String(group), Competence.game_name(case...)))
            write(joinpath(dir, "demonstrations.jsonl"), "refinement\n")
        end
        transfer = Competence.replay_sources(root, Competence.transfer_rounds())
        @test all(path -> read(path, String) == "refinement\n", transfer)
        @test length(union(sources, transfer)) == 100
        rm(candidate * ".zst")
        @test_throws ArgumentError Competence.replay_sources(root)
    end
end

@testset "Paired evaluation covers every seat without reusing training seeds" begin
    fixtures = Competence.evaluation_fixtures()
    training = Set(c[3] for rounds in (Competence.initial_rounds(), Competence.transfer_rounds())
                   for cases in rounds for c in cases)
    @test all(c -> c[3] ∉ training, fixtures)
    development = Competence.development_fixtures()
    @test all(c -> c[3] ∉ training, development)
    @test isdisjoint(getindex.(development, 3), getindex.(fixtures, 3))
    @test Set((c[1], c[4], c[5]) for c in development) ==
          Set((r, ai, start) for r in ("human", "orc") for (ai, start) in
              (("classic", :standard), ("passive", :roadless)))
    for side in ("human", "orc")
        starts(label) = sort([f[2:4] for f in fixtures if f[1] == side && f[5] == label])
        @test starts(:standard) == starts(:roadless)
        @test first.(starts(:standard)) == collect(0:3)
        @test count(t -> last(t) == "classic", starts(:standard)) == 2
    end
end

@testset "Competence requires skills and a win in the same game" begin
    function row(race, opponent; win=true, attack=true)
        gates = Dict(skill => true for skill in Competence.SKILLS)
        gates["attack"] = attack
        gates["victory"] = win
        return obj(; race, opponent, checkpoint_sha256=repeat("a", 64),
                   opening=opponent == "classic" ? Competence.OPENINGS.roadless : Competence.STANDARD,
                   combat=obj(frontline_spawns=4, kills=3, razings=win ? 1 : 0),
                   progress=obj(; gates, outcome=win ? "victory" : "timeout"))
    end
    games = [row(r, a) for r in ("human", "orc") for a in ("passive", "classic")]
    summary = Competence.summarize(games)
    @test Competence.eligible(summary, obj(passed=true))
    @test !Competence.eligible(summary, obj(passed=false))
    standard_only = Competence.summarize([merge(g, obj(opening=Competence.STANDARD)) for g in games])
    @test !Competence.eligible(standard_only, obj(passed=true))
    games[4] = row("orc", "classic"; attack=false)
    push!(games, row("orc", "classic"; win=false))
    partial = Competence.summarize(games)
    @test !Competence.eligible(partial, obj(passed=true))
    @test partial["by_race_opponent"]["orc-classic"]["complete"] == 1
    @test partial["by_race_opponent"]["orc-classic"]["outcomes"]["victory"] == 1
    @test partial["by_race_opponent"]["orc-classic"]["combat"] == obj(frontline_spawns=8, kills=6, razings=1)
end

@testset "A greedy terminal must close the evaluated decisions" begin
    mktempdir() do output
        args = (; output, seat=2, scenario="match")
        actions = [obj(type="war1gus-ai.action", player=2, candidate=3)]
        model = [obj(type="league_configuration", snapshot_override="source", checkpoint="source", checkpoint_loaded=true,
                     train_player=2, action_selection="greedy", read_only=true),
                 obj(type="network_request", player=2, sequence=0, request_kind="step"),
                 obj(type="decision_scores", player=2, sequence=0, action_selection="greedy", selected=3, collectable=false),
                 obj(type="network_request", player=2, sequence=1, request_kind="end"),
                 obj(type="reward_decomposition", session_id=2, sequence=1, terminal=true),
                 obj(type="episode_finalized", player=2, sequence=1, trained=false),
                 obj(type="server_stop")]
        function check(events)
            write(joinpath(output, "model.jsonl"), join(json_value.(events), '\n'))
            C.check_greedy_evaluation(args, "source", actions, "model.jsonl"; require_terminal=true)
        end
        @test isnothing(check(model))
        for i in eachindex(model)
            @test_throws ArgumentError check(model[eachindex(model) .!= i])
        end
        for (index, change) in ((1, obj(read_only=false)), (3, obj(selected=0)), (3, obj(collectable=true)),
                                (3, obj(action_selection="training_mixture")), (6, obj(trained=true)))
            altered = copy(model)
            altered[index] = merge(model[index], change)
            @test_throws ArgumentError check(altered)
        end
    end
end

@testset "Greedy match progress" begin
    function evaluation(events; race="human", outcome="timeout")
        other = race == "human" ? "orc" : "human"
        players = [obj(player=p, race=iseven(p) ? race : other, active_units=3) for p in 0:3]
        units = [obj(slot=99, ident="unit-gold-mine", owner=15, active=true)]
        for p in players
            owner, side = p["player"], p["race"]
            worker = MANIFEST["normal_races"][side]["worker"]
            for (i, ident) in enumerate(("unit-$side-town-hall", worker, worker))
                push!(units, obj(; slot=10 * owner + i, ident, owner, active=true))
            end
        end
        context = obj(; type="curriculum_initial_context", scenario="match", players, units)
        catalog = obj(type="curriculum_catalog", cycle=0, actor="unit-$race-town-hall", verb="train",
                      argument=MANIFEST["normal_races"][race]["worker"])
        ready = obj(type="curriculum_match_opponents_ready", cycle=1, player=2, local_player=2, opponents=3)
        stats = [obj(type="curriculum_match_end_stats", cycle=8000, player=p["player"], race=p["race"],
                     workers=2, military=0, buildings=1) for p in players]
        finished = obj(type="curriculum_catalog_end", cycle=8000, player=2, count=1, rebalanced_stats=true)
        terminal = obj(; type="curriculum_end", cycle=8000, mode="evaluate", outcome)
        return C.report([context, catalog, ready, events..., stats..., finished, terminal], race, "evaluate", nothing;
                        model_identity=C.curriculum_identity("evaluate", repeat("a", 64)),
                        completed=true, expected_player=2, initial_context=context)
    end
    publish(cycle, actor, actor_ident, verb; args...) = obj(; type="war1gus-ai.publish", cycle, actor, actor_ident,
        verb, player=2, published=true, actor_current_action=1, args...)
    order(cycle, actor, before_action, after_action) = obj(; type="order_effect", cycle, actor, before_action, after_action)
    train(c, actor, producer, unit, ident) = [
        publish(c, actor, producer, "train"; argument_value=ident, argument_type=ident), order(c+3, actor, 1, 10),
        obj(; type="unit_spawn_effect", cycle=c+500, actor, unit, ident, owner=2), order(c+501, actor, 10, 1)]
    build(c, actor, worker, unit, ident, x) = [
        publish(c, actor, worker, "build-at"; argument_type=ident, argument_x=x, argument_y=13), order(c+3, actor, 1, 17),
        obj(; type="construction_start_effect", cycle=c+50, actor, unit, ident, owner=2, x, y=13),
        obj(; type="unit_spawn_effect", cycle=c+900, actor=-1, unit, ident, owner=2, x, y=13), order(c+901, actor, 17, 1)]
    deposit(cycle, actor, resource, amount; player=2) = obj(; type="resource_deposit_effect", cycle, actor, player, resource, amount)

    @testset "Native totals vs. linked gates: $race" for (race, worker, front) in
            (("human", "unit-peasant", "unit-footman"), ("orc", "unit-peon", "unit-grunt"))
        hall, barracks = "unit-$race-town-hall", "unit-$race-barracks"
        gather = [publish(20, 22, worker, "resource"; argument_target=99),
                  publish(40, 23, worker, "resource-location"; argument_x=16, argument_y=20),
                  deposit(250, 22, "gold", 100), deposit(300, 23, "wood", 75), deposit(500, 22, "gold", 100),
                  deposit(510, 12, "wood", 100; player=1)]
        first_job, next_job = train(600, 21, hall, 40, worker), train(1200, 21, hall, 41, worker)
        farm = build(1800, 22, worker, 42, "unit-$race-farm", 17)
        base = build(2800, 23, worker, 43, barracks, 21)
        recruit = train(3800, 43, barracks, 44, front)
        result = evaluation([gather; first_job; next_job; farm; base; recruit]; race)
        progress = C.match_progress(parse_json_object(json_value(result)), 2)
        @test progress == obj(gold=200, wood=75, workers=2, farms=1, barracks=1, military=1, damage=0,
                              outcome="timeout", cycles=8000, gates=Dict("gather" => true, "workers" => true,
                                  "construction" => true, "military" => true, "attack" => false, "victory" => false))

        # Both resources were banked, but only one has the worker's order. A
        # second spawn without its own job entry and a foundation aren't proofs.
        partial = evaluation([gather[1], gather[3:end]..., first_job..., next_job[1], next_job[3],
                              farm..., base[1:3]..., recruit[1]]; race, outcome="victory")
        score = C.match_progress(partial, 2)
        @test (score["wood"], score["workers"], score["barracks"], score["military"]) == (75, 2, 0, 0)
        @test score["gates"] == Dict("gather" => false, "workers" => false, "construction" => false,
                                    "military" => false, "attack" => false, "victory" => true)
    end

    @testset "Damage belongs to an active order and live unit slots" begin
        attack(c, target=11) = publish(c, 44, "unit-footman", "attack"; argument_target=target)
        hit(c, target=11) = obj(type="execution_damage", cycle=c, actor=44, target=target, amount=7)
        spawn = obj(type="unit_spawn_effect", cycle=500, actor=43, unit=44, ident="unit-footman", owner=2)
        stop = publish(635, 44, "unit-footman", "stop")
        events = [spawn, order(510, 44, 1, 6), hit(520), order(530, 44, 6, 1), # automatic
                  attack(600), hit(601), order(603, 44, 1, 6), hit(620, 12), # early / wrong target
                  publish(630, 22, "unit-peasant", "stop"), merge(stop, obj(published=false)),
                  hit(640), hit(660), # only these two belong to a successful explicit attack
                  attack(670), hit(680), order(690, 44, 6, 1), # reissue without a new order
                  attack(700), order(703, 44, 1, 6), merge(stop, obj(cycle=710)), hit(720), order(730, 44, 6, 1),
                  attack(740), order(743, 44, 1, 6), order(750, 44, 6, 1), order(760, 44, 1, 6), hit(770),
                  merge(spawn, obj(cycle=780, owner=0)), attack(790), order(793, 44, 1, 6), hit(800)]
        score = C.match_progress(evaluation(events), 2)
        @test score["damage"] == 14 && score["gates"]["attack"]
        for target in (21, 99, 100) # friendly, neutral, unknown
            result = evaluation([spawn, attack(600, target), order(603, 44, 1, 6), hit(620, target)])
            @test !C.match_progress(result, 2)["gates"]["attack"]
        end
        preloaded = evaluation([attack(600), order(603, 44, 1, 6), hit(620)])
        push!(preloaded["initial_context"]["units"], obj(slot=44, ident="unit-footman", owner=2, active=true))
        @test C.match_progress(preloaded, 2)["damage"] == 0
    end

    @testset "Reject incomplete or mixed matches" begin
        result = evaluation([])
        @test_throws ArgumentError C.match_progress(result, 1)
        @test_throws ArgumentError C.match_progress(merge(result, obj(completed=false)), 2)
        for flags in (obj(read_only=false), obj(eval_training_mixture=true), obj(selection="greedy-prefix-then-teacher"))
            identity = merge(result["model_identity"], flags)
            @test_throws ArgumentError C.match_progress(merge(result, obj(model_identity=identity)), 2)
        end
        for kind in ("teacher_attempt", "war1gus-ai.prefix-handoff", "war1gus-ai.demonstration")
            @test_throws ArgumentError C.match_progress(evaluation([obj(type=kind, cycle=100)]), 2)
        end
        for kind in ("curriculum_match_opponents_ready", "curriculum_match_end_stats", "curriculum_end")
            events = filter(e -> e["type"] != kind, result["events"])
            @test_throws ArgumentError C.match_progress(merge(result, obj(; events)), 2)
        end
    end
end
