@testset "Parallel model startup keeps the selected port leased until engine exit" begin
    held = Ref(0)
    function can_lease(port)
        socket = UDPSocket()
        try
            return bind(socket, ip"127.0.0.1", port)
        finally
            close(socket)
        end
    end
    @test_throws ErrorException C.with_model_port() do port
        held[] = port
        @test !can_lease(port)
        C.with_model_port() do other
            @test other != port
            server = listen(ip"127.0.0.1", port)
            close(server)
        end
        @test !can_lease(port)
        error("engine failed to start")
    end
    @test can_lease(held[])
end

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

@testset "Refitting rejects shared games across differently packed shards" begin
    mktempdir() do root
        function shard(name, games)
            dir = mkdir(joinpath(root, name))
            path = joinpath(dir, Competence.REPLAY)
            write(path, join(games))
            write_json(joinpath(dir, "replay.json.zst"),
                       obj(sha256=C.checkpoint_digest(path), sources=[obj(sha256=g) for g in games]))
            return dir
        end
        early = shard("early", ["a", "b"])
        later = shard("later", ["c", "b"])
        seen = Set{String}()
        Competence.verified_replay(early, seen)
        @test_throws ArgumentError Competence.verified_replay(later, seen)
        write(joinpath(early, Competence.REPLAY), "modified")
        @test_throws ArgumentError Competence.verified_replay(early)
    end
end

@testset "Paired evaluation covers every seat without reusing training seeds" begin
    fixtures = Competence.evaluation_fixtures()
    training = Set(c[3] for rounds in (Competence.initial_rounds(), Competence.transfer_rounds(),
                                       Competence.skirmish_rounds(), Competence.finishing_rounds(),
                                       Competence.recovery_rounds(), Competence.expansion_rounds(), Competence.siege_rounds())
                   for cases in rounds for c in cases)
    @test all(c -> c[3] ∉ training, fixtures)
    development = Competence.development_fixtures()
    @test all(c -> c[3] ∉ training, development)
    @test isdisjoint(getindex.(development, 3), getindex.(fixtures, 3))
    @test Set((c[1], c[4], c[5]) for c in development) ==
          Set((r, ai, start) for r in ("human", "orc") for (ai, start) in
              (("classic", :standard), ("passive", :roadless), ("passive", :solo), ("passive", :settlers)))
    calibration = Competence.calibration_fixtures()
    @test isdisjoint(getindex.(calibration, 3), union(training, getindex.(development, 3), getindex.(fixtures, 3)))
    ending = Competence.endgame_fixtures()
    @test isdisjoint(getindex.(ending, 3), union(training, getindex.(development, 3),
                                               getindex.(fixtures, 3), getindex.(calibration, 3)))
    @test Set((r, a, o) for (r, _, _, a, o) in ending) ==
          Set((r, a, o) for r in ("human", "orc") for a in ("classic", "passive") for o in keys(Competence.OPENINGS))
    towns = Competence.town_fixtures()
    @test isdisjoint(getindex.(towns, 3), union(training, getindex.(development, 3), getindex.(fixtures, 3),
                                              getindex.(ending, 3), getindex.(calibration, 3)))
    @test Set((r, a, o) for (r, _, _, a, o) in towns) ==
          Set((r, a, o) for r in ("human", "orc") for a in ("classic", "passive") for o in (:solo, :settlers))
    early, classic = Competence.pressure_fixtures(), Competence.classic_fixtures()
    reserved = union(training, getindex.(fixtures, 3), getindex.(development, 3), getindex.(calibration, 3),
                     getindex.(towns, 3), getindex.(ending, 3))
    @test isdisjoint(getindex.(early, 3), reserved)
    @test isdisjoint(getindex.(classic, 3), union(reserved, getindex.(early, 3)))
    siege = Competence.siege_rounds()
    @test all(c -> c[4] == "classic" && 0 < c[6] < c[5], Iterators.flatten(siege))
    @test Set(c[1:2] for c in siege.field) == Set((r, s) for r in ("human", "orc") for s in 0:3)
    deploy, fronts = Competence.deployment_fixtures(), Competence.front_fixtures()
    @test intersect(deploy, ending) == Competence.pressure_endgames(:standard)
    @test isdisjoint(getindex.(deploy, 3), union(training, getindex.(classic, 3), getindex.(fixtures, 3),
                                               getindex.(calibration, 3), getindex.(towns, 3)))
    screen = Competence.deployment_checks()
    used = union(reserved, getindex.(early, 3), getindex.(classic, 3), getindex.(deploy, 3))
    @test isdisjoint(getindex.(screen, 3), used)
    @test isdisjoint(getindex.(fronts, 3), union(used, getindex.(screen, 3)))
    for panel in (deploy, screen, fronts)
        @test all(c -> c[4] == "classic", panel)
        @test Set((r, start) for (r, _, _, _, start) in panel) ==
              Set((r, start) for r in ("human", "orc") for start in keys(Competence.OPENINGS))
        @test Set(c[1:2] for c in panel) == Set((r, s) for r in ("human", "orc") for s in 0:3)
    end
    for opening in keys(Competence.OPENINGS)
        late = Competence.pressure_endgames(opening)
        @test late ⊆ ending && sort(first.(late)) == ["human", "orc"]
        @test all(f -> f[4:5] == ("classic", opening), late)
    end
    @test sort(getindex.(early, 2)) == collect(0:3)
    @test sort(first.(early)) == ["human", "human", "orc", "orc"]
    @test all(f -> f[4] == "classic", [early; classic])
    @test length(unique(getindex.(classic, 3))) == 8
    @test Set(f[1:2] for f in classic) == Set((side, seat) for side in ("human", "orc") for seat in 0:3)
    @test Set((f[4], f[5]) for f in calibration) ==
          Set((ai, opening) for ai in ("classic", "passive") for opening in keys(Competence.SKIRMISH_OPENINGS))
    for side in ("human", "orc")
        starts(label) = sort([f[2:4] for f in fixtures if f[1] == side && f[5] == label])
        @test starts(:standard) == starts(:roadless)
        @test first.(starts(:standard)) == collect(0:3)
        @test count(t -> last(t) == "classic", starts(:standard)) == 2
    end
end

@testset "Pressure search distinguishes real finishes from partial wins and timeouts" begin
    function game(outcome, enemies; attack=true, cycles=48000, cancellations=0, repeated_holds=0)
        gates = Dict(skill => skill != "attack" || attack for skill in Competence.SKILLS)
        gates["victory"] = outcome == "victory"
        return obj(progress=obj(; outcome, gates, cycles, cancellations, repeated_holds), combat=obj(enemy_units=enemies))
    end
    rank(games...) = Competence.pressure_rank(Competence.pressure_score(games))
    timeout = game("timeout", 1)
    win = game("victory", 0)
    @test rank(win, game("timeout", 30)) > rank(game("victory", 0; attack=false), timeout)
    @test rank(timeout) > rank(game("defeat", 0; cycles=3000))
    @test rank(timeout) > rank(game("timeout", 3))
    @test rank(timeout) > rank(game("timeout", 0; cancellations=10))
    @test rank(timeout) > rank(game("timeout", 0; repeated_holds=10))
    @test rank(game("victory", 0; cycles=38000)) > rank(win)
    @test rank(game("victory", 0; attack=false), timeout) == rank(game("timeout", 0; attack=false), timeout)
    keeps = Competence.preserves_games
    @test keeps([win, timeout], [win, win])
    @test !keeps([win, timeout], [timeout, win])
    @test !keeps([timeout, timeout], [win, game("defeat", 1)])
    @test !keeps([timeout, timeout], [win, game("timeout", 1; attack=false)])
    @test !keeps([timeout], [game("victory", 0; repeated_holds=1)])
end

@testset "Competence requires skills and a win in the same game" begin
    function row(race, opponent; win=true, attack=true)
        gates = Dict(skill => true for skill in Competence.SKILLS)
        gates["attack"] = attack
        gates["victory"] = win
        return obj(; race, opponent, checkpoint_sha256=repeat("a", 64),
                   opening=opponent == "classic" ? Competence.OPENINGS.roadless : Competence.STANDARD,
                   combat=obj(frontline_spawns=4, kills=3, razings=win ? 1 : 0),
                   progress=obj(; gates, orders=40, road_orders=3, cancellations=1, outcome=win ? "victory" : "timeout"))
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
    @test partial["by_race_opponent"]["orc-classic"]["orders"] == obj(orders=80, road_orders=6, cancellations=2)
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
                              orders=7, road_orders=0, cancellations=0, repeated_holds=0, minimum_gap=20,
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

    @testset "Order churn excludes failed and opponent publications" begin
        road = publish(10, 21, "unit-human-town-hall", "build-at"; argument_type="unit-road")
        cancel = publish(40, 33, "unit-human-lumber-mill", "cancel-research")
        result = evaluation([road, merge(road, obj(cycle=20, player=0)), merge(road, obj(cycle=30, published=false)),
                             cancel, merge(cancel, obj(cycle=50, published=false)),
                             merge(cancel, obj(cycle=60, verb="research")), merge(cancel, obj(cycle=70, verb="cancel-training"))])
        score = C.match_progress(result, 2)
        @test (score["orders"], score["road_orders"], score["cancellations"]) == (4, 1, 2)
        @test !score["gates"]["construction"]
        hold = publish(80, 33, "unit-human-lumber-mill", "stand-ground")
        holds = [hold, merge(hold, obj(cycle=90, actor=34)), merge(hold, obj(cycle=100, published=false)),
                 merge(hold, obj(cycle=110)), merge(hold, obj(cycle=120, verb="research")), merge(hold, obj(cycle=130))]
        @test C.match_progress(evaluation(holds), 2)["repeated_holds"] == 1
    end

    @testset "Pacing counts only our successful commands, not attempts or waits" begin
        start = publish(10, 22, "unit-peasant", "resource")
        function paced(last)
            events = [start, merge(start, obj(cycle=12, player=1)), merge(start, obj(cycle=16, published=false)),
                      merge(start, obj(cycle=last))]
            result = evaluation(events)
            result["model_identity"]["cooldown"] = 150
            return C.match_progress(result, 2)
        end
        @test paced(160)["minimum_gap"] == 150
        @test paced(210)["orders"] == 2
        @test_throws ArgumentError paced(159)
        @test C.match_progress(evaluation([start]), 2)["minimum_gap"] === nothing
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
