function league_events(checkpoint, snapshot, outcomes; seats=0:3, map="arena.smp", first_seed=100)
    events = Dict{String,Any}[]
    for (i, seat) in enumerate(seats)
        seed = first_seed + i
        id = string("evaluate-", lpad(i, 6, '0'), "-", string(seed; base=16))
        push!(events, obj(; type="schedule", match_id=id, map, train_player=seat, seed=string(seed),
                          mode="evaluate", action_selection="greedy", training_temperature=nothing,
                          timeout_cycles=300, checkpoint="$checkpoint.jls", league_snapshot="$snapshot.jls"))
    end
    # Simulate concurrent workers: all matches start before the last one finishes first.
    for i in eachindex(outcomes)
        push!(events, obj(; type="match_start", match_id=events[i]["match_id"], map,
                          mode="evaluate", command=["war1gus", "--league-evaluate"]))
    end
    for i in reverse(eachindex(outcomes))
        row, outcome = events[i], outcomes[i]
        match_id = row["match_id"]
        record = obj(; type="rollout_terminal", mode="evaluate", match_id, map, outcome,
                     cycles=outcome == "timeout" ? 300 : 200, trainable_player=row["train_player"], seed=first_seed+i,
                     produced_units=outcome == "timeout" ? 0 : 3, completed_buildings=1, kills=2, razings=1)
        performance = obj(checkpoint_loaded=true, checkpoint_before_sha256=checkpoint,
                          checkpoint_after_sha256=checkpoint, snapshot_sha256=snapshot,
                          updates_before=7, updates_after=7, ppo_updates=0, collected_steps=0,
                          discarded_steps=0, terminal_collected=false, decisions=40, learner_decisions=10)
        push!(events, obj(; type="evaluation_record", match_id, record), obj(; type="match_complete", match_id, performance))
    end
    matches = length(outcomes)
    counts = obj(; matches, wins=count(==("win"), outcomes), losses=count(==("loss"), outcomes),
                 draws=count(==("draw"), outcomes), timeouts=count(==("timeout"), outcomes))
    metrics = merge(counts, obj(win_rate=counts["wins"] / matches, per_map=Dict(map => counts)))
    push!(events, obj(; type="evaluation_aggregate", complete=true, action_selection="greedy", metrics),
          obj(; type="orchestration_complete", mode="evaluate", failures=0, matches))
    return events
end

@testset "Paired greedy league evaluations" begin
    mktempdir() do dir
        a, b, c = repeat("a", 64), repeat("b", 64), repeat("c", 64)
        mixed = ["win", "loss", "draw", "timeout"]
        stalls = fill("timeout", 4)
        forward = league_events(a, b, mixed)
        backward = league_events(b, a, stalls)
        function save(name, events)
            path = joinpath(dir, name)
            open(path, "w") do io
                for event in events
                    println(io, json_value(event))
                end
            end
            return path
        end
        compare(left, right=backward) = C.league_comparison(save("candidate.jsonl", left), save("baseline.jsonl", right))
        report = compare(forward)
        @test report["passed"] === true
        @test report["candidate"]["activity"] == obj(games_producing_units=3, produced_units=9,
                                                       completed_buildings=4, kills=8, razings=4)
        @test report["candidate"]["win_rate"] == 0.25
        @test report["candidate"]["checkpoint_sha256"] == a
        @test report["candidate"]["snapshot_sha256"] == b
        @test report["baseline"]["activity"]["games_producing_units"] == 0
        @test report["baseline"]["timeouts"] == 4
        @test report["baseline"]["checkpoint_sha256"] == b
        @test !compare(league_events(a, b, stalls))["passed"]
        @test !compare(forward, league_events(b, a, mixed))["passed"]
        @test !compare(backward, forward)["passed"]

        @test_throws ArgumentError compare(forward, forward)
        @test_throws ArgumentError compare(forward, league_events(b, c, stalls))
        @test_throws ArgumentError compare(forward, league_events(c, a, stalls))
        @test_throws ArgumentError compare(forward, league_events(b, a, stalls; first_seed=200))
        @test_throws ArgumentError compare(forward, league_events(b, a, stalls; map="other.smp"))
        @test_throws ArgumentError compare(forward, league_events(b, a, stalls; seats=3:-1:0))
        seats = (0, 1, 2, 2)
        @test_throws ArgumentError compare(league_events(a, b, mixed; seats), league_events(b, a, stalls; seats))

        for corrupt in (
            e -> (e[1]["action_selection"] = "training_mixture"),
            e -> (e[end-1]["action_selection"] = "training_mixture"),
            e -> (e[9]["record"]["trainable_player"] = 0),
            e -> (e[9]["record"]["cycles"] = 200),
            e -> (e[9]["record"]["produced_units"] = -1),
            e -> (e[10]["performance"]["checkpoint_after_sha256"] = c),
            e -> (e[10]["performance"]["snapshot_sha256"] = c),
            e -> (e[10]["performance"]["updates_after"] = 8),
            e -> (e[10]["performance"]["ppo_updates"] = 1),
            e -> (e[10]["performance"]["collected_steps"] = 5),
            e -> (e[end-1]["metrics"]["wins"] = 4),
            e -> (e[end]["failures"] = 1),
            e -> reverse!(e, 9, 10), # completion before its terminal
            e -> deleteat!(e, 9:10),
            e -> insert!(e, 11, e[10]),
            e -> pop!(e),
        )
            events = deepcopy(forward)
            corrupt(events)
            @test_throws ArgumentError compare(events)
        end
    end
end
