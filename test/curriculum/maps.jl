function curriculum_map_fixture(dir, race, scenario, seed; size=64, player=0,
                                initialGold=2000, initialWood=1000, kwargs...)
 config = merge(MANIFEST["normal_races"][race],
                obj(; size, race, scenario, player, enemy=(player + 2) % 4,
                    initialGold, initialWood, simulationSeed=seed, kwargs...))
 C.generated_map(dir, config, seed)
 return read(joinpath(dir, "curriculum.sms"), String)
end

function map_unit_positions(script, ident, owner)
 pattern = Regex("CreateUnit\\(\"\\Q$ident\\E\",$owner,\\{(\\d+),(\\d+)\\}\\)")
 return [(parse(Int, m[1]), parse(Int, m[2])) for m in eachmatch(pattern, script)]
end

function diverse_map_resources(script)
 mines = [(parse(Int, m[1]), parse(Int, m[2])) for m in eachmatch(
  r"local mine\d+=CreateUnit\(\"unit-gold-mine\",15,\{(\d+),(\d+)\}\)", script)]
 woods = Tuple{Int,Int}[]
 for m in eachmatch(r"for x=(\d+),(\d+) do for y=(\d+),(\d+) do SetTile\(112,x,y,255\)", script)
  x0, x1, y0, y1 = parse.(Int, m.captures)
  x1 == x0 + 2 && y1 == y0 + 2 && push!(woods, (x0 + 1, y0 + 1))
 end
 return mines, woods
end

@testset "procedural openings offer distinct resources at both map sizes" begin
 mktempdir() do dir
  for size in (64, 128), scenario in ("economy", "opening"), seed in (4201, 4202)
   script = curriculum_map_fixture(dir, "human", scenario, seed; size)
   @test occursin("PresentMap(\"War1gus curriculum\", 4, $size, $size, 1)",
                  read(joinpath(dir, "curriculum.smp"), String))
   @test occursin("SetPlayerData(p, \"Resources\", \"gold\", 2000)", script)
   @test occursin("SetPlayerData(p, \"Resources\", \"wood\", 1000)", script)
   @test occursin("\"native_mode\":\"InitSyncRand-fixed\"", script)
   @test occursin("\"native_init_seed\":$(C.NATIVE_INIT_SEED)", script)
   @test !occursin("SavedGameInfo(", script)
   mines = [(parse(Int, m[1]), parse(Int, m[2])) for m in eachmatch(
    r"(?:mine|farMine)=CreateUnit\(\"unit-gold-mine\",15,\{(\d+),(\d+)\}\)", script)]
   woods = [Tuple(parse.(Int, m.captures)) for m in eachmatch(
    r"for x=(\d+),(\d+) do\s+for y=(\d+),(\d+) do", script)]
   @test length(mines) == length(woods) == 2
   @test maximum(abs, mines[1] .- mines[2]) >= 10
   @test all(0 <= coordinate < size for mine in mines for coordinate in mine)
   @test all(0 <= coordinate < size for patch in woods for coordinate in patch)
  end
 end
end

@testset "recorded layout seeds reproduce the original ordered resource anchors" begin
 # Reference maps from the integer-seeded random.Random generator. The second
 # seed exercises sign handling and more than one seed word.
 mktempdir() do dir
  script = curriculum_map_fixture(dir, "human", "economy-diverse", 4260; startingWorkers=5)
  mines, woods = diverse_map_resources(script)
  @test mines == [(42, 17), (39, 58), (58, 49), (39, 10), (6, 42), (21, 46), (24, 24),
                  (56, 58), (50, 30), (42, 46), (17, 22), (7, 6), (21, 17)]
  @test woods == [(25, 17), (11, 24), (32, 5), (32, 58), (32, 32)]
  script = curriculum_map_fixture(dir, "orc", "economy-diverse", -1234567890123456;
                                  size=128, startingWorkers=5)
  mines, woods = diverse_map_resources(script)
  @test mines == [(90, 90), (21, 18), (10, 40), (106, 109), (42, 7), (24, 25), (88, 120),
                  (70, 8), (106, 18), (21, 109), (70, 55), (54, 89), (73, 89)]
  @test woods == [(25, 18), (11, 25), (64, 5), (64, 122), (64, 64)]
 end
end

@testset "diverse economy keeps real resource choices and four-corner context" begin
 mine_orders, mine_counts = Set{Int}(), Set{Int}()
 mktempdir() do dir
  for size in (64, 128), race in ("human", "orc"), seed in 4260:4275
   opposite = race == "human" ? "orc" : "human"
   seat = (seed - 4260) ÷ 4
   script = curriculum_map_fixture(dir, race, "economy-diverse", seed; size, player=seat, startingWorkers=5)
   halls = [(m[1], parse(Int, m[2]), parse(Int, m[3]), parse(Int, m[4])) for m in eachmatch(
    r"CreateUnit\(\"(unit-(?:human|orc)-town-hall)\",(\d+),\{(\d+),(\d+)\}\)", script)]
   @test length(halls) == 4
   @test Set(owner for (_, owner, _, _) in halls) == Set(0:3)
   @test all(ident == "unit-$(owner == seat ? race : opposite)-town-hall" for (ident, owner, _, _) in halls)
   @test length(Set((x, y) for (_, _, x, y) in halls)) == 4
   _, _, bx, by = only(hall for hall in halls if hall[2] == seat)
   sx = bx < size ÷ 2 ? 1 : -1
   sy = by < size ÷ 2 ? 1 : -1
   mines, woods = diverse_map_resources(script)
   @test 12 <= length(mines) <= 16
   @test allunique(mines)
   @test length(woods) >= 3
   push!(mine_counts, length(mines))
   near = (bx + sx * 5, by + sy * 5)
   @test near in mines
   @test (bx + sx * 8, by + sy * 12) in mines
   @test (bx + sx * 9, by + sy * 5) in woods
   @test (bx - sx * 5, by + sy * 12) in woods
   push!(mine_orders, findfirst(==(near), mines))
   @test any(abs(x - bx) + abs(y - by) >= size ÷ 2 for (x, y) in mines)
   @test all(0 <= x < size - 2 && 0 <= y < size - 2 for (x, y) in mines)
   @test all(1 <= x < size - 1 && 1 <= y < size - 1 for (x, y) in woods)
   @test all(!(mx <= wx + 1 && wx - 1 <= mx + 2 && my <= wy + 1 && wy - 1 <= my + 2)
             for (mx, my) in mines for (wx, wy) in woods)
   forest = Set((x + dx, y + dy) for (x, y) in woods for dx in -1:1 for dy in -1:1)
   for (_, _, hx, hy) in halls
    @test all((hx + dx, hy + dy) ∉ forest for dx in 0:3 for dy in 0:3)
    dx = hx < size ÷ 2 ? 1 : -1
    dy = hy < size ÷ 2 ? 1 : -1
    @test all((hx + dx * (i <= 3 ? i : i - 3), hy + dy * (i <= 3 ? 5 : 4)) ∉ forest for i in 1:5)
   end
   @test occursin("\"type\":\"curriculum_initial_context\"", script)
   @test occursin("GetPlayerData(p,\"Resources\",\"gold\")", script)
   @test occursin("GetUnits('any')", script)
   @test occursin("if p ~= $seat then", script)
  end
 end
 @test length(mine_orders) >= 3
 @test length(mine_counts) >= 3
end

@testset "Worker-only matches require four native openings and the requested pacing receipt" begin
 players = [obj(player=p, race=iseven(p) ? "human" : "orc", active_units=1, gold=2000, wood=1000) for p in 0:3]
 units = [obj(slot=p["player"], owner=p["player"], active=true, ident=MANIFEST["normal_races"][p["race"]]["worker"])
          for p in players]
 append!(units, [obj(slot=4+i, owner=15, active=true, ident="unit-gold-mine", held=50000) for i in 0:3])
 context = obj(; type="curriculum_initial_context", scenario="match", size=64, forest_tiles=108, players, units)
 events = [
  obj(type="curriculum_rng_config", layout_seed=42, lua_seed=42, native_init_seed=C.NATIVE_INIT_SEED, native_mode="InitSyncRand-fixed"),
  obj(type="curriculum_workers", player=2, requested_primary=1, actual_primary=1, actual_owned=1),
  obj(type="curriculum_rules", rebalanced_stats=true),
  obj(type="curriculum_catalog", actor="unit-peasant", verb="build-at", argument="unit-human-first-town-hall"),
  obj(type="curriculum_catalog_end", player=2, count=1, rebalanced_stats=true),
  obj(type="curriculum_match_opponents_ready", cycle=1, player=2, local_player=2, opponents=3),
  [obj(type="curriculum_match_end_stats", player=p, cycle=256) for p in 0:3]...,
  obj(type="curriculum_end", cycle=256, mode="evaluate", outcome="timeout"),
  obj(type="simulation_end", headless=true, frames=0, cycles=256)]
 function observed(receipts...; difficulty=nothing, opening=context, starting_hall=0)
  args = (; mode="evaluate", scenario="match", seat=2, race="human", starting_workers=1,
          starting_hall, starting_roads=0, opponent_ai="classic", difficulty, seed=42, size=64, gold=2000, wood=1000)
  identity = C.curriculum_identity(args.mode, "a"^64)
  return C.observed_report([receipts..., opening, events...], args, obj(simulationSeed=42), 0, identity, nothing)
 end
 result = observed()
 @test result["completed"]
 @test !haskey(result["model_identity"], "difficulty")
 roster = result["initial_context"]["starting_roster"]
 @test roster["requested_halls_per_force"] == 0
 @test all(f["observed_workers"] == 1 && f["observed_halls"] == 0 for f in roster["forces"])
 @test !observed(; starting_hall=1)["completed"]
 for seat in 0:3
  wrong = copy(units)
  wrong[seat+1] = merge(wrong[seat+1], obj(ident="unit-grunt"))
  @test !observed(; opening=merge(context, obj(units=wrong)))["completed"]
  hall = obj(slot=8, owner=seat, active=false, ident="unit-$(players[seat+1]["race"])-town-hall")
  @test !observed(; opening=merge(context, obj(units=[units; hall])))["completed"]
 end
 receipt(level, cooldown) = obj(; type="war1gus-ai.difficulty", level, cooldown)
 for (level, cooldown) in C.DIFFICULTY_COOLDOWNS
  event = receipt(level, cooldown)
  paced = observed(event; difficulty=level)
  @test paced["completed"]
  @test paced["model_identity"] == merge(result["model_identity"], obj(difficulty=level, cooldown=cooldown))
  @test !observed(event)["completed"]
  @test !observed(; difficulty=level)["completed"]
  @test !observed(event, event; difficulty=level)["completed"]
  @test !observed(receipt(level, cooldown+1); difficulty=level)["completed"]
 end
 @test !observed(receipt("hard", 0); difficulty="easy")["completed"]
end

@testset "technology starts with live stat witnesses and locked upgrades" begin
 mktempdir() do dir
  for (race, seed) in (("human", 4211), ("orc", 4212))
   roster = MANIFEST["normal_races"][race]
   script = curriculum_map_fixture(dir, race, "technology", seed; initialGold=50000, initialWood=50000)
   @test !occursin("SetPlayerData(0,\"Allow\",", script)
   opposite = race == "human" ? "orc" : "human"
   enemy_halls = map_unit_positions(script, "unit-$opposite-town-hall", 2)
   @test !isempty(enemy_halls)
   enemy_x, enemy_y = first(enemy_halls)
   for ident in roster["train"]
    ident == roster["worker"] && continue
    witnesses = map_unit_positions(script, ident, 0)
    @test !isempty(witnesses)
    x, y = first(witnesses)
    @test 0 <= x < 64 && 0 <= y < 64
    @test max(abs(x - enemy_x), abs(y - enemy_y)) >= 12
   end
  end
 end
end

@testset "magic has genuine corpses and adjacent hail targets" begin
 mktempdir() do dir
  for (race, seed) in (("human", 4211), ("orc", 4212))
   script = curriculum_map_fixture(dir, race, "magic", seed; initialGold=12000, initialWood=10000)
   front = map_unit_positions(script, race == "human" ? "unit-footman" : "unit-grunt", 0)
   enemy = map_unit_positions(script, race == "human" ? "unit-raider" : "unit-knight", 2)
   @test !isempty(front) && !isempty(enemy)
   @test any(maximum(abs, ally .- hostile) == 1 for ally in front for hostile in enemy)
   if race == "orc"
    @test occursin("local dying=CreateUnit(\"unit-footman\",2,", script)
    @test occursin("DamageUnit(-1,dying,9999)", script)
    @test occursin("CreateUnit(\"unit-necrolyte\",0,", script)
   else
    @test !occursin("DamageUnit(-1,dying,9999)", script)
   end
  end
 end
end
