function teacher_lua51()
    for name in ("lua5.1", "lua")
        path = Sys.which(name)
        isnothing(path) && continue
        probe = `$path -e "assert(_VERSION == 'Lua 5.1')"`
        success(pipeline(probe; stdout=devnull, stderr=devnull)) && return path
    end
    return nothing
end

function teacher_lines(path, script, env...)
    cmd = addenv(`$path -`, "CURRICULUM_TEST_LUA" => joinpath(C.PACKAGE, "curriculum.lua"), env...)
    return readlines(pipeline(cmd; stdin=IOBuffer(script)))
end

@testset "Lua teacher interactions" begin
    interpreter = teacher_lua51()
    if isnothing(interpreter)
        @test_skip "Lua 5.1 is unavailable"
    else
        @testset "Model prefix handoff normalizes invalid or protected actor: protected=$protected" for protected in (false, true)
            script = raw"""
                local protected = os.getenv("PREFIX_TEST_PROTECTED") == "1"
                GameCycle = 10
                Map = {Info = {MapWidth = 64, MapHeight = 64}}
                Players = {}
                stratagus = {gameData = {AIState = {
                   war1gusPrefixReceipts = {[1] = {steps = 1, handedOff = false,
                                                    lastSequence = 0}},
                   war1gusSelectionStages = {[1] = {kind = "action",
                       actor = {slot = protected and 1 or 99, ident = "unit-peon"}}},
                   war1gusRewardBookkeeping = {}, war1gusAiEnded = {}
                }}}
                function AiExternalDecisionAuthority() return true end
                function GetWar1gusAiServer() return nil end
                function AiPlayer() return 1 end
                function DefineAi() end
                function GetUnits(player)
                   return protected and {1, 2} or {1}
                end
                function GetUnitBoolFlag() return false end
                function GetUnitVariable(slot, field, subfield)
                   if field == "Ident" then
                      return slot == 1 and "unit-peon" or "unit-orc-town-hall"
                   end
                   if field == "Player" then return 1 end
                   if field == "HitPoints" then return 100 end
                   if field == "Active" then return true end
                   if field == "PosX" or field == "PosY" then return 10 end
                   if field == "CurrentAction" then
                      return protected and slot == 1 and 20 or 1
                   end
                   return 0
                end
                function GetUnitTypeData(ident, field, resource)
                   local hall = ident == "unit-orc-town-hall"
                   if field == "Building" then return hall end
                   if field == "CanStore" then return hall and resource == "gold" end
                   if field == "CanAttack" then return false end
                   return 0
                end
                function GetPlayerData() return 0 end
                function AiUnitOnMap() return true end
                dofile(os.getenv("PREFIX_TEST_AI_LUA"))
                War1gusAI()
                """
            lines = teacher_lines(interpreter, script,
                "WAR1GUS_AI_COLLECT_DEMONSTRATIONS" => "1",
                "WAR1GUS_AI_PREFIX_CYCLES" => "10",
                "PREFIX_TEST_AI_LUA" => joinpath(C.ROOT, "scripts", "ai", "war1gus_ai.lua"),
                "PREFIX_TEST_PROTECTED" => (protected ? "1" : "0"))
            handoff = only(event for event in C.parse_events(lines)
                           if event["type"] == "war1gus-ai.prefix-handoff")
            @test handoff["cycle"] == 10
            @test handoff["stage"] == "actor"
            @test handoff["root"] === true
            @test handoff["pending_free"] === true
            @test handoff["model_steps"] == 1
        end

        @testset "Teacher attack waits for matching native damage" begin
            lines = teacher_lines(interpreter, raw"""
                GameCycle = 10
                Map = {Info = {MapWidth = 64, MapHeight = 64}}
                local slots = {
                   [3] = {ident = 'unit-footman', owner = 0, x = 10, action = 6},
                   [5] = {ident = 'unit-footman', owner = 0, x = 12, action = 6},
                   [4] = {ident = 'unit-human-town-hall', owner = 0, x = 3, action = 1},
                   [10] = {ident = 'unit-grunt', owner = 1, x = 11, action = 1},
                   [11] = {ident = 'unit-grunt', owner = 1, x = 14, action = 1}
                }
                local triggers, diagnostics = {}, {}
                function GetUnits(player)
                   if player == 0 then return {3, 5, 4} end
                   if player == 1 then return {10, 11} end
                   if player == 'any' then return {3, 5, 4, 10, 11} end
                   return {}
                end
                function AiUnitOnMap(slot) return slots[slot] ~= nil end
                function GetUnitVariable(slot, field, subfield)
                   local unit = assert(slots[slot], 'unknown unit slot')
                   if field == 'Ident' then return unit.ident end
                   if field == 'Player' then return unit.owner end
                   if field == 'PosX' then return unit.x end
                   if field == 'PosY' then return 10 end
                   if field == 'CurrentAction' then return unit.action end
                   if field == 'HitPoints' then return unit.hp or 100 end
                   if field == 'AttackRange' then return 3 end
                   if field == 'Active' then return true end
                   if field == 'Idle' then return false end
                   return 0
                end
                function GetUnitTypeData(ident, field, resource)
                   if field == 'CanAttack' then return ident == 'unit-footman' end
                   if field == 'Building' then return ident == 'unit-human-town-hall' end
                   if field == 'TileWidth' or field == 'TileHeight' then return 1 end
                   if field == 'MaxAttackRange' then return 3 end
                   return 0
                end
                function GetPlayerData() return 0 end
                function AiActionCatalog() return {} end
                function AiCanPublishCommandBatch(player, batch)
                   return player == 0 and #batch == 1 and
                      batch[1].actor == 3 and batch[1].verb == 'stand-ground'
                end
                function AiSetExecutionDiagnostics(enabled) return enabled end
                function AiDrainExecutionDiagnostics()
                   local result = diagnostics
                   diagnostics = {}
                   return result, 0
                end
                function AddTrigger(condition, action)
                   triggers[#triggers + 1] = {condition = condition, action = action}
                end
                dofile(os.getenv('CURRICULUM_TEST_LUA'))
                War1gusCurriculumInstall({
                   mode = 'collect', scenario = 'combat', player = 0, enemy = 1,
                   race = 'human', worker = 'unit-peasant', first_hall = 'unit-human-town-hall',
                   catapult_hold_fire = 'unit-ballista-noattack', train = {},
                   research = {}, spells = {}, buildings = {}, capabilities = {},
                   timeout = 512, map = 'attack-gate-test'
                })
                local function expect(label, expected)
                   local proposal = War1gusAiTeacherProposal(0)
                   assert((proposal and proposal.verb or nil) == expected,
                      label .. ': unexpected proposal ' .. tostring(proposal and proposal.verb))
                   print('attack-gate:' .. label)
                end
                local function drain(actor, target, amount, cycle)
                   GameCycle = cycle
                   diagnostics = {{kind = 'damage', cycle = cycle, actor = actor,
                                   target = target, amount = amount, x = 11, y = 10}}
                   assert(triggers[1].condition())
                   triggers[1].action()
                end
                expect('baseline', 'stand-ground')
                local attack = {actor = 3, verb = 'attack', argument = 10}
                assert(War1gusAiTeacherEvent('publication', 0, attack, 10, 1, true, nil, 1))
                expect('accepted-attack', nil)
                assert(not War1gusAiTeacherEvent('publication', 0,
                   {actor = 3, verb = 'attack', argument = 11}, 10, 2, false, 'rejected', 2))
                expect('rejected-replacement', nil)
                drain(3, 10, 5, 10)
                expect('same-cycle-damage', nil)
                drain(5, 10, 5, 11)
                expect('wrong-actor-damage', nil)
                drain(3, 11, 5, 12)
                expect('wrong-target-damage', nil)
                drain(3, 10, 0, 13)
                expect('zero-damage', nil)
                drain(3, 10, 5, 14)
                expect('matching-damage', 'stand-ground')
                GameCycle = 15
                assert(War1gusAiTeacherEvent('publication', 0, attack, 15, 3, true, nil, 3))
                expect('second-accepted-attack', nil)
                slots[3].action = 1
                expect('attack-order-ended', 'stand-ground')
                slots[3].action = 6
                expect('cleared-order-remains-clear', 'stand-ground')
                """)
            @test filter(startswith("attack-gate:"), lines) == [
                "attack-gate:baseline", "attack-gate:accepted-attack",
                "attack-gate:rejected-replacement", "attack-gate:same-cycle-damage",
                "attack-gate:wrong-actor-damage", "attack-gate:wrong-target-damage",
                "attack-gate:zero-damage", "attack-gate:matching-damage",
                "attack-gate:second-accepted-attack", "attack-gate:attack-order-ended",
                "attack-gate:cleared-order-remains-clear",
            ]
            damage = [(e["cycle"], e["actor"], e["target"], e["amount"])
                      for e in C.parse_events(lines) if e["type"] == "execution_damage"]
            @test damage == [
                (10, 3, 10, 5), (11, 5, 10, 5), (12, 3, 11, 5),
                (13, 3, 10, 0), (14, 3, 10, 5),
            ]
        end

        @testset "Match teacher" begin
            fixture = read(joinpath(@__DIR__, "match_teacher.lua"), String)
            run_match(script; race="orc") = teacher_lines(interpreter, fixture * script,
                "MATCH_TEST_RACE" => race)
            proposals(lines) = filter(startswith("match:"), lines)

            @testset "Roadless opening: $race, $count workers" for (race, count) in (("human", 3), ("orc", 5))
                lines = run_match(raw"""
                    local small = race == 'human'
                    road, supply, demand = false, 3, small and 3 or 5
                    if small then harvesters(2, 1) else harvesters(3, 2) end
                    install()
                    propose()
                    road = true
                    gold = gold - 50
                    propose()
                    put(10, farm)
                    supply, gold, wood = 7, gold - 500, wood - 300
                    if small then
                       propose()
                       put(5, worker, 20, 1)
                       demand, gold = 4, gold - 350
                       propose()
                       put(6, worker, 20, 2)
                       demand, gold = 5, gold - 350
                    end
                    propose()
                    """; race)
                @test proposals(lines) == [
                    "match:1:build-at:unit-road",
                    "match:2:build-at:unit-$race-farm",
                    fill("match:1:train:unit-peasant", 5 - count)...,
                    "match:2:build-at:unit-$race-barracks",
                ]
            end

            @testset "Recover a missing resource without losing cargo or orders" begin
                lines = run_match(raw"""
                    harvesters(5, 0)
                    gold, wood, supply = 350, 0, 6
                    install()
                    propose()
                    slots[1].action = 10
                    propose()
                    slots[1].action, gold = 1, 349
                    propose()
                    gold, supply = 500, 5
                    propose()
                    wood = 300
                    slots[2].held, slots[3].inside, slots[4].action = 100, true, 17
                    propose()
                    slots[5].action, slots[5].held = 1, 100
                    propose()
                    slots[5].held = 0
                    propose()
                    -- Only slot 6 is still harvesting. No idle builder or trainee fits.
                    for i = 2, 5 do put(i, worker, 17) end
                    propose()
                    harvesters(0, 4)
                    put(6, worker)
                    propose()
                    """)
                @test proposals(lines) == [
                    "match:1:train:unit-peon",
                    "match:none", "match:none", "match:none",
                    "match:5:build-at:unit-orc-farm",
                    "match:5:return-goods:1",
                    "match:5:resource-location:30,10",
                    "match:none",
                    "match:6:resource:9",
                ]
            end

            @testset "Fill the line, then expand only on sustained surplus" begin
                lines = run_match(raw"""
                    harvesters(3, 2)
                    put(10, farm)
                    put(11, barracks)
                    put(15, front)
                    put(16, front)
                    demand, gold, wood = 7, 1400, 500
                    install()
                    propose()
                    slots[11].action, slots[11].argument = 10, 'unit-ogre'
                    propose()
                    slots[11].argument, gold = front, 1399
                    propose()
                    gold = 1400
                    propose()
                    put(12, barracks, 13)
                    propose()
                    supply = 9
                    propose()
                    -- A prefix builder has already committed a farm, even
                    -- though its foundation and the teacher trial are absent.
                    slots[2].action, slots[2].argument = 17, farm
                    supply, gold, slots[12].action = 16, 899, 1
                    propose()
                    slots[2].action, slots[2].argument = 20, ''
                    -- One place remains but the original barracks has claimed it.
                    supply, gold, slots[12].action = 8, 400, 1
                    propose()
                    supply = 9
                    propose()
                    """)
                @test proposals(lines) == [
                    "match:11:train:unit-grunt",
                    "match:none",
                    "match:1:train:unit-peon",
                    "match:2:build-at:unit-orc-barracks",
                    "match:1:train:unit-peon",
                    "match:2:build-at:unit-orc-farm",
                    "match:none", "match:none",
                    "match:12:train:unit-grunt",
                ]
            end

            @testset "Rebuild a depleted army without starving existing production" begin
                lines = run_match(raw"""
                    harvesters(3, 2)
                    put(10, farm)
                    put(11, barracks, 10).argument = front
                    gold, wood = 2199, 500
                    install()
                    propose()
                    gold = 2200
                    propose()
                    put(12, barracks)
                    gold = 5000
                    propose()
                    slots[12].action, slots[12].argument = 10, front
                    propose()
                    put(13, barracks, 10).argument = front
                    propose()
                    """)
                @test proposals(lines) == [
                    "match:none", "match:2:build-at:unit-orc-barracks",
                    "match:12:train:unit-grunt", "match:2:build-at:unit-orc-barracks",
                    "match:none",
                ]
            end

            @testset "Parallel barracks release only on their own births" begin
                lines = run_match(raw"""
                    harvesters(5, 2)
                    put(11, barracks)
                    put(12, barracks)
                    install()
                    publish(propose(), 'first')
                    slots[11].action, slots[11].argument = 10, front
                    drain(11)
                    publish(propose(), 'second')
                    slots[12].action, slots[12].argument = 10, front
                    drain(12)
                    slots[11].action, slots[12].action = 1, 1
                    propose()
                    local function birth(cycle, actor, unit)
                       put(unit, front)
                       drain(cycle, {{kind = 'spawn', cycle = cycle, actor = actor,
                           owner = 1, ident = front, unit = unit, x = 10, y = 10}})
                       propose()
                    end
                    birth(13, 12, 15)
                    birth(14, 11, 16)
                    """)
                @test proposals(lines) == [
                    "match:11:train:unit-grunt", "match:12:train:unit-grunt", "match:none",
                    "match:12:train:unit-grunt", "match:11:train:unit-grunt",
                ]
                events = C.parse_events(lines)
                @test [(e["attempt_id"], e["actor"], e["unit"], e["key"]) for e in events
                       if e["type"] == "command_effect"] == [
                    ("second", 12, 15, "orc:train:unit-grunt"),
                    ("first", 11, 16, "orc:train:unit-grunt"),
                ]
            end

            @testset "Finish a nearby base even if our hall is gone: $race" for race in ("human", "orc")
                lines = run_match(raw"""
                    slots[1] = nil
                    put(15, front)
                    put(20, worker, 1, 0, 2, 14)
                    put(21, barracks, 1, 0, 3, 31)
                    install()
                    propose()
                    put(1, hall, 13)
                    put(22, barracks, 1, 0, 2, 16)
                    propose()
                    slots[15].action = 6
                    propose()
                    """; race)
                @test proposals(lines) == ["match:15:attack:20", "match:15:attack:22", "match:none"]
            end

            @testset "Prefer production over a distant worker but engage close threats" begin
                lines = run_match(raw"""
                    harvesters(3, 2)
                    gold, wood = 0, 0
                    put(15, front)
                    put(20, worker, 1, 0, 2, 24)
                    put(21, barracks, 1, 0, 2, 31)
                    install()
                    publish(propose(), 'push')
                    put(22, front, 1, 0, 2, 13)
                    propose()
                    slots[15].action = 6
                    drain(11)
                    propose()
                    drain(12, {{kind = 'damage', cycle = 12, actor = 15, target = 21,
                                amount = 5, x = 31, y = 10}})
                    slots[15].action = 1
                    propose()
                    """)
                @test proposals(lines) == [
                    "match:15:attack:21", "match:none", "match:none", "match:15:attack:22",
                ]
            end
        end

        @testset "Teacher releases proven train after replacement death and retries timeout: newborn_dies=$newborn_dies" for newborn_dies in (false, true)
            script = raw"""
                GameCycle = 10
                Map = {Info = {MapWidth = 64, MapHeight = 64}}
                Players = {}
                for player = 0, 3 do
                   Players[player] = {IsEnemy = function() return false end}
                end
                local slots = {
                   [4] = {ident = 'unit-orc-town-hall', owner = 1, action = 1},
                   [331] = {ident = 'unit-orc-barracks', owner = 1, action = 1},
                   [637] = {ident = 'unit-grunt', owner = 1, action = 1}
                }
                local diagnostics, triggers = {}, {}
                local legal = true
                function GetUnits(player)
                   local result = {}
                   for _, slot in ipairs({4, 331, 637, 662}) do
                      if slots[slot] and (player == 'any' or slots[slot].owner == player) then
                         result[#result + 1] = slot
                      end
                   end
                   return result
                end
                function AiUnitOnMap(slot) return slots[slot] ~= nil end
                function GetUnitVariable(slot, field, subfield)
                   local unit = assert(slots[slot], 'unknown slot')
                   if field == 'Ident' then return unit.ident end
                   if field == 'Player' then return unit.owner end
                   if field == 'CurrentAction' then return unit.action end
                   if field == 'CurrentOrderArgument' then
                      return unit.action == 10 and 'unit-grunt' or ''
                   end
                   if field == 'HitPoints' then return 70 end
                   if field == 'PosX' or field == 'PosY' then return 12 end
                   if field == 'Active' then return true end
                   if field == 'Idle' then return unit.action == 1 end
                   return 0
                end
                function GetUnitTypeData(ident, field, resource)
                   if field == 'Building' then
                      return ident == 'unit-orc-town-hall' or ident == 'unit-orc-barracks'
                   end
                   if field == 'Costs' then return ident == 'unit-grunt' and resource == 'gold' and 400 or 0 end
                   return 0
                end
                function GetPlayerData(player, name, resource)
                   if name == 'Resources' then return resource == 'gold' and 1000 or 1000 end
                   if name == 'Supply' then return 10 end
                   if name == 'Demand' then return 1 end
                   return 0
                end
                function AiActionCatalog()
                   return {{actor = 'unit-orc-barracks', verb = 'train', argument = 'unit-grunt'}}
                end
                function AiCanPublishCommandBatch(player, batch)
                   return legal and player == 1 and #batch == 1 and
                      batch[1].actor == 331 and batch[1].verb == 'train' and
                      batch[1].argument == 'unit-grunt'
                end
                function AiSetExecutionDiagnostics(enabled) return enabled end
                function AiDrainExecutionDiagnostics()
                   local result = diagnostics
                   diagnostics = {}
                   return result, 0
                end
                function AddTrigger(condition, action)
                   triggers[#triggers + 1] = {condition = condition, action = action}
                end
                function GetThisPlayer() return 1 end
                dofile(os.getenv('CURRICULUM_TEST_LUA'))
                War1gusCurriculumInstall({
                   mode = 'collect', scenario = 'match', player = 1, enemy = 2,
                   race = 'orc', worker = 'unit-peon', first_hall = 'unit-orc-first-town-hall',
                   train = {}, research = {}, spells = {}, buildings = {},
                   capabilities = {{key = 'orc:train:unit-grunt', kind = 'unit',
                                    id = 'unit-grunt', verb = 'train'}},
                   effectTimeout = 8, timeout = 512, map = 'linked-train-test'
                })
                local function propose(verb)
                   local order = War1gusAiTeacherProposal(1)
                   assert((order and order.verb or nil) == verb,
                      'unexpected proposal ' .. tostring(order and order.verb))
                   return order
                end
                local function drain(cycle, events)
                   GameCycle = cycle
                   diagnostics = events or {}
                   -- Match adds three terminal triggers before the shared diagnostic
                   -- drain; the final three callbacks are speed, observer and timeout.
                   local trigger = triggers[#triggers - 3]
                   assert(trigger.condition())
                   trigger.action()
                end
                local first = propose('train')
                assert(War1gusAiTeacherEvent('publication', 1, first, 10, 'first',
                                            true, 'published', 'first'))
                slots[331].action = 10
                drain(11)
                local function spawn(cycle, actor, owner, ident, unit)
                   return {kind = 'spawn', cycle = cycle, actor = actor,
                           owner = owner, ident = ident, unit = unit, x = 12, y = 12}
                end
                drain(12, {spawn(10, 331, 1, 'unit-grunt', 660)})
                drain(13, {spawn(13, 99, 1, 'unit-grunt', 661)})
                drain(14, {spawn(14, 331, 2, 'unit-grunt', 663)})
                drain(15, {spawn(15, 331, 1, 'unit-ogre', 664)})
                slots[331].action = 1
                assert(propose(nil) == nil, 'unrelated native birth released producer')
                -- A prior own grunt dies while the barracks trains a replacement.
                slots[637] = nil
                slots[662] = {ident = 'unit-grunt', owner = 1, action = 1}
                drain(20, {spawn(20, 331, 1, 'unit-grunt', 662)})
                if os.getenv('CURRICULUM_TEST_NEWBORN_DIES') == '1' then
                   slots[662] = nil
                end
                GameCycle = 21
                local second = propose('train')
                assert(War1gusAiTeacherEvent('publication', 1, second, 21, 'second',
                                            true, 'published', 'second'))
                slots[331].action = 10
                drain(22)
                slots[331].action = 1
                drain(23)
                legal = false
                GameCycle = 33
                assert(propose(nil) == nil, 'native preflight must still gate timed-out offer')
                legal = true
                assert(propose('train'), 'effect timeout permanently blacklisted valid producer')
                """
            lines = teacher_lines(interpreter, script,
                "CURRICULUM_TEST_NEWBORN_DIES" => (newborn_dies ? "1" : "0"))
            events = C.parse_events(lines)
            effect = only(e for e in events if e["type"] == "command_effect" &&
                          field(e, "key") == "orc:train:unit-grunt")
            @test effect["attempt_id"] == "first"
            @test effect["unit"] == 662
            @test effect["evidence"] == "native-unit-ready"
            @test effect["before"] == 1
            @test effect["after"] == (newborn_dies ? 0 : 1)
            @test any(e -> e["type"] == "command_no_effect" &&
                           field(e, "attempt_id") == "second" &&
                           field(e, "reason") == "effect-timeout", events)
        end

        @testset "Teacher summon requires matching spell and caster native birth" begin
            lines = teacher_lines(interpreter, raw"""
                GameCycle = 10
                Map = {Info = {MapWidth = 64, MapHeight = 64}}
                local slots = {
                   [42] = {ident = 'unit-warlock', owner = 1, action = 1}
                }
                local diagnostics, triggers = {}, {}
                function GetUnits(player)
                   local result = {}
                   for _, slot in ipairs({42, 100, 101}) do
                      if slots[slot] and (player == 'any' or slots[slot].owner == player) then
                         result[#result + 1] = slot
                      end
                   end
                   return result
                end
                function AiUnitOnMap(slot) return slots[slot] ~= nil end
                function GetUnitVariable(slot, field, subfield)
                   local unit = assert(slots[slot], 'unknown unit slot')
                   if field == 'Ident' then return unit.ident end
                   if field == 'Player' then return unit.owner end
                   if field == 'CurrentAction' then return unit.action end
                   if field == 'HitPoints' then return 70 end
                   if field == 'PosX' or field == 'PosY' then return 10 end
                   if field == 'Active' or field == 'Idle' then return true end
                   return 0
                end
                function GetUnitTypeData() return 0 end
                function GetPlayerData() return 0 end
                function AiActionCatalog() return {} end
                function AiCanPublishCommandBatch() return false end
                function AiSetExecutionDiagnostics(enabled) return enabled end
                function AiDrainExecutionDiagnostics()
                   local result = diagnostics
                   diagnostics = {}
                   return result, 0
                end
                function AddTrigger(condition, action)
                   triggers[#triggers + 1] = {condition = condition, action = action}
                end
                dofile(os.getenv('CURRICULUM_TEST_LUA'))
                War1gusCurriculumInstall({
                   mode = 'collect', scenario = 'combat', player = 1, enemy = 2,
                   race = 'orc', worker = 'unit-peon', first_hall = 'unit-orc-first-town-hall',
                   train = {}, research = {}, spells = {}, buildings = {},
                   capabilities = {
                      {key = 'orc:summon:unit-scorpion', kind = 'unit',
                       id = 'unit-scorpion', verb = 'cast-position',
                       argument = 'spell-summon-scorpions'},
                      {key = 'orc:cast-auto:spell-summon-daemon', kind = 'autocast',
                       id = 'spell-summon-daemon', effect_kind = 'unit',
                       effect_id = 'unit-daemon', verb = 'cast-auto'}
                   },
                   effectTimeout = 100, timeout = 512, map = 'linked-spell-test'
                })
                local function drain(cycle, events)
                   GameCycle, diagnostics = cycle, events
                   assert(triggers[1].condition())
                   triggers[1].action()
                end
                local function spawn(cycle, actor, owner, ident, unit)
                   return {kind = 'spawn', cycle = cycle, actor = actor, owner = owner,
                           ident = ident, unit = unit, x = 10, y = 10}
                end
                local function spell(cycle, actor, ident, automatic)
                   return {kind = 'spell', cycle = cycle, actor = actor,
                           spell = ident, automatic = automatic, x = 10, y = 10}
                end
                local manual = {actor = 42, verb = 'cast-position',
                                argument = {spell = 'spell-summon-scorpions', x = 10, y = 10}}
                assert(War1gusAiTeacherEvent('publication', 1, manual, 10, 'manual',
                                            true, 'published', 'manual'))
                drain(11, {spawn(10, 42, 1, 'unit-scorpion', 90)})
                drain(12, {spawn(12, 43, 1, 'unit-scorpion', 91)})
                drain(13, {spawn(13, 42, 2, 'unit-scorpion', 92)})
                drain(14, {spawn(14, 42, 1, 'unit-daemon', 93)})
                drain(15, {spell(15, 43, 'spell-summon-scorpions', false)})
                drain(16, {spell(16, 42, 'spell-summon-scorpions', true)})
                GameCycle = 17
                War1gusAiTeacherProposal(1)
                -- The spawn occurs *before* the native spell receipt in the same
                -- diagnostic drain. The new summon dies before Lua polls the trial.
                slots[100] = {ident = 'unit-scorpion', owner = 1, action = 1}
                drain(20, {spawn(20, 42, 1, 'unit-scorpion', 100),
                           spell(20, 42, 'spell-summon-scorpions', false)})
                slots[100] = nil
                GameCycle = 21
                War1gusAiTeacherProposal(1)
                local automatic = {actor = 42, verb = 'cast-auto',
                                   argument = 'spell-summon-daemon'}
                assert(War1gusAiTeacherEvent('publication', 1, automatic, 21, 'auto',
                                            true, 'published', 'auto'))
                drain(22, {spawn(22, 42, 1, 'unit-daemon', 101),
                           spell(22, 42, 'spell-summon-daemon', false)})
                GameCycle = 23
                War1gusAiTeacherProposal(1)
                slots[101] = {ident = 'unit-daemon', owner = 1, action = 1}
                drain(24, {spawn(24, 42, 1, 'unit-daemon', 101),
                           spell(24, 42, 'spell-summon-daemon', true)})
                GameCycle = 25
                War1gusAiTeacherProposal(1)
                """)
            effects = [(e["attempt_id"], e["key"], e["unit"], e["before"], e["after"], e["evidence"])
                       for e in C.parse_events(lines) if e["type"] == "command_effect"]
            @test effects == [
                ("manual", "orc:summon:unit-scorpion", 100, 0, 0, "native-unit-ready"),
                ("auto", "orc:cast-auto:spell-summon-daemon", 101, 0, 1, "native-unit-ready"),
            ]
        end
    end
end
