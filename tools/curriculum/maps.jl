# Layout seeds are part of the recorded curriculum. Julia's MersenneTwister
# uses a different stream; use MT19937 with random.Random's integer seeding,
# high-bit rejection sampling and Fisher-Yates order for these maps only.
mutable struct LayoutRandom
 state::Vector{UInt32}
 index::Int
end

function LayoutRandom(seed::Integer)
 # init_by_array takes the magnitude in little-endian 32-bit words. Unsigned
 # conversion also preserves the magnitude of typemin(Int).
 magnitude = seed isa BigInt ? abs(seed) : unsigned(abs(seed))
 words = cld(ndigits(magnitude; base=2), 32)
 state = Vector{UInt32}(undef, 624)
 state[1] = UInt32(19650218)
 for i in 2:624
  x = state[i - 1]
  state[i] = UInt32(1812433253) * (x ⊻ (x >> 30)) + UInt32(i - 1)
 end
 i = 2
 keyed = max(624, words)
 for k in 0:(keyed + 623 - 1)
  x = state[i - 1]
  mix = x ⊻ (x >> 30)
  if k < keyed
   j = k % words
   key = (magnitude >> (32 * j)) % UInt32
   state[i] = (state[i] ⊻ (mix * UInt32(1664525))) + key + UInt32(j)
  else
   state[i] = (state[i] ⊻ (mix * UInt32(1566083941))) - UInt32(i - 1)
  end
  if i == 624
   state[1] = state[end]
   i = 2
  else
   i += 1
  end
 end
 state[1] = 0x80000000
 return LayoutRandom(state, 1)
end

function layout_word!(rng::LayoutRandom)
 # Twist one word at a time, in the same order as a full in-place twist.
 state, i = rng.state, rng.index
 rng.index = i == 624 ? 1 : i + 1
 bits = (state[i] & 0x80000000) | (state[rng.index] & 0x7fffffff)
 x = state[mod1(i + 397, 624)] ⊻ (bits >> 1)
 isodd(bits) && (x ⊻= 0x9908b0df)
 state[i] = x
 x ⊻= x >> 11
 x ⊻= (x << 7) & 0x9d2c5680
 x ⊻= (x << 15) & 0xefc60000
 return x ⊻ (x >> 18)
end

function layout_randint(rng, lo, hi)
 n = hi - lo + 1
 shift = leading_zeros(UInt32(n))
 while true
  value = Int(layout_word!(rng) >> shift)
  value < n && return lo + value
 end
end

function layout_shuffle!(rng, items)
 for i in length(items):-1:2
  j = layout_randint(rng, 1, i)
  items[i], items[j] = items[j], items[i]
 end
 return items
end

inward(pos, size) = pos < size ÷ 2 ? 1 : -1

function diverse_economy_layout(size, base_x, base_y, sx, sy, rng)
 corners = [(x, y) for x in (base_x, size - 1 - base_x) for y in (base_y, size - 1 - base_y)]
 # Reserve the halls, road and five-worker lanes before adding neutral anchors.
 occupied = copy(corners)
 for (x, y) in corners, offset in (4, 5), i in 1:5
  push!(occupied, (x + inward(x, size) * i, y + inward(y, size) * offset))
 end
 push!(occupied, (base_x + sx * 4, base_y))
 mines = [(base_x + sx * 5, base_y + sy * 5), (base_x + sx * 8, base_y + sy * 12)]
 for (x, y) in corners
  (x, y) == (base_x, base_y) && continue
  push!(mines, (x + inward(x, size) * 5, y + inward(y, size) * 5))
 end
 woods = [(base_x + sx * 9, base_y + sy * 5), (base_x - sx * 5, base_y + sy * 12)]
 append!(occupied, woods)
 append!(occupied, mines)
 # Every additional anchor needs five tiles of clearance, at least as much
 # as any existing hall, resource or worker lane.
 function place!(anchors, x, y)
  4 <= x < size - 5 && 4 <= y < size - 5 || return false
  for (ox, oy) in occupied
   max(abs(x - ox), abs(y - oy)) >= 5 || return false
  end
  push!(anchors, (x, y))
  push!(occupied, (x, y))
  return true
 end
 middle = size ÷ 2
 place!(woods, middle, 5)
 place!(woods, middle, size - 6)
 centers = [(middle, middle), (middle + 6, middle), (middle - 6, middle),
            (middle, middle + 6), (middle, middle - 6)]
 layout_shuffle!(rng, centers)
 any(pos -> place!(woods, pos...), centers) ||
  throw(ArgumentError("diverse economy cannot place a central forest"))

 # Keep x outermost: the order before shuffling matters for recorded seeds.
 coords = sort!(unique!([6, size - 7, (8:max(8, size ÷ 8):(size - 9))...]))
 grid = [(x, y) for x in coords for y in coords]
 layout_shuffle!(rng, grid)
 target = layout_randint(rng, 12, 16)
 for (x, y) in grid
  place!(mines, x + layout_randint(rng, -2, 2), y + layout_randint(rng, -2, 2))
  length(mines) == target && break
 end
 length(mines) >= target || throw(ArgumentError("diverse economy resource layout cannot fit this seed"))
 return layout_shuffle!(rng, mines), woods
end

function map_resources(layout, rng)
 (; scenario, size, base_x, base_y, ex, ey, sx, sy) = layout
 # These two draws precede the diverse-layout shuffle even on maps that do
 # not display the far mine.
 fx = base_x + sx * (size ÷ 2 - layout_randint(rng, 6, 14))
 fy = base_y + sy * (size ÷ 3 - layout_randint(rng, 4, 10))
 if scenario in ("match", "economy-diverse")
  if scenario == "match"
   corners = [(x, y) for x in (base_x, ex) for y in (base_y, ey)]
   woods = [(x + inward(x, size) * dx, y + inward(y, size) * dy)
            for (x, y) in corners for (dx, dy) in ((12, 2), (10, 12), (3, 12))]
   mines = [(x + inward(x, size) * 5, y + inward(y, size) * 5) for (x, y) in corners]
  else
   mines, woods = diverse_economy_layout(size, base_x, base_y, sx, sy, rng)
  end
  wood_script = join(("for x=$(x-1),$(x+1) do for y=$(y-1),$(y+1) do SetTile(112,x,y,255) end end"
                      for (x, y) in woods), "\n")
  mine_script = join(("local mine$(i-1)=CreateUnit(\"unit-gold-mine\",15,{$x,$y})\nSetResourcesHeld(mine$(i-1),50000)"
                      for (i, (x, y)) in enumerate(mines)), "\n")
  return wood_script, mine_script
 end
 far = lua(scenario in ("economy", "opening"))
 wx, wy = base_x + sx * 14, base_y + sy * 5
 fwx, fwy = fx + sx * 8, fy + sy * 5
 wood_script = """
 for x=$(wx-1),$(wx+1) do
    for y=$(wy-1),$(wy+1) do
       if x >= 0 and x < $size and y >= 0 and y < $size then SetTile(112,x,y,255) end
    end
 end
 if $far then
    for x=$(fwx-1),$(fwx+1) do
       for y=$(fwy-1),$(fwy+1) do
          if x >= 0 and x < $size and y >= 0 and y < $size then SetTile(112,x,y,255) end
       end
    end
 end"""
 mine_script = """
 local mine=CreateUnit("unit-gold-mine",15,{$(base_x + sx * 5),$(base_y + sy * 5)})
 SetResourcesHeld(mine,50000)
 if $far then
    local farMine=CreateUnit("unit-gold-mine",15,{$fx,$fy})
    SetResourcesHeld(farMine,50000)
 end"""
 return wood_script, mine_script
end

const MAP_SPELL_UPGRADES = (
 "upgrade-healing", "upgrade-far-seeing", "upgrade-invisibility", "upgrade-scorpion",
 "upgrade-rain-of-fire", "upgrade-water-elemental", "upgrade-raise-dead", "upgrade-dark-vision",
 "upgrade-unholy-armor", "upgrade-spider", "upgrade-poison-cloud", "upgrade-daemon",
 "upgrade-hail", "upgrade-freeze",
)
const MAP_CASTERS = ("unit-cleric", "unit-conjurer", "unit-sorceress", "unit-necrolyte", "unit-warlock")

function map_setup(layout, config)
 (; scenario, race, seat, enemy, worker, hall, base_x, base_y, sx, sy, starting_workers) = layout
 human = race == "human"
 opponent = human ? "unit-raider" : "unit-knight"
 escort = human ? "unit-archer" : "unit-spearman"
 setup = String[]
 # Roster coordinates are relative to the hall and point towards midfield.
 function place(unit, dx, dy; owner=seat, name=nothing)
  prefix = isnothing(name) ? "" : "local $name="
  push!(setup, "$(prefix)CreateUnit($(lua(unit)),$owner,{$(base_x + sx * dx),$(base_y + sy * dy)})")
 end
 mana(name) = push!(setup, "SetUnitVariable($name,\"Mana\",GetUnitVariable($name,\"Mana\",\"Max\"))")
 allow(upgrade, status) = push!(setup, "SetPlayerData($seat,\"Allow\",$(lua(upgrade)),$(lua(status)))")
 function corpse(name, dx, dy)
  place("unit-footman", dx, dy; owner=enemy, name)
  push!(setup, "DamageUnit(-1,$name,9999)")
 end
 if scenario != "opening" && layout.starting_hall == 1
  place(hall, 0, 0)
 end
 if scenario == "control"
  control = config["control"]
  if control["category"] in ("owned-summon", "owned-hero-summon")
   # Summons must be cast during preparation, never preplaced on the map.
   place(control["caster"], 24, 8; name="controlCaster")
   mana("controlCaster")
   allow(control["upgrade"], "R")
   if control["category"] == "owned-summon" && control["unit"] == "unit-the-dead" &&
      control["spell"] == "spell-raise-dead" && control["verb"] in ("move", "stop")
    # The preparation cast is two tiles to the right, even on a mirrored map.
    corpse("controlRaiseDeadCorpse", 24 + 2 * sx, 8)
   end
  else
   place(control["unit"], 24, 8; name="controlActor")
  end
  if control["verb"] == "attack"
   # Reveal the opponent outside the actor's own sight. For artillery the
   # ranged escort draws the opponent towards the catapult.
   artillery = control["unit"] == chopsuffix(config["catapult_hold_fire"], "-noattack")
   place(artillery ? escort : worker, artillery ? 27 : 30, 8)
   place(opponent, artillery ? 31 : 34, 8; owner=enemy)
  end
 elseif scenario == "cancellation"
  prepared = config["prepared"]
  place(prepared["researcher"], 7, 9)
  # Completed farms for the training job are separate from the foundation.
  for i in 0:(max(1, (starting_workers + 1) ÷ 4) - 1)
   place(prepared["building"], -7, 8 + i * 6)
  end
  allow(prepared["upgrade"], "A")
 elseif scenario in ("magic", "modes", "combat", "technology")
  for (i, unit) in enumerate(config["buildings"])
   index = i - 1
   unit == hall || place(unit, (index % 3) * 6, 8 + (index ÷ 3) * 6)
  end
  if scenario != "technology"
   for upgrade in config["research"]
    upgrade in MAP_SPELL_UPGRADES && allow(upgrade, "R")
   end
  end
  spell, actor = field(config, "magicSpell"), field(config, "magicActor")
  auto = scenario == "magic" && field(config, "magicPreference") == "auto"
  focused = auto && spell in ("spell-summon-scorpions", "spell-summon-spiders", "spell-poison-cloud",
                              "spell-raise-dead", "spell-invisibility")
  for (i, unit) in enumerate(config["train"])
   unit == worker && continue
   index = i - 1
   daemon = auto && !human && spell == "spell-summon-daemon" && unit == actor
   if unit == actor && (focused || daemon)
    dx, dy = 26, 4
   elseif scenario == "magic" && human && unit == "unit-sorceress"
    # Keep the hail caster out of sight until a shield order reaches the ally.
    dx, dy = 20, 35
   elseif scenario == "magic" && unit in MAP_CASTERS
    dx, dy = 16 + index % 3, 11 + index ÷ 3
   elseif scenario == "technology"
    dx, dy = -(2 + (index % 3) * 3), 8 + (index ÷ 3) * 3
   else
    dx, dy = i, 22
   end
   if scenario == "technology" && unit in MAP_CASTERS
    name = "researchCaster$index"
    place(unit, dx, dy; name)
    mana(name)
   else
    place(unit, dx, dy; name=daemon && unit == "unit-warlock" ? "autoCaster" : nothing)
    if auto && human && unit == "unit-cleric" && unit == actor && spell == "spell-invisibility"
     place("unit-footman", dx + 1, dy)
    end
   end
  end
  if scenario == "magic"
   magic_encounters!(setup, layout, config, (; place, corpse, allow), (; auto, focused, spell, actor))
  elseif scenario == "technology" && human
   place("unit-footman", -7, 13; name="researchPatient")
   push!(setup, "DamageUnit(-1,researchPatient,15)")
  elseif scenario == "combat"
   place(human ? "unit-lothar" : "unit-grizelda", 3, 24)
   place(human ? "unit-wounded-lothar" : "unit-garona", 4, 26)
  end
 elseif scenario == "cargo"
  # Set both the resource kind and amount before the first AI callback.
  for (offset, resource) in enumerate(("gold", "wood"))
   name = "cargo_$resource"
   place(worker, offset, 9; name)
   push!(setup, "Unit($name,{\"resources-held\",100,\"current-resource\",$(lua(resource))})")
  end
 end
 return join(setup, "\n")
end

function magic_encounters!(setup, layout, config, roster, magic)
 (; race, enemy, sx, sy) = layout
 (; place, corpse, allow) = roster
 (; auto, focused, spell, actor) = magic
 human = race == "human"
 frontliner = human ? "unit-footman" : "unit-grunt"
 opponent = human ? "unit-raider" : "unit-knight"
 escort = human ? "unit-archer" : "unit-spearman"
 # A separated escort can follow real movement rather than an adjacent no-op.
 place(escort, 1, 32)
 place(escort, 3, 31)
 place(config["train"][2], 7, 32)
 if auto && !isnothing(spell) && !isempty(spell)
  place(frontliner, 23, 14)
  place(frontliner, 24, 15)
  place(opponent, 24, 14; owner=enemy)
  place(opponent, 25, 15; owner=enemy)
  if focused && spell != "spell-invisibility"
   if spell == "spell-poison-cloud"
    # A compact front exposes targets to randomly scattered native missiles.
    for x in 33:35, y in 6:8
     place(opponent, x, y; owner=enemy)
    end
   else
    for (i, (x, y)) in enumerate(((29, 6), (29, 7), (30, 6)))
     if spell == "spell-raise-dead"
      corpse("focusedCorpse$(i-1)", x, y)
     else
      place(opponent, x, y; owner=enemy)
     end
    end
    if spell == "spell-raise-dead"
     # Corpses have zero priority. Live enemies draw the native selector.
     place("unit-knight", 33, 6; owner=enemy)
     place("unit-knight", 33, 7; owner=enemy)
    end
   end
  end
  if human && actor == "unit-medivh"
   place("unit-footman", -4, 18)
   place("unit-raider", -2, 18; owner=enemy)
  end
 end
 place(human ? "unit-archer" : "unit-grunt", 20, 12; name="wounded")
 push!(setup, "DamageUnit(-1,wounded,15)")
 summoner = human ? "unit-conjurer" : "unit-warlock"
 late_summon = auto && spell in ("spell-summon-elemental", "spell-summon-daemon")
 for offset in 0:1
  named = human && late_summon && actor == summoner && offset == 1
  place(summoner, 21 + offset, 10 + offset * 2; name=named ? "autoCaster" : nothing)
 end
 place(frontliner, 13, 21)
 place(opponent, 14, 22; owner=enemy)
 place(opponent, 17, 25; owner=enemy)
 if human
  # Independent lanes keep shield and spider targets away from the artillery.
  for (ax, ox, y) in ((25, 26, 35), (-4, -3, 17))
   place("unit-footman", ax, y)
   place("unit-raider", ox, y; owner=enemy)
  end
  named = auto && spell == "spell-summon-daemon" && actor == "unit-medivh"
  hero = focused && actor == "unit-medivh" ? (26, 4) : (-6, 17)
  place("unit-medivh", hero...; name=named ? "autoCaster" : nothing)
  place("unit-medivh", 19, 14)
  allow("upgrade-spider", "R")
  allow("upgrade-daemon", "R")
 else
  for (x, y) in ((24, 8), (26, 9))
   place("unit-necrolyte", x, y)
   corpse("dying", x, y + 2)
  end
 end
 if late_summon && actor in ("unit-conjurer", "unit-warlock", "unit-medivh")
  # The opening fight is over by the time casters regenerate to 100 mana.
  # Bring a new enemy cluster into range only after that native threshold.
  push!(setup, """
  AddTrigger(function()
     if GameCycle < 1920 then return false end
     if not AiUnitOnMap(autoCaster) then return true end
     return GetUnitVariable(autoCaster,"Mana") >= 100
  end, function()
     if not AiUnitOnMap(autoCaster) then return false end
     local x = math.max(6, math.min(Map.Info.MapWidth - 7, GetUnitVariable(autoCaster,"PosX")))
     local y = math.max(6, math.min(Map.Info.MapHeight - 7, GetUnitVariable(autoCaster,"PosY")))
     for _, pos in ipairs({{3,2},{3,3},{4,2}}) do
        CreateUnit($(lua(opponent)),$enemy,{x+$sx*pos[1],y+$sy*pos[2]})
     end
     return false
  end)""")
 end
end

function initial_map_context(scenario)
 return """

 local initialUnits, initialPlayers = {}, {}
 for _,slot in ipairs(GetUnits('any')) do
    initialUnits[#initialUnits + 1] = '{"slot":' .. slot .. ',"owner":' .. GetUnitVariable(slot,"Player")
       .. ',"ident":' .. string.format("%q",GetUnitVariable(slot,"Ident"))
       .. ',"x":' .. GetUnitVariable(slot,"PosX")
       .. ',"y":' .. GetUnitVariable(slot,"PosY")
       .. ',"active":' .. (GetUnitVariable(slot,"Active") and 'true' or 'false')
       .. ',"held":' .. (tonumber(GetUnitVariable(slot,"ResourcesHeld")) or 0) .. '}'
 end
 for p=0,3 do
    local owned=0
    for _,slot in ipairs(GetUnits(p)) do
       if GetUnitVariable(slot,"Active") then owned=owned+1 end
    end
    initialPlayers[#initialPlayers + 1] = '{"player":' .. p
       .. ',"race":' .. string.format("%q",GetPlayerData(p,"RaceName"))
       .. ',"gold":' .. GetPlayerData(p,"Resources","gold")
       .. ',"wood":' .. GetPlayerData(p,"Resources","wood")
       .. ',"active_units":' .. owned .. '}'
 end
 local forestTiles=0
 for y=0,Map.Info.MapHeight-1 do for x=0,Map.Info.MapWidth-1 do
    if GetTileTerrainHasFlag(x,y,'forest') then forestTiles=forestTiles+1 end
 end end
 print('{"type":"curriculum_initial_context","scenario":' .. string.format("%q",$(lua(scenario))) .. ',"size":' .. Map.Info.MapWidth
    .. ',"forest_tiles":' .. forestTiles
    .. ',"players":[' .. table.concat(initialPlayers,',')
    .. '],"units":[' .. table.concat(initialUnits,',') .. ']}')
 """
end

function map_corners(layout)
 (; scenario, size, seat, enemy, hall, worker, opposite, base_x, base_y, ex, ey,
    sx, sy, starting_workers, starting_roads) = layout
 guard = lua(opposite == "orc" ? "unit-grunt" : "unit-footman")
 enemy_hall = lua("unit-$opposite-town-hall")
 guards_y = scenario == "economy-diverse" ? ey + sy * 3 : ey - sy * 5
 guards = "for i=1,3 do CreateUnit($guard,$enemy,{$ex - $sx * i,$guards_y}) end"
 other_hall = "CreateUnit($enemy_hall,$enemy,{$ex,$ey})"
 if !(scenario in ("economy-diverse", "match"))
  return "SetStartView(p, $base_x, $base_y)", "$other_hall\n$guards", "\n"
 end
 a, b = (p for p in 0:3 if p != seat && p != enemy)
 views = "SetStartView(p, (p == $seat or p == $b) and $base_x or $ex, (p == $seat or p == $a) and $base_y or $ey)"
 rival_worker = lua(opposite == "orc" ? "unit-peon" : "unit-peasant")
 mid = size ÷ 2
 if scenario == "match"
  # Mirror the selected seat's opening without preplacing any combat units.
  rival_hall = layout.starting_hall == 1 ?
               "CreateUnit((p - $seat) % 2 == 0 and $(lua(hall)) or $enemy_hall,p,{x,y})" : ""
  rival_road = starting_roads == 1 ? "CreateUnit(\"unit-road\",15,{x + dx * 4,y})" : ""
  corners = """
  for p=0,3 do
     if p ~= $seat then
        local x = (p == $enemy or p == $a) and $ex or $base_x
        local y = (p == $enemy or p == $b) and $ey or $base_y
        local dx, dy = x < $mid and 1 or -1, y < $mid and 1 or -1
        $rival_hall
        $rival_road
        for i=1,$starting_workers do
           local wx = i <= 3 and i or i <= 13 and i - 3 or i - 9
           local wy = i <= 3 and 5 or i <= 13 and 4 or 3
           CreateUnit((p - $seat) % 2 == 0 and $(lua(worker)) or
              $rival_worker,p,
              {x + dx * wx,y + dy * wy})
        end
     end
  end"""
 else
  corners = """
  $other_hall
  $guards
  CreateUnit($enemy_hall,$a,{$ex,$base_y})
  CreateUnit($enemy_hall,$b,{$base_x,$ey})
  for p=0,3 do
     if p ~= $seat then
        local x = (p == $enemy or p == $a) and $ex or $base_x
        local y = (p == $enemy or p == $b) and $ey or $base_y
        for i=1,5 do
           local dx = i <= 3 and i or i - 3
           local dy = i <= 3 and 5 or 4
           CreateUnit($rival_worker,p,
              {x + (x < $mid and 1 or -1) * dx,
                y + (y < $mid and 1 or -1) * dy})
        end
        SetDiplomacy($seat,"enemy",p)
        SetDiplomacy(p,"enemy",$seat)
     end
  end"""
 end
 return views, corners, initial_map_context(scenario)
end

function generated_map(directory, config, seed)
 rng = LayoutRandom(seed)
 scenario, race, size = config["scenario"], config["race"], config["size"]
 seat, enemy, worker = config["player"], config["enemy"], config["worker"]
 starting_workers = get(config, "startingWorkers", 3)
 starting_hall = get(config, "startingHall", 1)
 starting_roads = get(config, "startingRoads", 1)
 base_x = iszero(seed & 1) ? layout_randint(rng, 8, 17) : layout_randint(rng, size - 23, size - 14)
 base_y = iszero(seed & 2) ? layout_randint(rng, 8, 17) : layout_randint(rng, size - 23, size - 14)
 ex, ey = size - 1 - base_x, size - 1 - base_y
 sx, sy = inward(base_x, size), inward(base_y, size)
 opposite = race == "human" ? "orc" : "human"
 hall = "unit-$race-town-hall"
 layout = (; scenario, race, size, seat, enemy, worker, starting_workers, starting_hall, starting_roads,
           base_x, base_y, ex, ey, sx, sy, opposite, hall)
 suffix = size == 64 ? "" : "-size$size"
 config["map"] = "synthetic-$scenario-$race-seat$seat-seed$seed$suffix"
 map_path = joinpath(directory, "curriculum.smp")
 full_match = scenario == "match"
 types = join((lua(full_match || i != enemy ? "computer" : "person") for i in 0:3), ", ")
 write(map_path, "DefinePlayerTypes($types)\nPresentMap(\"War1gus curriculum\", 4, $size, $size, 1)\n")
 wood_script, mine_script = map_resources(layout, rng)
 setup = map_setup(layout, config)
 views, corners, context = map_corners(layout)
 # SaveGame replays the map before restoring GameCycle. Only fresh preparation
 # sets this marker, so loading a prepared save cannot recreate the roster.
 fresh = scenario in ("cancellation", "control")
 tiles = "LoadTileModels(\"scripts/tilesets/forest.lua\")"
 fresh_open = fresh ? "$tiles\nif War1gusCurriculumPrepareFreshMap == true then\n" : ""
 fresh_close = fresh ? "end\n" : ""
 # The engine applies free-for-all after loading the SMS, once all units exist.
 game_type = full_match ? "GameSettings.GameType=SettingsGameTypeFreeForAll" : ""
 diplomacy = full_match ? "" : "SetDiplomacy($seat,\"enemy\",$enemy)\nSetDiplomacy($enemy,\"enemy\",$seat)\n"
 ai_type = get(config, "opponentAiType", "classic")
 opponent_ai = ai_type == "classic" ? "wc1-land-attack" : ai_type == "passive" ? "wc1-passive" : throw(KeyError(ai_type))
 road = !full_match || starting_roads == 1 ? "CreateUnit(\"unit-road\",15,{$(base_x + sx * 4),$base_y})" : ""
 hostile = lua(opposite == "orc" ? "unit-grunt" : "unit-footman")
 script = """
 $(fresh_open)for p=0,3 do
    $views
    SetPlayerData(p, "RaceName", (p == $seat or $(lua(full_match)) and (p - $seat) % 2 == 0) and $(lua(race)) or $(lua(opposite)))
    SetPlayerData(p, "Resources", "gold", $(config["initialGold"]))
    SetPlayerData(p, "Resources", "wood", $(config["initialWood"]))
    if $(lua(full_match)) then
       SetAiType(p, p == $seat and "war1gus-ai" or $(lua(opponent_ai)))
    elseif p ~= $enemy then SetAiType(p, p == $seat and "war1gus-ai" or "ai-passive") end
 end
 $(full_match ? "SetThisPlayer($seat)" : "")
 $(fresh ? "" : tiles)
 for y=0,$(size - 1) do for x=0,$(size - 1) do SetTile(80,x,y,0) end end
 $wood_script
 if MapUnitsInit ~= nil then MapUnitsInit() end
 $mine_script
 $road
 $setup
 local actualPrimaryWorkers=0
 for i=1,$(min(starting_workers, 3)) do
    local worker=CreateUnit($(lua(worker)),$seat,{$base_x + $sx * i,$(base_y + sy * 5)})
    if worker and GetUnitVariable(worker,"Active") then actualPrimaryWorkers=actualPrimaryWorkers+1 end
 end
 for i=4,$(min(starting_workers, 13)) do
    local worker=CreateUnit($(lua(worker)),$seat,{$base_x + $sx * (i-3),$(base_y + sy * 4)})
    if worker and GetUnitVariable(worker,"Active") then actualPrimaryWorkers=actualPrimaryWorkers+1 end
 end
 for i=14,$starting_workers do
    local worker=CreateUnit($(lua(worker)),$seat,{$base_x + $sx * (i-9),$(base_y + sy * 3)})
    if worker and GetUnitVariable(worker,"Active") then actualPrimaryWorkers=actualPrimaryWorkers+1 end
 end
 local actualOwnedWorkers=0
 for _,slot in ipairs(GetUnits($seat)) do
    if GetUnitVariable(slot,"Active") and GetUnitVariable(slot,"Ident")==$(lua(worker)) then
       actualOwnedWorkers=actualOwnedWorkers+1
    end
 end
 print('{"type":"curriculum_workers","player":$seat,'
    .. '"requested_primary":$starting_workers,'
    .. '"actual_primary":' .. actualPrimaryWorkers
    .. ',"actual_owned":' .. actualOwnedWorkers .. '}')
 $corners
 if $(lua(scenario in ("magic", "combat"))) then
    CreateUnit($hostile,$enemy,
       {$(base_x + sx * 9),$(base_y + sy * 25)})
 end
 if $(lua(scenario == "combat")) then
    CreateUnit($hostile,$enemy,
       {$(base_x + sx * 10),$(base_y + sy * 9)})
 end
 $diplomacy$(context)assert(preferences.RebalancedStats, "curriculum requires rebalanced game rules")
 print('{"type":"curriculum_rules","rebalanced_stats":true}')
 print('{"type":"curriculum_rng_config","layout_seed":$seed,'
    .. '"lua_seed":$(config["simulationSeed"]),'
    .. '"native_init_seed":$NATIVE_INIT_SEED,"native_mode":"InitSyncRand-fixed"}')
 $game_type
 dofile($(lua(joinpath(PACKAGE, "curriculum.lua"))))
 War1gusCurriculumInstall($(lua(config)))
 $fresh_close"""
 write(joinpath(directory, "curriculum.sms"), script)
 return map_path
end
