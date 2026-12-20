-- One Lua process per match test. The appended scenario mutates native state
-- explicitly; a proposal never implies that an order ran or a unit spawned.
GameCycle = 10
Map = {Info = {MapWidth = 64, MapHeight = 64}}
Players = {}
for p = 0, 3 do Players[p] = {id = p, IsEnemy = function(self, other) return self.id ~= other.id end} end
local race = os.getenv('MATCH_TEST_RACE')
local worker = race == 'human' and 'unit-peasant' or 'unit-peon'
local front = race == 'human' and 'unit-footman' or 'unit-grunt'
local hall, farm, barracks = 'unit-' .. race .. '-town-hall', 'unit-' .. race .. '-farm', 'unit-' .. race .. '-barracks'
local gold, wood, supply, demand = 2000, 1000, 16, 5
local road = true
local slots, triggers, diagnostics = {}, {}, {}
local function put(slot, ident, action, kind, owner, x)
   slots[slot] = {ident = ident, action = action or 1, kind = kind or 0, owner = owner or 1, x = x or 10}
   return slots[slot]
end
put(1, hall)
put(9, 'unit-gold-mine', 1, 0, 15, 14).held = 5000
local function harvesters(miners, cutters)
   for i = 1, miners + cutters do put(1 + i, worker, 20, i <= miners and 1 or 2) end
end
function GetUnits(player)
   local result = {}
   for slot, unit in pairs(slots) do
      if player == 'any' or unit.owner == player then result[#result + 1] = slot end
   end
   table.sort(result)
   return result
end
function GetUnitVariable(slot, field)
   local u = assert(slots[slot])
   if field == 'Ident' then return u.ident end
   if field == 'Player' then return u.owner end
   if field == 'PosX' then return u.x end
   if field == 'PosY' then return 10 end
   if field == 'CurrentAction' then return u.action end
   if field == 'CurrentOrderResource' then return u.kind end
   if field == 'CurrentOrderArgument' then return u.argument or '' end
   if field == 'ResourcesHeld' then return u.held or 0 end
   if field == 'HitPoints' then return 100 end
   if field == 'Active' then return true end
   if field == 'Idle' then return u.action == 1 end
   return 0
end
function AiUnitOnMap(slot) return slots[slot] and not slots[slot].inside end
local prices = {[worker] = {350, 0}, [front] = {400, 0}, [farm] = {500, 300},
                [barracks] = {600, 500}, ['unit-road'] = {50, 0}}
function GetUnitTypeData(ident, field, resource)
   if field == 'Costs' then return prices[ident][resource == 'gold' and 1 or 2] end
   if field == 'Building' then return ident == hall or ident == farm or ident == barracks end
   if field == 'TileWidth' or field == 'TileHeight' then return 1 end
   if field == 'CanAttack' then return ident == front end
   return 0
end
function GetPlayerData(player, field, resource)
   if field == 'Resources' then return resource == 'gold' and gold or wood end
   if field == 'Supply' then return supply end
   if field == 'Demand' then return demand end
   return 0
end
function GetTileTerrainHasFlag(x, y, flag) return flag == 'forest' and x == 30 and y == 10 end
function AiActionCatalog()
   return {{actor = hall, verb = 'train', argument = worker},
           {actor = hall, verb = 'build-at', argument = 'unit-road'},
           {actor = worker, verb = 'build-at', argument = farm},
           {actor = worker, verb = 'build-at', argument = barracks},
           {actor = barracks, verb = 'train', argument = front}}
end
function AiCanBuildAt(player, actor, ident, pos) return road or ident == 'unit-road' end
function AiCanProduceType() return true end
function AiCanPublishCommandBatch(player, batch)
   assert(player == 1 and #batch == 1)
   local order = batch[1]
   local actor = slots[order.actor]
   assert(AiUnitOnMap(order.actor))
   if actor.ident == worker then
      assert(actor.action == 1 or actor.action == 20 and order.verb == 'build-at')
      assert(not actor.held or actor.held == 0 or order.verb == 'return-goods')
   end
   return true
end
function GetThisPlayer() return 1 end
function AiSetExecutionDiagnostics(enabled) return enabled end
function AiDrainExecutionDiagnostics()
   local result = diagnostics
   diagnostics = {}
   return result, 0
end
function AddTrigger(condition, action) triggers[#triggers + 1] = {condition = condition, action = action} end
local function install()
   dofile(os.getenv('CURRICULUM_TEST_LUA'))
   War1gusCurriculumInstall({mode = 'collect', scenario = 'match', player = 1, enemy = 2,
      race = race, worker = worker, first_hall = 'unit-' .. race .. '-first-town-hall',
      train = {}, research = {}, spells = {}, buildings = {}, effectTimeout = 32,
      timeout = 512, map = 'match-teacher-test',
      capabilities = {{key = race .. ':train:' .. front, kind = 'unit', id = front, verb = 'train'}}})
end
local function propose()
   local order = War1gusAiTeacherProposal(1)
   if not order then print('match:none'); return end
   local arg = order.argument
   if type(arg) == 'table' then arg = arg.type or table.concat(arg, ',') end
   print('match:' .. order.actor .. ':' .. order.verb .. ':' .. arg)
   return order
end
local function publish(order, id)
   assert(War1gusAiTeacherEvent('publication', 1, order, GameCycle, id, true, 'published', id))
end
local function drain(cycle, events)
   GameCycle, diagnostics = cycle, events or {}
   local trigger = triggers[#triggers - 3]
   assert(trigger.condition())
   trigger.action()
end
