-- Real-engine curriculum observer. Collect mode supplies staged teacher goals
-- to the ordinary AI decision callback; evaluate mode never issues player orders.
local function q(s)
   return string.format("%q", tostring(s or ""))
end
local function event(kind, fields)
   local out = {'{"type":' .. q(kind)}
   for key, value in pairs(fields) do
      out[#out + 1] = ',' .. q(key) .. ':' .. (type(value) == 'number' and tostring(value)
         or type(value) == 'boolean' and tostring(value) or q(value))
   end
   print(table.concat(out) .. '}')
   if io.stdout then io.stdout:flush() end
end
local function units(player, ident)
   local result = {}
   for _, slot in ipairs(GetUnits(player)) do
      if not ident or GetUnitVariable(slot, 'Ident') == ident then result[#result + 1] = slot end
   end
   return result
end
local function ready(player, ident)
   local count = 0
   for _, slot in ipairs(units(player, ident)) do
      if GetUnitVariable(slot, 'Active') and GetUnitVariable(slot, 'CurrentAction') ~= 13 then
         count = count + 1
      end
   end
   return count
end
local function resource(player, name)
   return tonumber(GetPlayerData(player, 'Resources', name)) or 0
end
local function variable(slot, name)
   return tonumber(GetUnitVariable(slot, name)) or 0
end
local pendingActors, pendingProducts = {}, {}
-- An accepted teacher attack is protected from tactical stand-ground until
-- its own target takes native damage (or the attack ceases to be in flight).
local attackAwaitingHit = {}
local function awaitingAttack(actor)
   local attack = attackAwaitingHit[actor]
   if not attack then return nil end
   if not AiUnitOnMap(actor) or not AiUnitOnMap(attack.target) or
      GetUnitVariable(actor, 'Ident') ~= attack.actor_ident or
      variable(actor, 'Player') ~= attack.actor_owner or
      GetUnitVariable(attack.target, 'Ident') ~= attack.target_ident or
      variable(attack.target, 'Player') ~= attack.target_owner or
      variable(attack.target, 'HitPoints') <= 0 then
      attackAwaitingHit[actor] = nil
      return nil
   end
   return attack
end
local jobAction = {['build-at'] = 17, train = 10, research = 12}
local function productKey(offer, scenario)
   -- Native train births identify their producer. In matches only the actor
   -- lock is needed; two barracks can train the same unit concurrently.
   if scenario == 'match' and offer.verb == 'train' then return end
   if offer.verb == 'build-at' or offer.verb == 'train' or offer.verb == 'research' then
      return offer.verb .. ':' .. tostring(type(offer.argument) == 'table' and offer.argument.type or offer.argument)
   end
   if offer.verb == 'cast-position' or offer.verb == 'cast-unit' or
      offer.verb == 'cast-auto' then
      local arg = offer.argument
      return offer.verb .. ':' .. tostring(type(arg) == 'table' and arg.spell or arg)
   end
   if offer.verb == 'resource' or offer.verb == 'resource-location' then
      return offer.verb
   end
   if offer.verb == 'unit-mode' then return 'unit-mode:' .. tostring(offer.argument) end
end
local function roadAt(x, y)
   for _, road in ipairs(units('any', 'unit-road')) do
      if variable(road, 'PosX') == x and variable(road, 'PosY') == y then return 1 end
   end
   return 0
end
local rejectedOffers = {}
local function offerKey(offer)
   local arg = offer.argument
   if type(arg) == 'table' then
      arg = table.concat({tostring(arg.type or arg.spell or ''),
         tostring(arg.target or ''), tostring(arg.x or arg[1] or ''),
         tostring(arg.y or arg[2] or '')}, ':')
   end
   return tostring(offer.actor) .. ':' .. offer.verb .. ':' .. tostring(arg or '')
end
local function available(player, command, scenario)
   local key = productKey(command, scenario)
   return not pendingActors[command.actor] and not (key and pendingProducts[key]) and
      not rejectedOffers[offerKey(command)] and AiCanPublishCommandBatch(player, {command})
end
local function command(actor, verb, argument)
   return {actor = actor, verb = verb, argument = argument}
end
local function nearest(actor, slots)
   local x, y = variable(actor, 'PosX'), variable(actor, 'PosY')
   local closest, distance
   for _, slot in ipairs(slots) do
      local d = math.abs(variable(slot, 'PosX') - x) + math.abs(variable(slot, 'PosY') - y)
      if not distance or d < distance then closest, distance = slot, d end
   end
   return closest
end
local function footprintDistanceSq(x, y, w, h, otherX, otherY, otherW, otherH)
   local dx = x + w <= otherX and otherX - x - w + 1 or
      math.max(0, x - otherX - otherW + 1)
   local dy = y + h <= otherY and otherY - y - h + 1 or
      math.max(0, y - otherY - otherH + 1)
   return dx * dx + dy * dy
end
local function inAttackRange(actor, target)
   if not target then return false end
   local sourceType = GetUnitVariable(actor, 'Ident')
   local targetType = GetUnitVariable(target, 'Ident')
   local range = variable(actor, 'AttackRange')
   if range <= 0 then range = tonumber(GetUnitTypeData(sourceType, 'MaxAttackRange')) or 0 end
   if range <= 0 then return false end
   return footprintDistanceSq(variable(actor, 'PosX'), variable(actor, 'PosY'),
      GetUnitTypeData(sourceType, 'TileWidth'), GetUnitTypeData(sourceType, 'TileHeight'),
      variable(target, 'PosX'), variable(target, 'PosY'),
      GetUnitTypeData(targetType, 'TileWidth'), GetUnitTypeData(targetType, 'TileHeight')) <= range * range
end
local function site(player, actor, ident, config, geometryOnly, commitments)
   local width, height = Map.Info.MapWidth, Map.Info.MapHeight
   local anchors = {}
   if ident ~= config.first_hall then
      for _, slot in ipairs(units(player)) do
         local typeId = GetUnitVariable(slot, 'Ident')
         if GetUnitTypeData(typeId, 'Building') and
            GetUnitVariable(slot, 'Active') and
            variable(slot, 'CurrentAction') ~= 13 and variable(slot, 'HitPoints') > 0 then
            anchors[#anchors + 1] = slot
         end
      end
   end
   local hasStableAnchor = #anchors > 0
   if not hasStableAnchor then anchors[1] = actor end
   local actorX, actorY = variable(actor, 'PosX'), variable(actor, 'PosY')
   table.sort(anchors, function(a, b)
      return math.abs(variable(a, 'PosX') - actorX) + math.abs(variable(a, 'PosY') - actorY) <
         math.abs(variable(b, 'PosX') - actorX) + math.abs(variable(b, 'PosY') - actorY)
   end)
   local candidateWidth = GetUnitTypeData(ident, 'TileWidth')
   local candidateHeight = GetUnitTypeData(ident, 'TileHeight')
   local needsStableSupport = hasStableAnchor and ident ~= 'unit-road' and
      ident ~= 'unit-wall' and ident ~= 'unit-' .. config.race .. '-town-hall'
   for _, anchor in ipairs(anchors) do
      local x, y = variable(anchor, 'PosX'), variable(anchor, 'PosY')
      local anchorType = GetUnitVariable(anchor, 'Ident')
      local anchorWidth = GetUnitTypeData(anchorType, 'TileWidth')
      local anchorHeight = GetUnitTypeData(anchorType, 'TileHeight')
      local maxRadius = needsStableSupport and
         math.max(candidateWidth, candidateHeight, anchorWidth, anchorHeight) + 4 or
         math.max(width, height)
      for radius = 0, maxRadius do
         for dx = -radius, radius do
            local dyStep = (dx == -radius or dx == radius) and 1 or 2 * radius
            for dy = -radius, radius, dyStep do
               local bx, by = x + dx, y + dy
               local stable = true
               if needsStableSupport then
                  stable = footprintDistanceSq(bx, by, candidateWidth, candidateHeight,
                     x, y, anchorWidth, anchorHeight) < 25
               end
               if stable and bx >= 0 and by >= 0 and bx < width and by < height then
                  local uncommitted = true
                  if commitments then
                     for _, other in ipairs(commitments) do
                        if bx < other.x + other.width and other.x < bx + candidateWidth and
                           by < other.y + other.height and other.y < by + candidateHeight then
                           uncommitted = false
                           break
                        end
                     end
                  end
                  if uncommitted and AiCanBuildAt(player, actor, ident, {bx, by}) then
                     if geometryOnly then return true end
                     local offer = command(actor, 'build-at', {type = ident, x = bx, y = by})
                     if available(player, offer) then return offer end
                  end
               end
            end
         end
      end
   end
end

local function activeBuildOrder(trial)
   local actor, arg = trial.command.actor, trial.command.argument
   return AiUnitOnMap(actor) and
      GetUnitVariable(actor, 'Ident') == trial.actor_ident and
      variable(actor, 'CurrentAction') == 17 and
      GetUnitVariable(actor, 'CurrentOrderArgument') == arg.type and
      GetUnitVariable(actor, 'CurrentOrderPosX') == arg.x and
      GetUnitVariable(actor, 'CurrentOrderPosY') == arg.y
end

-- A published but unfinished native build order commits its footprint and
-- unspent cost until construction starts or the order fails/is replaced.
local function buildCommitments(player, pending)
   local footprints, gold, wood = {}, 0, 0
   for _, trial in pairs(pending) do
      local offer = trial.command
      if offer.verb == 'build-at' and not trial.foundation and
         not trial.job_exited and activeBuildOrder(trial) then
         local arg = offer.argument
         footprints[#footprints + 1] = {
            x = arg.x, y = arg.y,
            width = GetUnitTypeData(arg.type, 'TileWidth'),
            height = GetUnitTypeData(arg.type, 'TileHeight')
         }
         gold = gold + GetUnitTypeData(arg.type, 'Costs', 'gold')
         wood = wood + GetUnitTypeData(arg.type, 'Costs', 'wood')
      end
   end
   return footprints, resource(player, 'gold') - gold, resource(player, 'wood') - wood
end
local function catalog(player, actorIdent, verb, argument)
   for _, entry in ipairs(AiActionCatalog(player)) do
      if entry.actor == actorIdent and entry.verb == verb and entry.argument == argument then
         return true
      end
   end
   return false
end
local spellProducts = {
   ['spell-far-seeing'] = 'unit-revealer',
   ['spell-dark-vision'] = 'unit-revealer',
   ['spell-summon-scorpions'] = 'unit-scorpion',
   ['spell-summon-spiders'] = 'unit-spider',
   ['spell-summon-daemon'] = 'unit-daemon',
   ['spell-summon-elemental'] = 'unit-water-elemental',
   ['spell-raise-dead'] = 'unit-the-dead'
}
local situationalSpells = {
   ['spell-hail'] = true, ['spell-freeze'] = true,
   ['spell-raise-dead'] = true,
   ['spell-summon-scorpions'] = true, ['spell-summon-spiders'] = true,
   ['spell-summon-elemental'] = true, ['spell-summon-daemon'] = true
}
local function usefulSpell(player, spell)
   local product = spellProducts[spell]
   return not product or #units(player, product) == 0
end
local function tileDistance(a, b)
   return math.max(math.abs(variable(a, 'PosX') - variable(b, 'PosX')),
      math.abs(variable(a, 'PosY') - variable(b, 'PosY')))
end
-- Focused collection keeps the native instant cast-auto invocation distinct
-- from manual casting. Only actual effects can satisfy their proof keys; a
-- bounded retry permits a later real target after a no-effect native attempt.
local focusedOffers, focusedReceipts = {}, {}
local focusedCompleted = false
local function autoOpportunity(config, actor, spell, enemies)
   local range = (spell == 'spell-summon-elemental' or spell == 'spell-summon-daemon'
      or spell == 'spell-summon-scorpions' or spell == 'spell-summon-spiders') and 4 or
      (spell == 'spell-healing' or spell == 'spell-hail' or spell == 'spell-raise-dead') and 6 or
      (spell == 'spell-unholy-armor' or spell == 'spell-rain-of-fire' or
       spell == 'spell-poison-cloud') and 9 or 10
   if spell == 'spell-raise-dead' then
      for _, corpse in ipairs(units('any')) do
         if variable(corpse, 'CurrentAction') == 8 and
            tileDistance(actor, corpse) <= range then return true end
      end
      return false
   end
   if spell == 'spell-invisibility' then
      -- The native AI cast requires a quiet, allied, uninvisible unit in
      -- range. Its combat=false condition rejects the ordinary fight lane.
      for _, enemy in ipairs(enemies) do
         if variable(enemy, 'CurrentAction') ~= 8 and
            tileDistance(actor, enemy) <= 6 then return false end
      end
      for _, ally in ipairs(units(config.player, config.train[2])) do
         if tileDistance(actor, ally) <= 6 and
            variable(ally, 'Invisible') < 10 then return true end
      end
      return false
   end
   if spell == 'spell-healing' or spell == 'spell-unholy-armor' or spell == 'spell-hail' then
      for _, ally in ipairs(units(config.player)) do
         if tileDistance(actor, ally) <= range and
            (spell == 'spell-healing' and
               variable(ally, 'HitPoints') * 10 <
                  (tonumber(GetUnitVariable(ally, 'HitPoints', 'Max')) or 0) * 9 or
             spell == 'spell-unholy-armor' and variable(ally, 'CurrentAction') == 6
               and variable(ally, 'UnholyArmor') == 0 or
             spell == 'spell-hail' and variable(ally, 'CurrentAction') == 6) then
            return true
         end
      end
      return false
   end
   local opponents = 0
   for _, enemy in ipairs(enemies) do
      if variable(enemy, 'CurrentAction') ~= 8 and tileDistance(actor, enemy) <= range and
         (spell ~= 'spell-slow' and spell ~= 'spell-freeze' and
          spell ~= 'spell-poison' or variable(enemy, 'Slow') == 0) then
         opponents = opponents + 1
      end
   end
   return opponents >= ((spell == 'spell-summon-elemental' or
      spell == 'spell-summon-daemon' or spell == 'spell-summon-scorpions' or
      spell == 'spell-summon-spiders' or spell == 'spell-rain-of-fire' or
      spell == 'spell-poison-cloud') and 2 or 1)
end
local function visionTile(x, y)
   for radius = 2, 5 do
      for dx = -radius, radius do
         for dy = -radius, radius do
            local tx, ty = x + dx, y + dy
            if math.max(math.abs(dx), math.abs(dy)) == radius and
               tx >= 0 and ty >= 0 and tx < Map.Info.MapWidth and
               ty < Map.Info.MapHeight and not GetTileTerrainHasFlag(tx, ty, 'forest') then
               local occupied = false
               for _, slot in ipairs(units('any')) do
                  local ident = GetUnitVariable(slot, 'Ident')
                  if variable(slot, 'CurrentAction') ~= 8 and
                     tx >= variable(slot, 'PosX') and
                     ty >= variable(slot, 'PosY') and
                     tx < variable(slot, 'PosX') + GetUnitTypeData(ident, 'TileWidth') and
                     ty < variable(slot, 'PosY') + GetUnitTypeData(ident, 'TileHeight') then
                     occupied = true
                     break
                  end
               end
               if not occupied then return tx, ty end
            end
         end
      end
   end
end
local function focusedMagic(config, enemies)
   local spell, verb = config.magicSpell, config.magicPreference == 'auto' and
      'cast-auto' or nil
   if focusedCompleted then return end
   if config.magicSourceSpell and #units(config.player, config.magicActor) == 0 then
      for _, summoner in ipairs(units(config.player, config.magicSourceActor)) do
         local attempts = focusedOffers[summoner]
         if (not attempts or not attempts.source) and
            variable(summoner, 'CurrentAction') ~= 9 then
            local target = nearest(summoner, enemies)
            local x, y = variable(summoner, 'PosX'), variable(summoner, 'PosY')
            local source = command(summoner, 'cast-position',
               {spell = config.magicSourceSpell, x = x, y = y})
            if target and tileDistance(summoner, target) <= 6 and
               catalog(config.player, config.magicSourceActor, 'cast-position',
                  config.magicSourceSpell) and available(config.player, source) then
               return source
            end
         end
      end
      return
   end
   for _, actor in ipairs(units(config.player, config.magicActor)) do
      local attempts = focusedOffers[actor]
      if (not attempts or (attempts[config.magicPreference] or 0) <
         (verb and 3 or 1)) and variable(actor, 'CurrentAction') ~= 9 then
         local ident = GetUnitVariable(actor, 'Ident')
         local target = nearest(actor, enemies)
         local offer
         if verb then
            if autoOpportunity(config, actor, spell, enemies) and
               catalog(config.player, ident, verb, spell) then
               offer = command(actor, verb, spell)
            end
         elseif catalog(config.player, ident, 'cast-position', spell) then
            local x, y = variable(actor, 'PosX'), variable(actor, 'PosY')
            if target and spell ~= 'spell-summon-elemental' and
               spell ~= 'spell-summon-daemon' and
               spell ~= 'spell-summon-scorpions' and
               spell ~= 'spell-summon-spiders' and
               spell ~= 'spell-raise-dead' then
               x, y = variable(target, 'PosX'), variable(target, 'PosY')
            end
            if spell == 'spell-far-seeing' or spell == 'spell-dark-vision' then
               -- The native revealer is a building; avoid occupied footprints.
               x, y = visionTile(x, y)
            elseif spell == 'spell-raise-dead' then
               for _, corpse in ipairs(units('any')) do
                  if variable(corpse, 'CurrentAction') == 8 and
                     tileDistance(actor, corpse) <= 5 then
                     x, y = variable(corpse, 'PosX'), variable(corpse, 'PosY')
                     break
                  end
               end
            end
            if x and y then
               offer = command(actor, 'cast-position', {spell = spell, x = x, y = y})
            end
         elseif catalog(config.player, ident, 'cast-unit', spell) then
            local candidates = enemies
            if spell == 'spell-healing' or spell == 'spell-unholy-armor' or
               spell == 'spell-invisibility' or spell == 'spell-hail' then
               candidates = units(config.player)
            end
            for _, selected in ipairs(candidates) do
               local candidate = command(actor, 'cast-unit', {spell = spell, target = selected})
               if available(config.player, candidate) then return candidate end
            end
         end
         if offer and available(config.player, offer) then return offer end
      end
   end
end
local hailOffered = {}
local followOffered = {}
local function magical(config)
   local player, enemies = config.player, units(config.enemy)
   if config.magicSpell then return focusedMagic(config, enemies) end
   -- A fresh summoned spider/scorpion has a short-lived, observable chance to
   -- use its own status spell before the caster chooses another magic order.
   for _, actor in ipairs(units(player)) do
      local ident = GetUnitVariable(actor, 'Ident')
      if ident == 'unit-spider' or ident == 'unit-scorpion' then
         local spell = ident == 'unit-spider' and 'spell-slow' or 'spell-poison'
         local range = ident == 'unit-spider' and 5 or 1
         for _, target in ipairs(enemies) do
            if variable(target, 'CurrentAction') ~= 8 and tileDistance(actor, target) <= range and
               variable(target, 'Slow') == 0 and
               (ident ~= 'unit-scorpion' or variable(target, 'Poison') == 0) then
               local offer = command(actor, 'cast-unit', {spell = spell, target = target})
               if catalog(player, ident, 'cast-unit', spell) and available(player, offer) then
                  return offer
               end
            end
         end
      end
   end
   for _, actor in ipairs(units(player)) do
      local ident = GetUnitVariable(actor, 'Ident')
      local enemy = nearest(actor, enemies)
      if ident == 'unit-medivh' then
         local mobile = {}
         for _, opponent in ipairs(enemies) do
            if variable(opponent, 'CurrentAction') ~= 8 and
               not GetUnitTypeData(GetUnitVariable(opponent, 'Ident'), 'Building') then
               mobile[#mobile + 1] = opponent
            end
         end
         enemy = nearest(actor, mobile)
      end
      local distance = enemy and
         math.max(math.abs(variable(actor, 'PosX') - variable(enemy, 'PosX')),
            math.abs(variable(actor, 'PosY') - variable(enemy, 'PosY'))) or 999
      local action = variable(actor, 'CurrentAction')
      if variable(actor, 'Mana') > 0 and action ~= 9 then
         for _, target in ipairs(units(player)) do
            local targetMaxHp = tonumber(GetUnitVariable(target, 'HitPoints', 'Max')) or 0
            local targetHp = variable(target, 'HitPoints')
            if targetHp + 5 < targetMaxHp then
               local spell = config.race == 'human' and 'spell-healing' or 'spell-unholy-armor'
               local manual = command(actor, 'cast-unit', {spell = spell, target = target})
               if catalog(player, ident, 'cast-unit', spell) and available(player, manual) then
                  local near = math.max(math.abs(variable(actor, 'PosX') - variable(target, 'PosX')),
                     math.abs(variable(actor, 'PosY') - variable(target, 'PosY')))
                  local autoEligible = config.race == 'human' and targetHp * 10 < targetMaxHp * 9
                     and near <= 6 or config.race == 'orc' and near <= 9 and
                     targetHp * 2 > targetMaxHp and variable(target, 'CurrentAction') == 6
                  local auto = command(actor, 'cast-auto', spell)
                  if autoEligible and catalog(player, ident, 'cast-auto', spell) and
                     available(player, auto) then return auto end
                  return manual
               end
            end
         end
         -- A fresh sorceress can shield an ally next to any real ground
         -- opponent; her own nearest enemy need not be the one by that ally.
         -- Select the native cast before an approach or freeze makes a later
         -- hail hit indistinguishable from ordinary attacks.
         if ident == 'unit-sorceress' and not hailOffered[actor] and
            catalog(player, ident, 'cast-unit', 'spell-hail') then
            for _, ally in ipairs(units(player, config.train[2])) do
               if tileDistance(actor, ally) <= 6 then
                  for _, opponent in ipairs(enemies) do
                     local opponentType = GetUnitVariable(opponent, 'Ident')
                     if variable(opponent, 'CurrentAction') ~= 8 and
                        not GetUnitTypeData(opponentType, 'Building') and
                        not GetUnitTypeData(opponentType, 'AirUnit') and
                        tileDistance(ally, opponent) <= 1 then
                        local offer = command(actor, 'cast-unit',
                           {spell = 'spell-hail', target = ally})
                        if available(player, offer) then return offer end
                     end
                  end
               end
            end
         end
         if ident == 'unit-necrolyte' then
            for _, corpse in ipairs(units('any')) do
               if variable(corpse, 'CurrentAction') == 8 and
                  not GetUnitTypeData(GetUnitVariable(corpse, 'Ident'), 'Building') and
                  tileDistance(actor, corpse) <= 5 then
                  local spell = 'spell-raise-dead'
                  local direct = command(actor, 'cast-position',
                     {spell = spell, x = variable(corpse, 'PosX'), y = variable(corpse, 'PosY')})
                  if ready(player, 'unit-the-dead') == 0 and
                     catalog(player, ident, 'cast-position', spell) and
                     available(player, direct) then return direct end
                  local auto = command(actor, 'cast-auto', spell)
                  if catalog(player, ident, 'cast-auto', spell) and
                     available(player, auto) then return auto end
               end
            end
         end
         if enemy and distance <= 12 then
            -- Both native auto-targeting and direct spells need a real nearby
            -- opponent. Summons drain maximum mana, so another healthy caster
            -- must perform a different spell after the first summon exists.
            for _, spell in ipairs({'spell-summon-scorpions', 'spell-summon-spiders',
                                    'spell-summon-elemental', 'spell-summon-daemon'}) do
               if usefulSpell(player, spell) then
                  local auto = command(actor, 'cast-auto', spell)
                  if distance <= 4 and catalog(player, ident, 'cast-auto', spell) and
                     available(player, auto) then return auto end
                  local x, y = variable(enemy, 'PosX'), variable(enemy, 'PosY')
                  if spell == 'spell-summon-elemental' then
                     -- Its native range is only two tiles. Reinforce the army
                     -- from the current caster position rather than chasing
                     -- an enemy that can vanish before the cast completes.
                     x, y = variable(actor, 'PosX'), variable(actor, 'PosY')
                  end
                  local direct = command(actor, 'cast-position', {spell = spell, x = x, y = y})
                  if catalog(player, ident, 'cast-position', spell) and
                     available(player, direct) then return direct end
               end
            end
            for _, spell in ipairs({'spell-freeze', 'spell-unholy-armor',
                                    'spell-invisibility',
                                    'spell-rain-of-fire', 'spell-poison-cloud'}) do
               local target = enemy
               if spell == 'spell-unholy-armor' or spell == 'spell-invisibility' then
                  target = nearest(enemy, units(player, config.train[2]))
               end
               if target and catalog(player, ident, 'cast-unit', spell) then
                  local status = spell == 'spell-freeze' and 'Slow' or
                     spell == 'spell-unholy-armor' and 'UnholyArmor' or 'Invisible'
                  local range = spell == 'spell-freeze' and 5 or 8
                  if variable(target, status) == 0 and tileDistance(actor, target) <= range then
                     local offer = command(actor, 'cast-unit', {spell = spell, target = target})
                     if available(player, offer) then return offer end
                  end
               end
               if catalog(player, ident, 'cast-position', spell) then
                  local offer = command(actor, 'cast-position',
                     {spell = spell, x = variable(enemy, 'PosX'), y = variable(enemy, 'PosY')})
                  if available(player, offer) then return offer end
               end
            end
         end
         if enemy and distance <= 18 and distance > 5 and
            GetUnitVariable(actor, 'Idle') and
            (catalog(player, ident, 'cast-position', 'spell-summon-scorpions') or
             catalog(player, ident, 'cast-position', 'spell-summon-spiders') or
             catalog(player, ident, 'cast-unit', 'spell-freeze') or
             catalog(player, ident, 'cast-unit', 'spell-hail') or
             ident == 'unit-medivh') then
            local dx = variable(enemy, 'PosX') - variable(actor, 'PosX')
            local dy = variable(enemy, 'PosY') - variable(actor, 'PosY')
            local desired = ident == 'unit-sorceress' and 4 or 8
            local x = variable(actor, 'PosX') + math.floor(dx * (distance - desired) / distance)
            local y = variable(actor, 'PosY') + math.floor(dy * (distance - desired) / distance)
            local offer = command(actor, 'move', {x, y})
            if available(player, offer) then return offer end
         end
      end
   end
end

local function tactical(config)
   local player, enemies = config.player, units(config.enemy)
   for _, actor in ipairs(units(player)) do
      local ident = GetUnitVariable(actor, 'Ident')
      local enemy = nearest(actor, enemies)
      local distance = enemy and
         math.max(math.abs(variable(actor, 'PosX') - variable(enemy, 'PosX')),
            math.abs(variable(actor, 'PosY') - variable(enemy, 'PosY'))) or 999
      local action = variable(actor, 'CurrentAction')
      local attack = awaitingAttack(actor)
      if attack then
         if action == 6 then attack.active = true
         elseif attack.active then attackAwaitingHit[actor] = nil end
      end
      local maxHp = tonumber(GetUnitVariable(actor, 'HitPoints', 'Max')) or 1
      local hp = variable(actor, 'HitPoints')
      -- Follow is legal for attacking units as well: native validation only
      -- requires a mobile actor. A separated ranged escort can follow the
      -- moving primary soldier without cancelling the soldier's battle.
      if config.scenario == 'magic' and ident == config.train[3] and
         not followOffered[actor] and action ~= 3 then
         local ally = nearest(actor, units(player, config.train[2]))
         if ally and ally ~= actor and tileDistance(actor, ally) >= 4 and
            distance <= 15 then
            local leaderEnemy = nearest(ally, enemies)
            if GetUnitVariable(ally, 'Idle') and leaderEnemy and
               tileDistance(ally, leaderEnemy) >= 5 then
               local ex, ey = variable(leaderEnemy, 'PosX'), variable(leaderEnemy, 'PosY')
               local ax, ay = variable(ally, 'PosX'), variable(ally, 'PosY')
               local x = ex - (ex > ax and 2 or -2)
               local y = ey - (ey > ay and 2 or -2)
               local lead = command(ally, 'move', {x, y})
               if available(player, lead) then return lead end
            end
            if variable(ally, 'CurrentAction') == 5 then
               local offer = command(actor, 'follow', ally)
               if available(player, offer) then return offer end
            end
         end
      end
      if ident == config.worker and variable(actor, 'ResourcesHeld') > 0 and
         GetUnitVariable(actor, 'Idle') and action ~= 20 and
         ready(player, 'unit-' .. config.race .. '-town-hall') > 0 then
         local offer = command(actor, 'return-goods',
            nearest(actor, units(player, 'unit-' .. config.race .. '-town-hall')))
         if available(player, offer) then return offer end
      end
      if hp * 3 < maxHp and action == 6 and distance <= 8 then
         local offer = command(actor, 'stop')
         if available(player, offer) then return offer end
      end
      if hp * 2 < maxHp and distance <= 8 and ident ~= config.worker and
         not GetUnitTypeData(ident, 'Building') then
         local hall = units(player, 'unit-' .. config.race .. '-town-hall')[1]
         if hall then
            local offer = command(actor, 'move', {variable(hall, 'PosX'), variable(hall, 'PosY')})
            if available(player, offer) then return offer end
         end
      end
      if distance <= 12 and action ~= 7 and
         ident == config.catapult_hold_fire:gsub('%-noattack$', '') and enemy then
         local offer = command(actor, 'attack-ground',
            {variable(enemy, 'PosX'), variable(enemy, 'PosY')})
         if available(player, offer) then return offer end
      end
      if ident == config.catapult_hold_fire and distance <= 12 then
         local ordinary = ident:gsub('%-noattack$', '')
         local offer = command(actor, 'unit-mode', ordinary)
         if available(player, offer) then return offer end
      elseif ident == config.catapult_hold_fire and enemy then
         local x = variable(enemy, 'PosX')
         local y = variable(enemy, 'PosY')
         local offer = command(actor, 'move', {x, y})
         if GetUnitVariable(actor, 'Idle') and available(player, offer) then return offer end
      elseif ident == config.catapult_hold_fire:gsub('%-noattack$', '') and distance > 12 then
         local offer = command(actor, 'unit-mode', config.catapult_hold_fire)
         if available(player, offer) then return offer end
      end
      if action == 2 and enemy and not inAttackRange(actor, enemy) and
         not GetUnitTypeData(ident, 'Building') then
         local offer = command(actor, 'stop')
         if available(player, offer) then return offer end
      end
      if inAttackRange(actor, enemy) and GetUnitTypeData(ident, 'CanAttack') and
         hp * 2 >= maxHp and action ~= 2 and action ~= 7 and
         not GetUnitTypeData(ident, 'Building') and
         not (action == 6 and awaitingAttack(actor)) and
         not (variable(actor, 'Mana') > 0 and
            (ident == 'unit-sorceress' or ident == 'unit-conjurer' or
             ident == 'unit-warlock' or ident == 'unit-necrolyte' or
             ident == 'unit-cleric')) then
         local offer = command(actor, 'stand-ground')
         if available(player, offer) then return offer end
      end
      if distance <= 6 and variable(actor, 'CurrentAction') == 13 and
         variable(actor, 'HitPoints') * 2 < (tonumber(GetUnitVariable(actor, 'HitPoints', 'Max')) or 0) then
         local offer = command(actor, 'cancel-build')
         if available(player, offer) then return offer end
      end
      if distance <= 10 and variable(actor, 'CurrentAction') == 10 and
         GetPlayerData(player, 'Demand') >= GetPlayerData(player, 'Supply') then
         local offer = command(actor, 'cancel-training')
         if available(player, offer) then return offer end
      end
      if distance <= 8 and variable(actor, 'CurrentAction') == 12 and
         resource(player, 'gold') < 200 then
         local offer = command(actor, 'cancel-research')
         if available(player, offer) then return offer end
      end
      if ident == config.worker and GetUnitVariable(actor, 'Idle') then
         for _, target in ipairs(units(player)) do
            if GetUnitTypeData(GetUnitVariable(target, 'Ident'), 'Building') and
               variable(target, 'HitPoints') + 20 <
                  (tonumber(GetUnitVariable(target, 'HitPoints', 'Max')) or 0) then
               local offer = command(actor, 'repair', target)
               if available(player, offer) then return offer end
            end
         end
      end
      if GetUnitVariable(actor, 'Idle') and not GetUnitTypeData(ident, 'Building') and
         ident ~= config.worker then
         local ally = nearest(actor, units(player, config.train[2]))
         if not GetUnitTypeData(ident, 'CanAttack') and ally and ally ~= actor and
            distance <= 15 then
            local offer = command(actor, 'follow', ally)
            if available(player, offer) then return offer end
         end
         if distance > 18 and
            (actor ~= config.magicReservedActor or focusedCompleted) and enemy and
            GetUnitTypeData(ident, 'CanAttack') then
            local x, y = variable(enemy, 'PosX'), variable(enemy, 'PosY')
            local scout = ident == config.train[2]
            local offer = command(actor, scout and 'explore' or 'patrol', {x, y})
            if available(player, offer) then return offer end
         end
      end
   end
end

local function gatherWood(player, worker, radiusLimit)
   local x, y = variable(worker, 'PosX'), variable(worker, 'PosY')
   for radius = 1, radiusLimit do
      for dx = -radius, radius do
         local dyStep = math.abs(dx) == radius and 1 or 2 * radius
         for dy = -radius, radius, dyStep do
            if x + dx >= 0 and y + dy >= 0 and
               x + dx < Map.Info.MapWidth and y + dy < Map.Info.MapHeight and
               GetTileTerrainHasFlag(x + dx, y + dy, 'forest') then
               local offer = command(worker, 'resource-location', {x + dx, y + dy})
               if available(player, offer) then return offer end
            end
         end
      end
   end
end

local function matchAttack(player, frontliners)
   -- Finish live attacks instead of replacing them as a nearer unit passes.
   local enemies
   for _, actor in ipairs(frontliners) do
      if GetUnitVariable(actor, 'Idle') and not awaitingAttack(actor) then
         if not enemies then
            enemies = {}
            for opponent = 0, 3 do
               if opponent ~= player and Players[player]:IsEnemy(Players[opponent]) then
                  for _, enemy in ipairs(units(opponent)) do
                     if AiUnitOnMap(enemy) and variable(enemy, 'HitPoints') > 0 and
                        GetUnitVariable(enemy, 'Active') then
                        enemies[#enemies + 1] = enemy
                     end
                  end
               end
            end
         end
         local best, priority, distance
         for _, target in ipairs(enemies) do
            local d = tileDistance(actor, target)
            local ident = GetUnitVariable(target, 'Ident')
            local worker = ident == 'unit-peon' or ident == 'unit-peasant'
            local threat = d <= 8 and not worker and GetUnitTypeData(ident, 'CanAttack')
            local production = ident == 'unit-orc-barracks' or ident == 'unit-human-barracks' or
               ident == 'unit-orc-town-hall' or ident == 'unit-human-town-hall'
            -- Finish dismantling this base before crossing the map for
            -- another hall. Survivors can otherwise start rebuilding.
            local rank = threat and 1 or d <= 8 and production and 2 or
               d <= 8 and worker and 3 or production and 4 or worker and 5 or
               GetUnitTypeData(ident, 'Building') and 6 or 7
            if not best or rank < priority or rank == priority and d < distance then
               local offer = command(actor, 'attack', target)
               if available(player, offer) then best, priority, distance = offer, rank, d end
            end
         end
         if best then return best end
      end
   end
end

local function matchProposal(config, workers, hall, commitments, freeGold, freeWood)
   local player, race = config.player, config.race
   local front = race == 'human' and 'unit-footman' or 'unit-grunt'
   if ready(player, hall) == 0 then return matchAttack(player, units(player, front)) end
   local farm = 'unit-' .. race .. '-farm'
   local barracks = 'unit-' .. race .. '-barracks'
   local goldHarvest, woodHarvest, harvesting = 0, 0, 0
   local idle, builders = {}, {}
   local building = #commitments > 0
   for _, worker in ipairs(workers) do
      local action = variable(worker, 'CurrentAction')
      if action == 20 then
         harvesting = harvesting + 1
         local kind = variable(worker, 'CurrentOrderResource')
         if kind == 1 then goldHarvest = goldHarvest + 1 end
         if kind == 2 then woodHarvest = woodHarvest + 1 end
      elseif action == 17 and not pendingActors[worker] and AiUnitOnMap(worker) then
         -- A build started by the model has no teacher trial. Respect its
         -- unspent cost and wait for the foundation before adding another.
         local ident = GetUnitVariable(worker, 'CurrentOrderArgument')
         if ident and ident ~= '' then
            building = true
            freeGold = freeGold - GetUnitTypeData(ident, 'Costs', 'gold')
            freeWood = freeWood - GetUnitTypeData(ident, 'Costs', 'wood')
         end
      end
      if not pendingActors[worker] and AiUnitOnMap(worker) and
         variable(worker, 'ResourcesHeld') == 0 then
         if action == 20 then
            builders[#builders + 1] = worker
         elseif GetUnitVariable(worker, 'Idle') then
            idle[#idle + 1] = worker
         end
      end
   end

   -- Assign the first two miners and a woodcutter before scaling up. A
   -- returning builder or fresh trainee fills a missing resource first.
   local goldTarget = math.min(#workers >= 5 and 3 or 2, math.max(1, #workers - 1))
   local wantGold = goldHarvest < goldTarget and (goldHarvest < 2 or woodHarvest > 0) or
      woodHarvest >= 2
   if #idle > 0 and wantGold and not pendingProducts.resource then
      local mines = {}
      for _, mine in ipairs(units('any', 'unit-gold-mine')) do
         if AiUnitOnMap(mine) and variable(mine, 'ResourcesHeld') > 0 then
            mines[#mines + 1] = mine
         end
      end
      for _, worker in ipairs(idle) do
         local mine = nearest(worker, mines)
         local offer = mine and command(worker, 'resource', mine)
         if offer and available(player, offer) then return offer end
      end
   end
   if #workers > 1 and (not wantGold or woodHarvest == 0) and
      not pendingProducts['resource-location'] then
      for _, worker in ipairs(idle) do
         local offer = gatherWood(player, worker, math.max(Map.Info.MapWidth, Map.Info.MapHeight))
         if offer then return offer end
      end
   end

   local halls, producers = units(player, hall), units(player, barracks)
   local space = GetPlayerData(player, 'Supply') - GetPlayerData(player, 'Demand')
   local trainingFront = 0
   for _, producer in ipairs(producers) do
      if variable(producer, 'CurrentAction') == 10 then
         space = space - 1
         if GetUnitVariable(producer, 'CurrentOrderArgument') == front then trainingFront = trainingFront + 1 end
      end
   end
   for _, producer in ipairs(halls) do
      if variable(producer, 'CurrentAction') == 10 then space = space - 1 end
   end
   local function affordable(ident, reserve)
      local gold = GetUnitTypeData(ident, 'Costs', 'gold')
      local wood = GetUnitTypeData(ident, 'Costs', 'wood')
      if reserve then
         gold = gold + reserve * GetUnitTypeData(front, 'Costs', 'gold')
         wood = wood + reserve * GetUnitTypeData(front, 'Costs', 'wood')
      end
      return freeGold >= gold and freeWood >= wood
   end
   local function train(slots, ident, reserve)
      if space <= 0 or not affordable(ident, reserve) then return end
      for _, producer in ipairs(slots) do
         if GetUnitVariable(producer, 'Idle') then
            local offer = command(producer, 'train', ident)
            if available(player, offer, config.scenario) then return offer end
         end
      end
   end
   local function build(ident)
      if building or #workers == 0 or pendingProducts['build-at:' .. ident] or
         #units(player, ident) > ready(player, ident) or not affordable(ident) or
         not catalog(player, config.worker, 'build-at', ident) or
         not AiCanProduceType(player, ident) then return end
      local legalSite
      local function tryBuilder(builder)
         local offer = site(player, builder, ident, config, false, commitments)
         if not offer and not legalSite then
            legalSite = site(player, builder, ident, config, true) or false
         end
         return offer
      end
      for _, builder in ipairs(idle) do
         local offer = tryBuilder(builder)
         if offer then return offer end
      end
      if harvesting > 1 then
         for _, builder in ipairs(builders) do
            local kind = variable(builder, 'CurrentOrderResource')
            if kind == 1 and goldHarvest > 1 or kind == 2 and woodHarvest > 1 or harvesting == 2 then
               local offer = tryBuilder(builder)
               if offer then return offer end
            end
         end
      end
      return nil, legalSite == false and ident or nil
   end
   local readyBarracks = ready(player, barracks)
   -- Once production exists, an idle line takes priority over expansion.
   if readyBarracks > 0 and catalog(player, barracks, 'train', front) then
      local offer = train(producers, front)
      if offer then return offer end
   end
   -- Harvesters cannot legally switch resources through the staged menus.
   -- When all are busy, train an empty worker or let needed construction
   -- release a spare collector; never stop an order or discard its cargo.
   local missing = harvesting == #workers and (goldHarvest == 0 or woodHarvest == 0)
   if #workers < 5 or missing then
      local offer = train(halls, config.worker)
      if offer then return offer end
   end
   local blockedBuilding
   if space <= 3 and (space <= 0 or readyBarracks > 0 or ready(player, farm) == 0) then
      local offer, blocked = build(farm)
      if offer then return offer end
      blockedBuilding = blocked
   end
   local frontliners = units(player, front)
   -- Heavy losses need reinforcements too: do not wait for two soldiers to
   -- survive together if every line is busy and a full replacement wave is
   -- already paid for. Reserve room and money for the new line as well.
   local nextLines = readyBarracks + 1
   local expand = not blockedBuilding and readyBarracks >= 1 and readyBarracks < 3 and
      trainingFront == readyBarracks and goldHarvest >= 3 and woodHarvest >= 1 and #workers >= 5 and
      space >= nextLines and affordable(barracks, nextLines) and
      (#frontliners >= nextLines or affordable(barracks, 2 * nextLines))
   if readyBarracks == 0 or expand then
      local offer, blocked = build(barracks)
      if offer then return offer end
      blockedBuilding = blockedBuilding or blocked
   end
   if blockedBuilding and catalog(player, hall, 'build-at', 'unit-road') and
      freeGold >= GetUnitTypeData(blockedBuilding, 'Costs', 'gold') +
         GetUnitTypeData('unit-road', 'Costs', 'gold') and
      freeWood >= GetUnitTypeData(blockedBuilding, 'Costs', 'wood') +
         GetUnitTypeData('unit-road', 'Costs', 'wood') and
      AiCanProduceType(player, 'unit-road') then
      for _, producer in ipairs(halls) do
         if GetUnitVariable(producer, 'Idle') then
            local offer = site(player, producer, 'unit-road', config, false, commitments)
            if offer then return offer end
         end
      end
   end
   if #workers >= 5 and #workers < 7 and space > 2 and trainingFront > 0 and #frontliners > 0 then
      local offer = train(halls, config.worker, readyBarracks)
      if offer then return offer end
   end
   return matchAttack(player, frontliners)
end

local function suggest(config, pending)
   local player, race = config.player, config.race
   local workers = units(player, config.worker)
   local hall = 'unit-' .. race .. '-town-hall'
   local commitments, freeGold, freeWood = buildCommitments(player, pending)
   -- A live native Build17 order reserves its site, but the map can still
   -- change before its foundation appears. Defer only new construction until
   -- that matching foundation is observed; other work remains available.
   local awaitingFoundation = #commitments > 0
   local function canCommit(ident)
      return freeGold >= GetUnitTypeData(ident, 'Costs', 'gold') and
         freeWood >= GetUnitTypeData(ident, 'Costs', 'wood')
   end
   -- The first hall is the only deposit for mined gold. Do not send the first
   -- workers to a mine from a hall-less start and strand their cargo there.
   if #units(player, hall) == 0 then
      for _, worker in ipairs(workers) do
         if (GetUnitVariable(worker, 'Idle') or variable(worker, 'CurrentAction') == 20) and
            (config.scenario ~= 'match' or
               AiUnitOnMap(worker) and variable(worker, 'ResourcesHeld') == 0) then
            if not awaitingFoundation and
               catalog(player, config.worker, 'build-at', config.first_hall) and
               AiCanProduceType(player, config.first_hall) and
               canCommit(config.first_hall) then
               local offer = site(player, worker, config.first_hall, config, false, commitments)
               if offer then return offer end
            end
         end
      end
      -- A partly constructed first hall is not a functioning deposit either.
      -- Losing the last hall must not turn all surviving troops into Wait labels.
      if config.scenario == 'match' then
         return matchAttack(player, units(player, race == 'human' and 'unit-footman' or 'unit-grunt'))
      end
      return
   end
   -- Cargo already collected by this worker is a stronger immediate
   -- economy signal than issuing a fresh harvest order to anyone else.
   if ready(player, hall) > 0 then
      for _, worker in ipairs(workers) do
         if GetUnitVariable(worker, 'Idle') and
            variable(worker, 'ResourcesHeld') > 0 and
            variable(worker, 'CurrentAction') ~= 20 then
            local depot = nearest(worker, units(player, hall))
            local offer = depot and command(worker, 'return-goods', depot)
            if offer and available(player, offer) then return offer end
         end
      end
   end
   if config.scenario == 'match' then
      return matchProposal(config, workers, hall, commitments, freeGold, freeWood)
   end
   local mines = units('any', 'unit-gold-mine')
   local harvesting = 0
   for _, worker in ipairs(workers) do
      if variable(worker, 'CurrentAction') == 20 then harvesting = harvesting + 1 end
   end
   local requiredGoldWorkers = math.min(2, math.max(0, #workers - 1))
   for _, worker in ipairs(workers) do
      if GetUnitVariable(worker, 'Idle') and harvesting < requiredGoldWorkers then
         local mine = nearest(worker, mines)
         local offer = mine and command(worker, 'resource', mine)
         if offer and available(player, offer) then return offer end
      end
   end
   if #workers > 2 and (harvesting < #workers or resource(player, 'wood') < 500) then
      for _, worker in ipairs(workers) do
         if GetUnitVariable(worker, 'Idle') then
            local offer = gatherWood(player, worker, 16)
            if offer then return offer end
         end
      end
   end
   -- Preserve the seeded technology witnesses until actual train/research jobs
   -- finish; a distant passive opponent is not an urgent combat opportunity.
   if config.scenario ~= 'technology' then
      local urgent = magical(config) or tactical(config)
      if urgent then return urgent end
   end
   -- Production requirements are derived from observable counts and supply, not
   -- from a secret per-fixture target. Roads remain legal and may clear real sites.
   -- The hall above precedes mining; other buildings follow natural economy.
   local buildings = config.buildings
   if not awaitingFoundation and #units(player, 'unit-wall') == 0 then
      local ownHall = units(player, hall)[1]
      local threat = ownHall and nearest(ownHall, units(config.enemy))
      if threat and math.max(math.abs(variable(ownHall, 'PosX') - variable(threat, 'PosX')),
         math.abs(variable(ownHall, 'PosY') - variable(threat, 'PosY'))) <= 14 then
         for _, builder in ipairs(units(player)) do
            local ident = GetUnitVariable(builder, 'Ident')
            if GetUnitVariable(builder, 'Idle') and
               catalog(player, ident, 'build-at', 'unit-wall') and
               canCommit('unit-wall') then
               local offer = site(player, builder, 'unit-wall', config, false, commitments)
               if offer then return offer end
            end
         end
      end
   end
   if ready(player, hall) == 0 then return end
   if #workers < 5 and ready(player, hall) > 0 then
      for _, producer in ipairs(units(player, hall)) do
         local offer = command(producer, 'train', config.worker)
         if GetUnitVariable(producer, 'Idle') and canCommit(config.worker) and
            available(player, offer) then return offer end
      end
   end
   local blockedBuilding
   for _, ident in ipairs(buildings) do
      local existing = #units(player, ident)
      local readyCount = ready(player, ident)
      local desired = 1
      if ident == hall and #workers >= 5 and resource(player, 'gold') > 1800 then
         desired = 2
      elseif ident == 'unit-' .. race .. '-farm' then
         desired = math.max(1, existing)
         if readyCount == existing and
            GetPlayerData(player, 'Demand') + 3 >= GetPlayerData(player, 'Supply') then
            desired = existing + 1
         end
      end
      if not awaitingFoundation and readyCount < desired and existing < desired and
         catalog(player, config.worker, 'build-at', ident) and
         AiCanProduceType(player, ident) and canCommit(ident) then
         local legalSite = false
         for _, worker in ipairs(workers) do
            if site(player, worker, ident, config, true) then legalSite = true end
            if (GetUnitVariable(worker, 'Idle') or variable(worker, 'CurrentAction') == 20 and harvesting > 1) then
               local offer = site(player, worker, ident, config, false, commitments)
               if offer then return offer end
            end
         end
         if ident ~= hall and not legalSite and not blockedBuilding then blockedBuilding = ident end
      end
   end
   -- A road is a neutral decoration. Extend its connected network only when
   -- an affordable missing building has no legal footprint yet. Do not confuse
   -- a busy worker or a resource shortage with missing road connectivity.
   if blockedBuilding and #workers > 0 then
      local roadBuilder = units(player, hall)[1]
      local needRoad = roadBuilder and catalog(player, hall, 'build-at', 'unit-road') and
         freeGold >= GetUnitTypeData(blockedBuilding, 'Costs', 'gold') +
            GetUnitTypeData('unit-road', 'Costs', 'gold') and
         freeWood >= GetUnitTypeData(blockedBuilding, 'Costs', 'wood')
      if needRoad and GetUnitVariable(roadBuilder, 'Idle') and
         AiCanProduceType(player, 'unit-road') then
         -- CanBuildUnitType enforces adjacent existing roads/halls and rejects
         -- occupied sites, so each observed addition genuinely extends the map.
         local offer = site(player, roadBuilder, 'unit-road', config, false, commitments)
         if offer then return offer end
      end
   end
   for _, ident in ipairs(config.train) do
      if ready(player, ident) < 2 then
         for _, actor in ipairs(units(player)) do
            local offer = command(actor, 'train', ident)
            if GetUnitVariable(actor, 'Idle') and canCommit(ident) and
               catalog(player, GetUnitVariable(actor, 'Ident'), 'train', ident) and
               available(player, offer) then return offer end
         end
      end
   end
   for _, upgrade in ipairs(config.research) do
      if GetPlayerData(player, 'Allow', upgrade) ~= 'R' then
         for _, actor in ipairs(units(player)) do
            local ident = GetUnitVariable(actor, 'Ident')
            local offer = command(actor, 'research', upgrade)
            if GetUnitVariable(actor, 'Idle') and catalog(player, ident, 'research', upgrade) and
               available(player, offer) then return offer end
         end
      end
   end
   if config.scenario == 'technology' then return end
   local enemies = units(config.enemy)
   for _, actor in ipairs(units(player)) do
      local ident = GetUnitVariable(actor, 'Ident')
      if GetUnitVariable(actor, 'Idle') then
         for _, spell in ipairs(config.magicSpell and {} or config.spells) do
            if not situationalSpells[spell] and catalog(player, ident, 'cast-unit', spell) then
               for _, target in ipairs(enemies) do
                  local offer = command(actor, 'cast-unit', {spell = spell, target = target})
                  if available(player, offer) then return offer end
               end
               for _, target in ipairs(units(player)) do
                  local offer = command(actor, 'cast-unit', {spell = spell, target = target})
                  if available(player, offer) then return offer end
               end
            end
            if not situationalSpells[spell] and usefulSpell(player, spell) and
               catalog(player, ident, 'cast-position', spell) then
               local target = nearest(actor, enemies)
               local x = target and variable(target, 'PosX') or variable(actor, 'PosX')
               local y = target and variable(target, 'PosY') or variable(actor, 'PosY')
               local offer = command(actor, 'cast-position', {spell = spell, x = x, y = y})
               if available(player, offer) then return offer end
            end
         end
         if #enemies > 0 and ident ~= config.worker and
            (actor ~= config.magicReservedActor or focusedCompleted) then
            local target = nearest(actor, enemies)
            if not GetUnitTypeData(ident, 'Building') or inAttackRange(actor, target) then
               local offer = command(actor, 'attack', target)
               if available(player, offer) then return offer end
            end
         end
      end
   end
end
local function snapshot(player, spec)
   if spec.kind == 'autocast' then
      return snapshot(player, {kind = spec.effect_kind, id = spec.effect_id, owner = spec.owner})
   end
   if spec.kind == 'unit' then return ready(player, spec.id) end
   if spec.kind == 'road' then return #units('any', 'unit-road') end
   if spec.kind == 'research' then return GetPlayerData(player, 'Allow', spec.id) end
   if spec.kind == 'resource' then return GetPlayerData(player, 'TotalResources', spec.id) end
   if spec.kind == 'mode' then return #units(player, spec.id) end
   if spec.kind == 'enemy_status' or spec.kind == 'enemy_hp' or
      spec.kind == 'own_status' or spec.kind == 'own_hp' then
      local owner = (spec.kind == 'enemy_status' or spec.kind == 'enemy_hp') and spec.owner or player
      local field = (spec.kind == 'own_hp' or spec.kind == 'enemy_hp') and 'HitPoints' or spec.id
      local total = 0
      for _, slot in ipairs(units(owner)) do
         if not GetUnitTypeData(GetUnitVariable(slot, 'Ident'), 'Building') then
            total = total + (tonumber(GetUnitVariable(slot, field)) or 0)
         end
      end
      return total
   end
   error('Unknown evidence kind: ' .. tostring(spec.kind))
end
local function targetValue(spec, slot)
   local kind = spec.kind == 'autocast' and spec.effect_kind or spec.kind
   if kind ~= 'own_hp' and kind ~= 'enemy_hp' and
      kind ~= 'own_status' and kind ~= 'enemy_status' then return nil end
   if not AiUnitOnMap(slot) then
      return kind == 'enemy_hp' and 0 or nil
   end
   local field = (kind == 'own_hp' or kind == 'enemy_hp') and 'HitPoints' or
      (spec.kind == 'autocast' and spec.effect_id or spec.id)
   return variable(slot, field)
end
local function changed(spec, before, after)
   if spec.kind == 'autocast' then
      return changed({kind = spec.effect_kind}, before, after)
   end
   if spec.kind == 'research' then return before ~= 'R' and after == 'R' end
   if spec.kind == 'enemy_hp' then return type(after) == 'number' and after < before end
   return type(after) == 'number' and after > before
end
-- A prepared cancellation game is a native save, not a reconstruction of
-- orders. Keep the preparation teacher out of the regular capability observer.
local function preparedSlots()
   local entries = {}
   for _, slot in ipairs(units('any')) do
      entries[#entries + 1] = tostring(slot) .. ':' ..
         GetUnitVariable(slot, 'Ident') .. ':' .. tostring(variable(slot, 'Player'))
   end
   table.sort(entries)
   return table.concat(entries, ',')
end
local function preparedState(config, builder, foundation, trainer, researcher, x, y)
   local spec, player = config.prepared, config.player
   if not builder or not foundation or not trainer or not researcher then return nil end
   local function owns(slot, ident, action)
      return variable(slot, 'Player') == player and
         GetUnitVariable(slot, 'Ident') == ident and
         variable(slot, 'HitPoints') > 0 and
         (not action or variable(slot, 'CurrentAction') == action)
   end
   if not owns(builder, config.worker, 17) or AiUnitOnMap(builder) or
      not owns(foundation, spec.building, 13) or
      not owns(trainer, spec.trainer, 10) or
      not owns(researcher, spec.researcher, 12) or
      GetUnitVariable(trainer, 'CurrentOrderArgument') ~= spec.trainee or
      GetUnitVariable(researcher, 'CurrentOrderArgument') ~= spec.upgrade or
      variable(foundation, 'PosX') ~= x or variable(foundation, 'PosY') ~= y then
      return nil
   end
   for _, pair in ipairs({{foundation, 'cancel-build'},
      {trainer, 'cancel-training'}, {researcher, 'cancel-research'}}) do
      if not AiCanPublishCommandBatch(player, {command(pair[1], pair[2])}) then
         return nil
      end
   end
   return {cycle = GameCycle, player = player, builder = builder,
      builder_contained = true, foundation = foundation, trainer = trainer,
      researcher = researcher, building_ident = spec.building,
      trainee = spec.trainee, upgrade = spec.upgrade,
      x = x, y = y, gold = resource(player, 'gold'),
      wood = resource(player, 'wood'), slots = preparedSlots()}
end
local function installPreparation(config)
   assert(config.mode == 'collect' and config.saveName and config.prepared)
   assert(type(AiSetExecutionDiagnostics) == 'function' and
      AiSetExecutionDiagnostics(true), 'native AI execution diagnostics must be enabled')
   local spec, player = config.prepared, config.player
   local trainer = units(player, spec.trainer)[1]
   local researcher = units(player, spec.researcher)[1]
   local builder = units(player, config.worker)[1]
   assert(trainer and researcher and builder, 'missing native preparation actors')
   local publications = {}
   local foundation, buildX, buildY, constructionStartedCycle
   local server = GetWar1gusAiServer()
   assert(server == nil, 'preparation must not start a model server')
   local initialGold, initialWood = resource(player, 'gold'), resource(player, 'wood')
   event('curriculum_preparation_start', {cycle = GameCycle, player = player,
      gold = initialGold, wood = initialWood, slots = preparedSlots(),
      live_server = false})
   War1gusAiTeacherProposal = function(playerIndex)
      if playerIndex ~= player then return nil end
      if not publications.research then
         local offer = command(researcher, 'research', spec.upgrade)
         if AiCanPublishCommandBatch(player, {offer}) then return offer end
         return nil
      end
      if not publications.train then
         local offer = command(trainer, 'train', spec.trainee)
         if AiCanPublishCommandBatch(player, {offer}) then return offer end
         return nil
      end
      if not publications['build-at'] then
         return site(player, builder, spec.building, config, false)
      end
      return nil
   end
   War1gusAiTeacherEvent = function(kind, playerIndex, proposal, attemptCycle,
      attemptId, accepted, reason)
      if playerIndex ~= player then return false end
      if kind == 'publication' then
         event('curriculum_preparation_publication', {cycle = GameCycle,
            attempt_cycle = attemptCycle, attempt_id = attemptId, actor = proposal.actor,
            verb = proposal.verb, accepted = accepted, reason = reason})
         if not accepted then
            event('curriculum_precondition_failed', {cycle = GameCycle,
               reason = 'preparation-publication-rejected', verb = proposal.verb})
            StopGame(GameQuitToMenu)
            return false
         end
         publications[proposal.verb] = GameCycle
         if proposal.verb == 'build-at' then
            buildX, buildY = proposal.argument.x, proposal.argument.y
         end
      end
      return false
   end
   local deadline = GameCycle + config.timeout
   -- SaveTriggers persists masks, not closures. Keep both preparation slots
   -- active so replay does not disable an unrelated default game trigger.
   local accelerated = false
   AddTrigger(function() return not accelerated and GameCycle >= 1 end, function()
      accelerated = true
      SetGameSpeed(75)
      SetFastForwardCycle(deadline)
      return true
   end)
   AddTrigger(function() return GameCycle >= 1 end, function()
      local executions, dropped = AiDrainExecutionDiagnostics()
      assert(dropped == 0, 'preparation lost native execution diagnostics')
      for _, execution in ipairs(executions) do
         if execution.kind == 'construction-start' and
            execution.actor == builder and execution.owner == player and
            execution.ident == spec.building and execution.x == buildX and
            execution.y == buildY then
            foundation = execution.unit
            constructionStartedCycle = execution.cycle
            event('construction_start_effect', {cycle = execution.cycle,
               actor = execution.actor, unit = execution.unit,
               ident = execution.ident, owner = execution.owner,
               x = execution.x, y = execution.y})
         elseif execution.kind == 'build-failure' and execution.actor == builder then
            event('curriculum_precondition_failed', {cycle = GameCycle,
               reason = 'preparation-build-failure'})
            StopGame(GameQuitToMenu)
            return false
         end
      end
      local state = constructionStartedCycle and preparedState(config, builder,
         foundation, trainer, researcher, buildX, buildY)
      if state and GameCycle >= constructionStartedCycle + 8 and
         GameCycle > math.max(publications.research or 0,
            publications.train or 0, publications['build-at'] or 0) + 8 then
         assert(state.gold < initialGold and state.wood <= initialWood,
            'native preparation did not pay for the jobs')
         assert(GetWar1gusAiServer() == nil,
            'preparation unexpectedly started a model server')
         assert(SaveGame(config.saveName) == 0, 'native prepared save failed')
         state.live_server = false
         event('curriculum_preparation_ready', state)
         StopGame(GameQuitToMenu)
         return false
      end
      if GameCycle >= deadline then
         event('curriculum_precondition_failed', {cycle = GameCycle,
            reason = 'preparation-timeout'})
         StopGame(GameQuitToMenu)
         return false
      end
      return true
   end)
end
local function validateRestoredPreparation(config)
   local expected = assert(config.expectedPreparation, 'missing preparation receipt')
   local slots = preparedSlots()
   if slots ~= expected.slots then
      event('curriculum_precondition_failed', {cycle = GameCycle,
         reason = 'native-restore-mismatch', field = 'slots',
         expected = expected.slots or 'nil', actual = slots})
      error('native prepared cancellation slots changed')
   end
   if War1gusAiTeacherProposal ~= nil or War1gusAiTeacherEvent ~= nil then
      event('curriculum_precondition_failed', {cycle = GameCycle,
         reason = 'setup-teacher-survived-restore'})
      error('setup teacher survived native restore')
   end
   local state = preparedState(config, expected.builder, expected.foundation,
      expected.trainer, expected.researcher, expected.x, expected.y)
   local fields = {'cycle', 'player', 'builder', 'builder_contained',
      'foundation', 'trainer', 'researcher', 'building_ident', 'trainee',
      'upgrade', 'x', 'y', 'gold', 'wood', 'slots'}
   for _, field in ipairs(fields) do
      if not state or state[field] ~= expected[field] then
         event('curriculum_precondition_failed', {cycle = GameCycle,
            reason = 'native-restore-mismatch', field = field,
            expected = expected[field] or 'nil',
            actual = state and state[field] or 'nil'})
         error('native prepared cancellation state changed: ' .. field)
      end
   end
   state.teacher_hooks = false
   event('curriculum_restore_ready', state)
end
local function suggestPreparedCancellation(config, committed)
   local expected, player = config.expectedPreparation, config.player
   for _, pair in ipairs({{expected.foundation, 'cancel-build', 13},
      {expected.trainer, 'cancel-training', 10},
      {expected.researcher, 'cancel-research', 12}}) do
      local actor, verb, action = pair[1], pair[2], pair[3]
      if not committed[actor] and AiUnitOnMap(actor) and
         variable(actor, 'CurrentAction') == action then
         local offer = command(actor, verb)
         if available(player, offer) then return offer end
      end
   end
end

-- Preparation runs without a model server. Its native save is the common
-- starting opportunity for collection and evaluation, including a real
-- spell-created (and expiring) summon or a live order to stop.
local function installControlPreparation(config)
   local focus, player = config.control, config.player
   assert(config.mode == 'collect' and config.saveName)
   assert(AiSetExecutionDiagnostics(true), 'native diagnostics required')
   assert(GetWar1gusAiServer() == nil, 'preparation started model server')
   local caster = focus.caster and units(player, focus.caster)[1]
   local actor = not caster and units(player, focus.unit)[1] or nil
   local casterMana = caster and variable(caster, 'Mana') or -1
   local casterManaMax = caster and
      (tonumber(GetUnitVariable(caster, 'Mana', 'Max')) or -1) or -1
   local spellAllow = caster and GetPlayerData(player, 'Allow', focus.upgrade) or ''
   local spellReceipt, spawnReceipt, preOrderCycle, preOrderVerb
   local submittedSpell, submittedOrder = false, false
   local deadline = GameCycle + 400
   event('curriculum_control_preparation_start', {cycle = GameCycle,
      player = player, key = focus.key, caster = caster or -1, actor = actor or -1,
      caster_mana = casterMana, caster_mana_max = casterManaMax,
      spell_allow = spellAllow, gold = resource(player, 'gold'), slots = preparedSlots()})
   War1gusAiTeacherProposal = function(index)
      if index ~= player then return nil end
      if caster and not submittedSpell then
         local x, y = variable(caster, 'PosX') + 2, variable(caster, 'PosY')
         local offer = command(caster, 'cast-position', {spell = focus.spell, x = x, y = y})
         if AiCanPublishCommandBatch(player, {offer}) then return offer end
      end
      if focus.verb == 'stop' and actor and not submittedOrder then
         local offer
         if focus.unit == 'unit-wounded-lothar' then
            offer = command(actor, 'stand-ground')
         else
            offer = command(actor, 'move',
               {variable(actor, 'PosX') + 12, variable(actor, 'PosY')})
         end
         if AiCanPublishCommandBatch(player, {offer}) then return offer end
      end
   end
   War1gusAiTeacherEvent = function(kind, index, proposal, _, _, accepted)
      if index ~= player or kind ~= 'publication' then return false end
      assert(accepted, 'native control preparation command rejected')
      if proposal.verb == 'cast-position' then submittedSpell = true
      else
         submittedOrder = true
         preOrderVerb = proposal.verb
         preOrderCycle = GameCycle
      end
      return false
   end
   AddTrigger(function() return GameCycle >= 1 end, function()
      SetGameSpeed(75)
      SetFastForwardCycle(deadline)
      return false
   end)
   AddTrigger(function() return GameCycle >= 1 end, function()
      local executions, dropped = AiDrainExecutionDiagnostics()
      assert(dropped == 0, 'native control preparation dropped diagnostics')
      for _, execution in ipairs(executions) do
         if execution.kind == 'spell' and caster and execution.actor == caster and
            execution.spell == focus.spell and not execution.automatic then
            spellReceipt = execution.cycle
         elseif execution.kind == 'spawn' and caster and execution.actor == caster and
            execution.owner == player and execution.ident == focus.unit then
            actor, spawnReceipt = execution.unit, execution.cycle
         end
      end
      local action = actor and AiUnitOnMap(actor) and variable(actor, 'CurrentAction')
      local expected = preOrderVerb == 'move' and 5 or 2
      if actor and (not caster or spellReceipt and spawnReceipt and
         spawnReceipt >= spellReceipt) and
         (focus.verb ~= 'stop' or preOrderCycle and action == expected and
            GameCycle >= preOrderCycle + 2) and
         (focus.verb == 'stop' or GameCycle >= (spawnReceipt or 0) + 2) then
         local state = {cycle = GameCycle, player = player, key = focus.key,
            actor = actor, caster = caster or -1, spell_cycle = spellReceipt or -1,
            spawn_cycle = spawnReceipt or -1, pre_order = preOrderVerb or '',
            caster_mana_before = casterMana, caster_mana_max_before = casterManaMax,
            caster_mana_after = caster and variable(caster, 'Mana') or -1,
            spell_allow = spellAllow, action = action,
            gold = resource(player, 'gold'), slots = preparedSlots(),
            live_server = false}
         assert(SaveGame(config.saveName) == 0, 'native control save failed')
         event('curriculum_control_preparation_ready', state)
         StopGame(GameQuitToMenu)
         return false
      end
      if GameCycle >= deadline then
         event('curriculum_precondition_failed', {cycle = GameCycle,
            reason = 'native-control-preparation-timeout', key = focus.key})
         StopGame(GameQuitToMenu)
         return false
      end
      return true
   end)
end

local function focusedControl(config)
   local focus = config.control
   if config.controlCommitted then return end
   local actor = units(config.player, focus.unit)[1]
   if not actor or actor ~= config.expectedControl.actor then return end
   local offer
   if focus.verb == 'move' then
      offer = command(actor, 'move',
         {variable(actor, 'PosX') + 8, variable(actor, 'PosY')})
   elseif focus.verb == 'attack' then
      local target = nearest(actor, units(config.enemy))
      if target and tileDistance(actor, target) <= 12 then
         offer = command(actor, 'attack', target)
      end
   else
      offer = command(actor, focus.verb)
   end
   -- The catalog lists typed productions/spells, not ordinary unit orders.
   -- Native command preflight is authoritative for this actor and target.
   if offer and available(config.player, offer) then return offer end
end

function War1gusCurriculumInstall(config)
   attackAwaitingHit = {}
   if config.scenario == 'control' then
      if config.phase == 'prepare' then
         installControlPreparation(config)
         return
      end
      assert(config.phase == 'resume' and config.expectedControl,
         'missing prepared control state')
      local expected, focus = config.expectedControl, config.control
      local actor = units(config.player, focus.unit)[1]
      assert(actor == expected.actor and AiUnitOnMap(actor) and
         variable(actor, 'CurrentAction') == expected.action and
         (focus.verb ~= 'stop' or expected.action == 5 or expected.action == 2),
         'restored control actor/order differs from native save')
      event('curriculum_control_restore_ready', {cycle = GameCycle,
         actor = actor, action = variable(actor, 'CurrentAction'),
         key = focus.key, player = config.player, teacher_hooks = false})
   end
   if config.scenario == 'cancellation' then
      if config.phase == 'prepare' then
         installPreparation(config)
         return
      end
      assert(config.phase == 'resume', 'invalid cancellation phase')
      -- Evaluation never even temporarily exposes a setup teacher.
      if config.mode == 'evaluate' then
         War1gusAiTeacherProposal, War1gusAiTeacherEvent = nil, nil
      end
      validateRestoredPreparation(config)
   end
   assert(config.mode == 'collect' or config.mode == 'evaluate')
   assert(config.player ~= config.enemy)
   if config.mode == 'collect' and config.scenario == 'magic' and
      config.magicPreference == 'auto' and
      (config.magicSpell == 'spell-summon-scorpions' or
       config.magicSpell == 'spell-summon-spiders' or
       config.magicSpell == 'spell-poison-cloud' or
       config.magicSpell == 'spell-raise-dead' or
       config.magicSpell == 'spell-invisibility' or
       config.race == 'orc' and config.magicSpell == 'spell-summon-daemon') then
      -- Only the initially sparse caster is withheld from the teacher's
      -- distant attack/patrol fallback until the real spell has an effect.
      -- Native autoattack and every model action remain available.
      config.magicReservedActor = units(config.player, config.magicActor)[1]
   end
   assert(type(AiSetExecutionDiagnostics) == 'function' and
      AiSetExecutionDiagnostics(true), 'native AI execution diagnostics must be enabled')
   if config.savedCargoPrecondition then
      local readyCargo = 0
      for _, worker in ipairs(units(config.player, config.worker)) do
         local held = variable(worker, 'ResourcesHeld')
         local resourceId = variable(worker, 'CurrentResource')
         if AiUnitOnMap(worker) and GetUnitVariable(worker, 'Idle') and
            held > 0 and resourceId > 0 then
            readyCargo = readyCargo + 1
            event('curriculum_precondition_ready', {cycle = GameCycle,
               player = config.player, actor = worker, held = held,
               resource_id = resourceId, source = 'saved-unit-cargo'})
         end
      end
      if readyCargo ~= 2 then
         event('curriculum_precondition_failed', {cycle = GameCycle,
            player = config.player, ready = readyCargo,
            reason = 'expected-two-idle-saved-unit-cargo-workers'})
      end
   end
   -- Catalog rows prove availability only, never a successful effect. The
   -- catalog grows as new actor types are trained or summoned; preserve its
   -- union across the whole match rather than just the opening roster.
   local knownCatalog, catalogCount = {}, 0
   local function observeCatalog()
      for _, entry in ipairs(AiActionCatalog(config.player)) do
         local key = entry.actor .. '\0' .. entry.verb .. '\0' .. entry.argument
         if not knownCatalog[key] then
            knownCatalog[key] = true
            catalogCount = catalogCount + 1
            event('curriculum_catalog', {cycle = GameCycle, actor = entry.actor,
               verb = entry.verb, argument = entry.argument})
         end
      end
   end
   observeCatalog()
   -- In the peaceful technology fixture, compare the same native spell
   -- preflight before research starts and after Allow becomes R. This checks
   -- actual command availability, not the type-level action catalog.
   local probeFields = {'HitPoints', 'Mana', 'PosX', 'PosY', 'CurrentAction',
      'Slow', 'Poison', 'Invisible', 'UnholyArmor'}
   local spellExecutions, diagnosticDrops = {}, 0
   local function probeState(slot)
      if not slot or not AiUnitOnMap(slot) then return nil end
      local state = {ident = GetUnitVariable(slot, 'Ident'),
         owner = variable(slot, 'Player'),
         mana_max = tonumber(GetUnitVariable(slot, 'Mana', 'Max')) or 0,
         hp_max = tonumber(GetUnitVariable(slot, 'HitPoints', 'Max')) or 0}
      for _, field in ipairs(probeFields) do state[field] = variable(slot, field) end
      return state
   end
   local function sameProbe(before, after)
      if not before or not after then return before == after end
      for field, value in pairs(before) do
         if after[field] ~= value then return false end
      end
      return true
   end
   local function probeFingerprint(probe, actorState, targetState)
      local parts = {probe.actor, probe.target or -1, probe.x, probe.y}
      for _, state in ipairs({actorState, targetState or false}) do
         if state then
            parts[#parts + 1] = state.ident
            parts[#parts + 1] = state.owner
            parts[#parts + 1] = state.hp_max
            parts[#parts + 1] = state.mana_max
            for _, field in ipairs(probeFields) do parts[#parts + 1] = state[field] end
         else
            parts[#parts + 1] = 'no-target'
         end
      end
      return table.concat(parts, '|')
   end
   local function researchBaseline(upgrade, rule, actor, caster, target)
      local x, y = caster.PosX, caster.PosY
      local argument = rule.verb == 'cast-unit' and
         {spell = rule.spell, target = target} or
         rule.verb == 'cast-position' and {spell = rule.spell, x = x, y = y} or
         rule.spell
      local candidate = command(actor, rule.verb, argument)
      return {spell = rule.spell, verb = rule.verb,
         target_kind = rule.target_kind, actor = actor, target = target,
         x = x, y = y, candidate = candidate,
         actor_before = caster, target_before = probeState(target),
         before_allow = GetPlayerData(config.player, 'Allow', upgrade),
         baseline_cycle = GameCycle,
         spell_executions_before = spellExecutions[actor] or 0,
         diagnostic_drops_before = diagnosticDrops,
         before_available = AiCanPublishCommandBatch(config.player, {candidate})}
   end
   local function researchProbe(upgrade)
      if config.scenario ~= 'technology' then return nil end
      local rule = config.spell_research and config.spell_research[upgrade]
      if not rule then return nil end
      for _, actor in ipairs(units(config.player, rule.actor)) do
         local caster = probeState(actor)
         if caster and caster.Mana > 0 and caster.Mana == caster.mana_max and
            caster.CurrentAction == 1 then
            local target
            if rule.target_kind == 'wounded-ally' or rule.target_kind == 'owned-unit' then
               for _, slot in ipairs(units(config.player, config.train[2])) do
                  local state = probeState(slot)
                  if state and (rule.target_kind ~= 'wounded-ally' or
                     state.HitPoints < state.hp_max) then
                     target = slot
                     break
                  end
               end
            elseif rule.target_kind == 'enemy-unit' then
               for _, slot in ipairs(units(config.enemy)) do
                  if AiUnitOnMap(slot) and
                     not GetUnitTypeData(GetUnitVariable(slot, 'Ident'), 'Building') then
                     target = slot
                     break
                  end
               end
            end
            if rule.verb ~= 'cast-unit' or target then
               return researchBaseline(upgrade, rule, actor, caster, target)
            end
         end
      end
   end
   -- Evaluation captures each independently eligible pair while Allow=A.
   -- No candidate is published, and a later target never inherits another
   -- target's baseline. Collection keeps its original single-probe behavior.
   local evaluationProbes, evaluationSeen = {}, {}
   local function captureEvaluationProbes(upgrade)
      if config.mode ~= 'evaluate' or config.scenario ~= 'technology' or
         GetPlayerData(config.player, 'Allow', upgrade) ~= 'A' then return end
      local rule = config.spell_research and config.spell_research[upgrade]
      if not rule then return end
      local probes = evaluationProbes[upgrade] or {}
      local seen = evaluationSeen[upgrade] or {}
      evaluationProbes[upgrade], evaluationSeen[upgrade] = probes, seen
      local function capture(actor, caster, target)
         local identity = tostring(actor) .. ':' .. tostring(target or -1)
         if seen[identity] then return end
         local baseline = researchBaseline(upgrade, rule, actor, caster, target)
         if baseline.before_allow == 'A' and not baseline.before_available then
            seen[identity] = true
            probes[#probes + 1] = baseline
         end
      end
      for _, actor in ipairs(units(config.player, rule.actor)) do
         local caster = probeState(actor)
         if caster and caster.owner == config.player and caster.Mana > 0 and
            caster.Mana == caster.mana_max and caster.CurrentAction == 1 then
            if rule.verb ~= 'cast-unit' then
               capture(actor, caster, nil)
            elseif rule.target_kind == 'wounded-ally' or
               rule.target_kind == 'owned-unit' then
               for _, target in ipairs(units(config.player)) do
                  local state = probeState(target)
                  if state and state.owner == config.player and
                     not GetUnitTypeData(state.ident, 'Building') and
                     (rule.target_kind ~= 'wounded-ally' or
                     state.HitPoints < state.hp_max) then
                     capture(actor, caster, target)
                  end
               end
            elseif rule.target_kind == 'enemy-unit' then
               for _, target in ipairs(units(config.enemy)) do
                  if AiUnitOnMap(target) and
                     not GetUnitTypeData(GetUnitVariable(target, 'Ident'), 'Building') then
                     capture(actor, caster, target)
                  end
               end
            end
         end
      end
   end
   local function reportResearchUnlock(key, upgrade, probe, afterAllow)
      if not probe or probe.before_allow ~= 'A' or probe.before_available or
         afterAllow ~= 'R' or not AiUnitOnMap(probe.actor) then return end
      local actorAfter, targetAfter = probeState(probe.actor), probeState(probe.target)
      if not sameProbe(probe.actor_before, actorAfter) or
         not sameProbe(probe.target_before, targetAfter) or
         (spellExecutions[probe.actor] or 0) ~= probe.spell_executions_before or
         diagnosticDrops ~= probe.diagnostic_drops_before or
         not AiCanPublishCommandBatch(config.player, {probe.candidate}) then return end
      local fields = {key = key,
         upgrade = upgrade, spell = probe.spell, player = config.player,
         mode = config.mode, cycle = GameCycle, baseline_cycle = probe.baseline_cycle,
         actor = probe.actor,
         actor_ident = actorAfter.ident, verb = probe.verb,
         target_kind = probe.target_kind, target = probe.target or -1,
         target_owner = targetAfter and targetAfter.owner or -1,
         x = probe.x, y = probe.y, before = false, after = true,
         precondition_same = true, allow_before = probe.before_allow,
         precondition_before = probeFingerprint(probe, probe.actor_before, probe.target_before),
         precondition_after = probeFingerprint(probe, actorAfter, targetAfter),
         spell_executions_before = probe.spell_executions_before,
         spell_executions_after = spellExecutions[probe.actor] or 0,
         diagnostic_drops_before = probe.diagnostic_drops_before,
         diagnostic_drops_after = diagnosticDrops,
         allow_after = afterAllow, mana_before = probe.actor_before.Mana,
         mana_after = actorAfter.Mana, hp_before = probe.actor_before.HitPoints,
         hp_after = actorAfter.HitPoints,
         target_hp_before = probe.target_before and probe.target_before.HitPoints or -1,
         target_hp_after = targetAfter and targetAfter.HitPoints or -1}
      event('research_spell_availability_effect', fields)
      return true
   end
   local previous, pending = {}, {}
   -- Collection retains its single baseline. Evaluation retains every genuine
   -- pre-research unavailable pair, emitting at most one unchanged success.
   local researchProbes = {}
   if config.scenario == 'technology' then
      for upgrade in pairs(config.spell_research or {}) do
         if config.mode == 'evaluate' then
            captureEvaluationProbes(upgrade)
         else
            researchProbes[upgrade] = researchProbe(upgrade)
         end
      end
   end
   local preparedGame = config.scenario == 'cancellation' or config.scenario == 'control'
   local nextCycle = preparedGame and GameCycle + 128 or 128
   local deadline = preparedGame and GameCycle + config.timeout or config.timeout
   for _, spec in ipairs(config.capabilities) do
      if spec.kind ~= 'actor_order' and spec.kind ~= 'owned_actor' then
         previous[spec.key] = snapshot(config.player, spec)
      end
   end
   local previousActors = {}
   local function observeActors()
      for _, slot in ipairs(units(config.player)) do
         local action = variable(slot, 'CurrentAction')
         local x, y = variable(slot, 'PosX'), variable(slot, 'PosY')
         local hp = variable(slot, 'HitPoints')
         local before = previousActors[slot]
         if before and (before.action ~= action or before.x ~= x or before.y ~= y or before.hp ~= hp) then
            event('actor_effect', {cycle = GameCycle, actor = slot, ident = GetUnitVariable(slot, 'Ident'),
               before_action = before.action, after_action = action, before_hp = before.hp, after_hp = hp,
               before_x = before.x, before_y = before.y, after_x = x, after_y = y})
         end
         previousActors[slot] = {action = action, x = x, y = y, hp = hp}
      end
   end
   observeActors()
   local observedFields = {'HitPoints', 'PosX', 'PosY', 'Slow', 'Poison', 'Invisible',
      'UnholyArmor', 'Armor', 'PiercingDamage', 'Speed', 'RegenerationRate', 'Mana'}
   local previousUnits = {}
   local function observeUnits(emitChanges)
      local statChanges = {}
      for _, slot in ipairs(units('any')) do
         if AiUnitOnMap(slot) then
            local ident, owner = GetUnitVariable(slot, 'Ident'), variable(slot, 'Player')
            local last = previousUnits[slot]
            local current = {ident = ident, owner = owner}
            for _, field in ipairs(observedFields) do
               local value = variable(slot, field)
               current[field] = value
               if emitChanges and last and last.ident == ident and last.owner == owner and
                  last[field] ~= value then
                  event('unit_effect', {cycle = GameCycle, target = slot, ident = ident,
                     owner = owner, field = field, before = last[field], after = value})
                  statChanges[#statChanges + 1] = {actor = slot, ident = ident,
                     field = field, before = last[field], after = value}
               end
            end
            if emitChanges and last and last.owner == owner and last.ident ~= ident then
               event('unit_effect', {cycle = GameCycle, target = slot, ident = ident,
                  owner = owner, field = 'Ident', before = last.ident, after = ident})
            elseif emitChanges and (not last or last.owner ~= owner) then
               event('unit_birth', {cycle = GameCycle, slot = slot, ident = ident, owner = owner,
                  x = variable(slot, 'PosX'), y = variable(slot, 'PosY'),
                  hp = current.HitPoints})
            end
            previousUnits[slot] = current
         end
      end
      return statChanges
   end
   observeUnits(false)
   local function retireTrial(key, trial)
      pendingActors[trial.command.actor] = nil
      local product = productKey(trial.command, config.scenario)
      if product then pendingProducts[product] = nil end
      pending[key] = nil
   end
   local function trialNoEffect(key, trial, reason, reject)
      event('command_no_effect', {key = trial.spec.key, cycle = GameCycle,
         attempt_cycle = trial.attempt_cycle, publication_cycle = trial.cycle,
         attempt_id = trial.attempt_id, demonstration_id = trial.demonstration_id,
         mode = config.mode, reason = reason})
      if reject then rejectedOffers[offerKey(trial.command)] = true end
      retireTrial(key, trial)
   end
   local observePending
   local function observe()
      observeCatalog()
      local statChanges = observeUnits(true)
      observeActors()
      -- A caster that was not yet fully charged at setup can still establish
      -- a controlled baseline later, provided the upgrade is still Allow=A.
      if config.scenario == 'technology' then
         for upgrade in pairs(config.spell_research or {}) do
            if config.mode == 'evaluate' then
               captureEvaluationProbes(upgrade)
            elseif not researchProbes[upgrade] and
               GetPlayerData(config.player, 'Allow', upgrade) == 'A' then
               researchProbes[upgrade] = researchProbe(upgrade)
            end
         end
      end
      for _, spec in ipairs(config.capabilities) do
         if spec.kind ~= 'actor_order' and spec.kind ~= 'owned_actor' then
            local current = snapshot(config.player, spec)
            if previous[spec.key] == nil then previous[spec.key] = current end
            local before = previous[spec.key]
            if changed(spec, before, current) then
               event('capability_effect', {key = spec.key, kind = spec.kind, before = before or 'nil',
                  after = current or 'nil', cycle = GameCycle, mode = config.mode, map = config.map})
               if spec.kind == 'research' then
                  if config.mode == 'evaluate' then
                     for _, probe in ipairs(evaluationProbes[spec.id] or {}) do
                        if reportResearchUnlock(spec.key, spec.id, probe, current) then break end
                     end
                  else
                     reportResearchUnlock(spec.key, spec.id, researchProbes[spec.id], current)
                  end
               end
               if spec.kind == 'research' and spec.stat_unit and spec.stat_field then
                  for _, change in ipairs(statChanges) do
                     if change.ident == spec.stat_unit and change.field == spec.stat_field and
                        change.after > change.before then
                        event('research_stat_effect', {key = spec.key, cycle = GameCycle,
                           actor = change.actor, field = change.field,
                           before = change.before, after = change.after})
                     end
                  end
               end
            end
            previous[spec.key] = current
         end
      end
      observePending()
   end
   local function unitTrial(trial)
      return trial.spec.kind == 'unit' or
         trial.spec.kind == 'autocast' and trial.spec.effect_kind == 'unit'
   end
   local function completedUnit(trial)
      local spawn = trial.unit_spawn
      if not spawn then return nil end
      local verb = trial.command.verb
      if verb == 'train' then return spawn end
      if verb == 'build-at' then
         -- A first hall is built under its temporary identity; its native
         -- spawn alone is not proof that the final hall transformation occurred.
         if trial.spec.id == trial.command.argument.type or
            AiUnitOnMap(spawn.unit) and GetUnitVariable(spawn.unit, 'Ident') == trial.spec.id and
            GetUnitVariable(spawn.unit, 'Active') then return spawn end
      elseif verb == 'cast-position' or verb == 'cast-unit' or verb == 'cast-auto' then
         local spell = trial.spell_execution
         if spell and spawn.cycle >= spell.cycle then return spawn end
      end
      return nil
   end
   observePending = function()
      for key, trial in pairs(pending) do
         local after
         if trial.road_x then
            after = roadAt(trial.road_x, trial.road_y)
         elseif trial.target_slot then
            after = targetValue(trial.spec, trial.target_slot)
         elseif trial.spec.kind == 'mode' then
            after = AiUnitOnMap(trial.command.actor) and
               (GetUnitVariable(trial.command.actor, 'Ident') == trial.spec.id and 1 or 0) or nil
         else
            after = snapshot(config.player, trial.spec)
         end
         local unitEvidence = unitTrial(trial) and completedUnit(trial)
         if after ~= nil and (unitEvidence or
            not unitTrial(trial) and changed(trial.spec, trial.before, after)) then
            event('command_effect', {key = trial.spec.key, cycle = GameCycle,
               attempt_cycle = trial.attempt_cycle, publication_cycle = trial.cycle,
               attempt_id = trial.attempt_id, demonstration_id = trial.demonstration_id,
               actor = trial.command.actor, target = trial.target_slot or -1,
               verb = trial.command.verb, argument = offerKey(trial.command),
               mode = config.mode, before = trial.before or 'nil', after = after or 'nil',
               evidence = unitEvidence and 'native-unit-ready' or 'changed-snapshot',
               unit = unitEvidence and unitEvidence.unit or -1})
            if trial.target_slot then
               event('target_effect', {key = key, cycle = GameCycle,
                  attempt_cycle = trial.attempt_cycle, publication_cycle = trial.cycle,
                  attempt_id = trial.attempt_id, demonstration_id = trial.demonstration_id,
                  actor = trial.command.actor, target = trial.target_slot,
                  verb = trial.command.verb, before = trial.before, after = after})
            end
            if trial.stat_actor and AiUnitOnMap(trial.stat_actor) then
               local statAfter = variable(trial.stat_actor, trial.spec.stat_field)
               if statAfter ~= trial.stat_before then
                  event('research_stat_effect', {key = key, cycle = GameCycle,
                     attempt_cycle = trial.attempt_cycle, publication_cycle = trial.cycle,
                     attempt_id = trial.attempt_id, demonstration_id = trial.demonstration_id,
                     actor = trial.stat_actor, field = trial.spec.stat_field,
                     before = trial.stat_before, after = statAfter})
               end
            end
            if trial.road_x then
               event('terrain_effect', {key = key, cycle = GameCycle,
                  attempt_cycle = trial.attempt_cycle, publication_cycle = trial.cycle,
                  attempt_id = trial.attempt_id, demonstration_id = trial.demonstration_id,
                  x = trial.road_x, y = trial.road_y, before = trial.before, after = after})
            end
            -- Rebalanced high summons transform their caster during the
            -- native spell; the publication-time identity remains authoritative.
            if config.magicSpell and trial.actor_ident == config.magicActor then
               local argument = trial.command.argument
               local spell = type(argument) == 'table' and argument.spell or argument
               local receipt = focusedReceipts[trial.command.actor]
               if spell == config.magicSpell and receipt and
                  receipt.cycle >= trial.cycle and receipt.spell == spell and
                  receipt.automatic == (config.magicPreference == 'auto') then
                  focusedCompleted = true
               end
            end
            retireTrial(key, trial)
         elseif trial.command.verb == 'build-at' and not trial.foundation and
            (trial.job_exited or trial.job_started and not activeBuildOrder(trial)) then
            trialNoEffect(key, trial, 'order-ended', false)
         elseif config.magicSpell and trial.command.verb == 'cast-auto' and
            GameCycle - trial.cycle >= 64 and
            (not AiUnitOnMap(trial.command.actor) or
               variable(trial.command.actor, 'CurrentAction') ~= 9) then
            -- CastAuto invokes the selector immediately, rather than toggling
            -- ongoing autocast. Permit a bounded later real-target retry.
            trialNoEffect(key, trial, 'auto-no-effect', false)
         elseif GameCycle - (trial.last_active_cycle or trial.cycle) >= config.effectTimeout then
            trialNoEffect(key, trial, 'effect-timeout', false)
         end
      end
   end
   local function pendingJobActive(trial)
      if trial.foundation and AiUnitOnMap(trial.foundation) and
         variable(trial.foundation, 'CurrentAction') == 13 then return true end
      local actor, verb = trial.command.actor, trial.command.verb
      if trial.job_exited or not AiUnitOnMap(actor) then return false end
      if verb == 'resource' or verb == 'resource-location' then
         return variable(actor, 'CurrentAction') == 20 and
            GetUnitVariable(actor, 'CurrentOrderResource') ==
               (verb == 'resource' and 1 or 2)
      end
      local action = jobAction[verb]
      if verb == 'cast-unit' or verb == 'cast-position' or
         verb == 'cast-self' or verb == 'cast-auto' then action = 9 end
      if action == nil or variable(actor, 'CurrentAction') ~= action then
         return false
      end
      local argument = trial.command.argument
      if type(argument) == 'table' then argument = argument.type or argument.spell end
      return type(argument) == 'string' and
         GetUnitVariable(actor, 'CurrentOrderArgument') == argument
   end
   local committedCancellations = {}
   if config.mode == 'collect' then
      War1gusAiTeacherProposal = function(playerIndex)
         if playerIndex ~= config.player then return nil end
         observePending()
         if config.scenario == 'cancellation' then
            return suggestPreparedCancellation(config, committedCancellations)
         end
         if config.scenario == 'control' then return focusedControl(config) end
         return suggest(config, pending)
      end
      War1gusAiTeacherEvent = function(kind, playerIndex, proposal, attemptCycle,
         attemptId, accepted, reason, demonstrationId)
         if playerIndex ~= config.player then return false end
         if kind == 'attempt' then
            event('teacher_attempt', {cycle = GameCycle, attempt_cycle = attemptCycle,
               attempt_id = attemptId, actor = proposal.actor, verb = proposal.verb,
               accepted = accepted, reason = reason, map = config.map})
            return true
         end
         if kind == 'wait' then
            observePending()
            local waiting = false
            for _, trial in pairs(pending) do
               if pendingJobActive(trial) then
                  waiting = true
                  event('teacher_wait', {cycle = GameCycle,
                     attempt_cycle = trial.attempt_cycle, publication_cycle = trial.cycle,
                     attempt_id = trial.attempt_id, demonstration_id = demonstrationId,
                     actor = trial.command.actor, accepted = true,
                     focused = config.magicSpell ~= nil or config.scenario == 'control'})
               end
            end
            return waiting
         end
         event('teacher_publication', {cycle = GameCycle, attempt_cycle = attemptCycle,
            attempt_id = attemptId, demonstration_id = demonstrationId or attemptId,
            actor = proposal.actor, verb = proposal.verb, accepted = accepted,
            reason = reason, map = config.map,
            focused = config.magicSpell ~= nil or config.scenario == 'control'})
         if not accepted then
            rejectedOffers[offerKey(proposal)] = true
            return false
         end
         -- A rejected proposal never supersedes an accepted attack. Other
         -- accepted orders do, even if no capability trial tracks them.
         attackAwaitingHit[proposal.actor] = nil
         if proposal.verb == 'attack' and type(proposal.argument) == 'number' and
            AiUnitOnMap(proposal.actor) and AiUnitOnMap(proposal.argument) then
            local target = proposal.argument
            attackAwaitingHit[proposal.actor] = {
               actor_ident = GetUnitVariable(proposal.actor, 'Ident'),
               actor_owner = variable(proposal.actor, 'Player'),
               target = target, target_ident = GetUnitVariable(target, 'Ident'),
               target_owner = variable(target, 'Player'), cycle = GameCycle}
         end
         if config.scenario == 'cancellation' then
            -- Publication can precede native execution by several cycles.
            -- Never submit the same cancellation twice while its first batch
            -- is in flight, even if the old native job is still visible.
            committedCancellations[proposal.actor] = true
         end
         if config.scenario == 'control' then config.controlCommitted = true end
         if proposal.verb == 'cast-unit' and type(proposal.argument) == 'table' and
            proposal.argument.spell == 'spell-hail' then
            hailOffered[proposal.actor] = true
         end
         if proposal.verb == 'follow' then followOffered[proposal.actor] = true end
         if config.magicSpell and proposal.verb ==
            (config.magicPreference == 'auto' and 'cast-auto' or
               (type(proposal.argument) == 'table' and
                proposal.argument.target and 'cast-unit' or 'cast-position')) and
            GetUnitVariable(proposal.actor, 'Ident') == config.magicActor and
            (type(proposal.argument) == 'table' and proposal.argument.spell or
               proposal.argument) == config.magicSpell then
            focusedOffers[proposal.actor] = focusedOffers[proposal.actor] or {}
            focusedOffers[proposal.actor][config.magicPreference] =
               (focusedOffers[proposal.actor][config.magicPreference] or 0) + 1
         end
         if config.magicSourceSpell and proposal.verb == 'cast-position' and
            type(proposal.argument) == 'table' and
            proposal.argument.spell == config.magicSourceSpell and
            GetUnitVariable(proposal.actor, 'Ident') == config.magicSourceActor then
            focusedOffers[proposal.actor] = focusedOffers[proposal.actor] or {}
            focusedOffers[proposal.actor].source = true
         end
         local matched = false
         for _, spec in ipairs(config.capabilities) do
            local arg = proposal.argument
            local target = type(arg) == 'table' and (arg.type or arg.spell) or arg
            if spec.kind ~= 'actor_order' and spec.kind ~= 'owned_actor' and
               spec.verb == proposal.verb and (spec.argument or spec.id) == target or
               spec.kind == 'resource' and (proposal.verb == 'resource' and spec.id == 'gold' or
               proposal.verb == 'resource-location' and spec.id == 'wood') then
               local isRoad = target == 'unit-road' and type(arg) == 'table'
               local statActor = spec.stat_unit and units(config.player, spec.stat_unit)[1]
               local targetSlot = type(arg) == 'table' and arg.target or nil
               local targetBefore = targetSlot and targetValue(spec, targetSlot)
               local modeBefore = spec.kind == 'mode' and
                  (GetUnitVariable(proposal.actor, 'Ident') == spec.id and 1 or 0) or nil
               -- Keep the public capability key unchanged even when multiple
               -- producers have independent trials for the same native birth.
               local key = config.scenario == 'match' and proposal.verb == 'train' and
                  proposal.actor or spec.key
               pending[key] = {spec = spec,
                  before = isRoad and roadAt(arg.x, arg.y) or targetBefore or modeBefore or
                     snapshot(config.player, spec),
                  target_slot = targetBefore and targetSlot or nil,
                  road_x = isRoad and arg.x or nil, road_y = isRoad and arg.y or nil,
                  stat_actor = statActor,
                  stat_before = statActor and variable(statActor, spec.stat_field) or nil,
                  command = proposal, actor_ident = GetUnitVariable(proposal.actor, 'Ident'),
                  cycle = GameCycle, attempt_cycle = attemptCycle, attempt_id = attemptId,
                  demonstration_id = demonstrationId}
               matched = true
            end
         end
         if matched then
            pendingActors[proposal.actor] = true
            local product = productKey(proposal, config.scenario)
            if product then pendingProducts[product] = true end
         end
         return true
      end
   else
      War1gusAiTeacherProposal = nil
      War1gusAiTeacherEvent = nil
   end
   local finished = false
   local function finish(outcome)
      if finished then return false end
      finished = true
      observe()
      if config.scenario == 'match' then
         for p = 0, 3 do
            local active, workers, military, buildings = 0, 0, 0, 0
            local race = GetPlayerData(p, 'RaceName')
            for _, slot in ipairs(units(p)) do
               local ident = GetUnitVariable(slot, 'Ident')
               if GetUnitVariable(slot, 'Active') and variable(slot, 'HitPoints') > 0
                  and variable(slot, 'CurrentAction') ~= 13 then
                  active = active + 1
                  if ident == (race == 'human' and 'unit-peasant' or 'unit-peon') then
                     workers = workers + 1
                  elseif GetUnitTypeData(ident, 'Building') then
                     buildings = buildings + 1
                  elseif GetUnitTypeData(ident, 'CanAttack') then
                     military = military + 1
                  end
               end
            end
            event('curriculum_match_end_stats', {cycle = GameCycle, player = p,
               race = race, active_units = active, workers = workers,
               military = military, buildings = buildings,
               gold = resource(p, 'gold'), wood = resource(p, 'wood'),
               trained_units = GetPlayerData(p, 'TrainedUnits'),
               completed_buildings = GetPlayerData(p, 'CompletedBuildings'),
               kills = GetPlayerData(p, 'TotalKills'),
               razings = GetPlayerData(p, 'TotalRazings'),
               enemy_asset_damage = GetPlayerData(p, 'TotalEnemyAssetDamage')})
         end
      end
      event('curriculum_catalog_end', {cycle = GameCycle, count = catalogCount,
         player = config.player, rebalanced_stats = preferences.RebalancedStats})
      event('curriculum_end', {cycle = GameCycle, mode = config.mode, map = config.map,
         outcome = outcome})
      if config.mode == 'evaluate' and config.scenario == 'match' or
         config.prefixCycles and config.prefixCycles > 0 then
         War1gusAiFinishPlayer(config.player, outcome)
      end
      StopGame(GameQuitToMenu)
      return false
   end
   ActionVictory = function() return finish('victory') end
   ActionDefeat = function() return finish('defeat') end
   if config.scenario == 'match' then
      assert(GetThisPlayer() == config.player, 'match local player differs from selected seat')
      -- Match the native policy/rollout's HasNonWallUnits rule exactly:
      -- surviving walls alone never postpone defeat.
      local function hasNonWallUnits()
         for _, slot in ipairs(units(config.player)) do
            if not GetUnitBoolFlag(slot, 'Wall') then return true end
         end
         return false
      end
      -- The stock single-player end triggers are not installed by generated
      -- maps; bind their native elimination rules to this selected seat.
      -- SMS SetDiplomacy only queues commands; native free-for-all diplomacy
      -- is applied after map loading. On the first live cycle, require all
      -- three distinct opponents before arming either elimination trigger.
      local hadOpponents = false
      AddTrigger(function() return not finished and GameCycle >= 1 end, function()
         local opponents = GetNumOpponents(config.player)
         local localPlayer = GetThisPlayer()
         if opponents ~= 3 or localPlayer ~= config.player then
            event('curriculum_match_precondition_failed', {cycle = GameCycle,
               player = config.player, local_player = localPlayer,
               opponents = opponents})
            error('native free-for-all did not activate all three match opponents')
         end
         hadOpponents = true
         event('curriculum_match_opponents_ready', {cycle = GameCycle,
            player = config.player, local_player = localPlayer,
            opponents = opponents})
         return false
      end)
      AddTrigger(function()
         return not finished and hadOpponents and not hasNonWallUnits()
      end, function() return finish('defeat') end)
      AddTrigger(function()
         return not finished and hadOpponents and GetNumOpponents(config.player) == 0
      end, function() return finish('victory') end)
   end
   ActionDraw = function() return finish('draw') end
   local lastGold, lastWood = resource(config.player, 'gold'), resource(config.player, 'wood')
   local lastMana, lastActions, lastHeld = {}, {}, {}
   for _, slot in ipairs(units(config.player)) do
      lastMana[slot] = variable(slot, 'Mana')
      lastActions[slot] = variable(slot, 'CurrentAction')
      if GetUnitVariable(slot, 'Ident') == config.worker then
         lastHeld[slot] = variable(slot, 'ResourcesHeld')
      end
   end
   AddTrigger(function() return not finished and GameCycle >= 1 end, function()
      local executions, droppedCount = AiDrainExecutionDiagnostics()
      diagnosticDrops = diagnosticDrops + droppedCount
      if droppedCount > 0 then
         event('execution_dropped', {cycle = GameCycle, count = droppedCount})
      end
      for _, execution in ipairs(executions) do
         if execution.kind == 'damage' then
            event('execution_damage', {cycle = execution.cycle, actor = execution.actor,
               target = execution.target, amount = execution.amount,
               x = execution.x, y = execution.y})
            local attack = attackAwaitingHit[execution.actor]
            if attack and execution.target == attack.target and
               (tonumber(execution.amount) or 0) > 0 and
               execution.cycle > attack.cycle and
               awaitingAttack(execution.actor) then
               attackAwaitingHit[execution.actor] = nil
            end
         elseif execution.kind == 'spell' then
            spellExecutions[execution.actor] = (spellExecutions[execution.actor] or 0) + 1
            event('execution_spell', {cycle = execution.cycle, actor = execution.actor,
               target = execution.target or -1, spell = execution.spell,
               x = execution.x or -1, y = execution.y or -1,
               automatic = execution.automatic})
            for _, trial in pairs(pending) do
               local verb = trial.command.verb
               local argument = trial.command.argument
               local spell = type(argument) == 'table' and argument.spell or argument
               if unitTrial(trial) and (verb == 'cast-position' or verb == 'cast-unit' or
                  verb == 'cast-auto') and execution.cycle > trial.cycle and
                  execution.actor == trial.command.actor and execution.spell == spell and
                  execution.automatic == (verb == 'cast-auto') then
                  trial.spell_execution = {cycle = execution.cycle}
               end
            end
            if config.magicSpell and execution.spell == config.magicSpell and
               focusedOffers[execution.actor] and
               (focusedOffers[execution.actor][config.magicPreference] or 0) > 0 then
               focusedReceipts[execution.actor] = {
                  spell = execution.spell, cycle = execution.cycle,
                  automatic = execution.automatic}
            end
         elseif execution.kind == 'spawn' then
            event('unit_spawn_effect', {cycle = execution.cycle, actor = execution.actor,
               unit = execution.unit, ident = execution.ident, owner = execution.owner,
               x = execution.x, y = execution.y})
            if execution.owner == config.player then observeCatalog() end
            for key, trial in pairs(pending) do
               local argument = trial.command.argument
               local ident = type(argument) == 'table' and argument.type or argument
               local verb = trial.command.verb
               local expectedOwner = trial.spec.kind == 'road' and 15 or config.player
               local matchedJob = execution.owner == expectedOwner and
                  execution.cycle > trial.cycle and execution.ident == ident and
                  (verb == 'train' and trial.job_started and
                     execution.actor == trial.command.actor or
                     verb == 'build-at' and trial.foundation == execution.unit)
               if matchedJob then
                  trial.last_active_cycle = GameCycle
                  event('job_exit', {cycle = execution.cycle,
                     attempt_cycle = trial.attempt_cycle, publication_cycle = trial.cycle,
                     attempt_id = trial.attempt_id, demonstration_id = trial.demonstration_id,
                     key = trial.spec.key, actor = trial.command.actor, verb = verb,
                     unit = execution.unit, stage = 'unit-ready'})
               end
               if unitTrial(trial) and execution.owner == config.player and
                  execution.cycle > trial.cycle then
                  if matchedJob and (verb == 'train' or verb == 'build-at') then
                     trial.unit_spawn = {cycle = execution.cycle, unit = execution.unit}
                  elseif (verb == 'cast-position' or verb == 'cast-unit' or verb == 'cast-auto') and
                     execution.actor == trial.command.actor and
                     execution.ident == (trial.spec.effect_id or trial.spec.id) then
                     -- Native summoning can precede the matching spell receipt
                     -- in this same drain; both remain latched on the trial.
                     trial.unit_spawn = {cycle = execution.cycle, unit = execution.unit}
                  end
               end
            end
         elseif execution.kind == 'construction-start' then
            event('construction_start_effect', {cycle = execution.cycle, actor = execution.actor,
               unit = execution.unit, ident = execution.ident, owner = execution.owner,
               x = execution.x, y = execution.y})
            for key, trial in pairs(pending) do
               local argument = trial.command.argument
               if trial.command.verb == 'build-at' and execution.cycle >= trial.cycle and
                  execution.actor == trial.command.actor and execution.ident == argument.type and
                  execution.x == argument.x and execution.y == argument.y then
                  trial.foundation = execution.unit
                  trial.last_active_cycle = GameCycle
                  event('job_entry', {cycle = execution.cycle,
                     attempt_cycle = trial.attempt_cycle, publication_cycle = trial.cycle,
                     attempt_id = trial.attempt_id, demonstration_id = trial.demonstration_id,
                     key = key, actor = trial.command.actor, verb = 'build-at',
                     unit = execution.unit, stage = 'foundation'})
               end
            end
         elseif execution.kind == 'construction-cancelled' or
            execution.kind == 'training-cancelled' or
            execution.kind == 'research-cancelled' then
            -- A native receipt, not an idle transition or accepted command,
            -- is the cancellation effect audited by the driver.
            event(execution.kind, execution)
         elseif execution.kind == 'deposit' then
            event('resource_deposit_effect', {cycle = execution.cycle, actor = execution.actor,
               player = execution.player, resource = execution.resource,
               amount = execution.amount})
         elseif execution.kind == 'build-failure' then
            event('execution_build_failure', execution)
            for key, trial in pairs(pending) do
               local offer, arg = trial.command, trial.command.argument
               if offer.verb == 'build-at' and execution.owner == config.player and
                  execution.cycle >= trial.cycle and execution.actor == offer.actor and
                  execution.ident == arg.type and execution.x == arg.x and
                  execution.y == arg.y then
                  local reason = execution.reason or 'unknown'
                  local rejectedSite = reason ~= 'resources' and reason ~= 'unit-limit' and
                     reason ~= 'allocation'
                  trialNoEffect(key, trial, 'build-failure:' .. reason, rejectedSite)
               end
            end
         end
      end
      for actor in pairs(attackAwaitingHit) do
         local attack = awaitingAttack(actor)
         if attack then
            if variable(actor, 'CurrentAction') == 6 then attack.active = true
            elseif attack.active then attackAwaitingHit[actor] = nil end
         end
      end
      local gold, wood = resource(config.player, 'gold'), resource(config.player, 'wood')
      if gold < lastGold or wood < lastWood then
         event('resource_spend', {cycle = GameCycle, gold_before = lastGold, gold_after = gold,
            wood_before = lastWood, wood_after = wood})
      end
      if gold > lastGold or wood > lastWood then
         event('resource_gain', {cycle = GameCycle, gold_before = lastGold, gold_after = gold,
            wood_before = lastWood, wood_after = wood})
      end
      lastGold, lastWood = gold, wood
      for _, trial in pairs(pending) do
         if trial.foundation and AiUnitOnMap(trial.foundation) and
            variable(trial.foundation, 'CurrentAction') == 13 then
            trial.last_active_cycle = GameCycle
         end
      end
      for _, slot in ipairs(units(config.player)) do
         local mana = variable(slot, 'Mana')
         if lastMana[slot] and mana < lastMana[slot] then
            event('mana_spend', {cycle = GameCycle, actor = slot,
               before = lastMana[slot], after = mana})
         end
         lastMana[slot] = mana
         local action = variable(slot, 'CurrentAction')
         if lastActions[slot] and action ~= lastActions[slot] then
            event('order_effect', {cycle = GameCycle, actor = slot,
               ident = GetUnitVariable(slot, 'Ident'),
               before_action = lastActions[slot], after_action = action})
         end
         lastActions[slot] = action
         for key, trial in pairs(pending) do
            local expected = jobAction[trial.command.verb]
            if expected and trial.command.actor == slot and
               GetUnitVariable(slot, 'Ident') == trial.actor_ident then
               if action == expected then
                  trial.last_active_cycle = GameCycle
                  if not trial.job_started then
                     trial.job_started = true
                     event('job_entry', {cycle = GameCycle,
                        attempt_cycle = trial.attempt_cycle, publication_cycle = trial.cycle,
                        attempt_id = trial.attempt_id, demonstration_id = trial.demonstration_id,
                        key = trial.spec.key, actor = slot, verb = trial.command.verb,
                        action = action, stage = 'actor-order'})
                  end
               elseif trial.job_started and not trial.job_exited then
                  trial.job_exited = true
                  event('job_exit', {cycle = GameCycle,
                     attempt_cycle = trial.attempt_cycle, publication_cycle = trial.cycle,
                     attempt_id = trial.attempt_id, demonstration_id = trial.demonstration_id,
                     key = trial.spec.key, actor = slot, verb = trial.command.verb,
                     action = action, stage = 'actor-order'})
               end
            end
         end
         if GetUnitVariable(slot, 'Ident') == config.worker then
            local held = variable(slot, 'ResourcesHeld')
            if lastHeld[slot] and held > lastHeld[slot] then
               event('cargo_loaded', {cycle = GameCycle, actor = slot,
                  before = lastHeld[slot], after = held,
                  resource_id = variable(slot, 'CurrentResource')})
            elseif lastHeld[slot] and held < lastHeld[slot] then
               event('cargo_unloaded', {cycle = GameCycle, actor = slot,
                  before = lastHeld[slot], after = held,
                  resource_id = variable(slot, 'CurrentResource')})
            end
            lastHeld[slot] = held
         end
      end
      return true
   end)
   AddTrigger(function() return GameCycle >= 1 end, function()
      SetGameSpeed(75)
      SetFastForwardCycle(deadline)
      return false
   end)
   AddTrigger(function() return not finished and GameCycle >= nextCycle end, function()
      observe()
      nextCycle = nextCycle + 128
      return true
   end)
   AddTrigger(function() return not finished and GameCycle >= deadline end, function()
      return finish('timeout')
   end)
end
