-- src/lua/utils/booster.lua
--
-- Readiness of an opened booster pack, shared by the endpoints that open one
-- (buy, skip through a pack tag) and the one that acts on it (pack).
--
-- Opening a booster replaces G.pack_cards with a new, empty area, then creates
-- all of the pack's cards in one event ~1.3 s later. A `pack` call that ends
-- the booster before that event runs crashes the game (card.lua: booster_obj
-- is nil), so nothing may answer or act on an opened pack before its cards
-- exist.
--
-- The cards and the state are not all: the game sets STATE_COMPLETE before it
-- deals the hand, other effects of the opening (Hallucination) run beside it,
-- and a tag can open the next pack as one closes. All of them are events, so
-- what is ready is answered once the game has run them (`once_settled`).

local M = {}

---Number of cards a booster creates when opened.
---@param booster table? the booster Card
---@return integer
function M.size(booster)
  local center = booster and booster.config and booster.config.center
  local extra = booster and booster.ability and booster.ability.extra or (center and center.extra) or 1
  return math.max(1, extra + (G.GAME.modifiers.booster_size_mod or 0))
end

---Whether opening this booster deals a hand: a property of the booster
---(SMODS.Booster.draw_hand: Arcana and Spectral packs), not of the cards in it
---(a Celestial Pack can hold Black Hole, whose set is Spectral).
---@param booster table? the booster Card
---@return boolean
function M.draws_hand(booster)
  local center = booster and booster.config and booster.config.center
  return center ~= nil and center.draw_hand == true
end

---Whether the hand a booster deals is in place. A deck smaller than the hand
---size deals every card it has, which can be none.
---@return boolean
function M.hand_dealt()
  if not (G.hand and not G.hand.REMOVED and G.hand.cards and G.hand.T and G.hand.T.x) then
    return false
  end
  local n = #G.hand.cards
  local limit = G.hand.config and G.hand.config.card_limit or 8
  local deck_left = G.deck and G.deck.cards and #G.deck.cards or 0
  if n < limit and deck_left > 0 then
    return false
  end
  if n == 0 then
    return true
  end
  local first = G.hand.cards[1]
  return first ~= nil and first.T ~= nil and first.T.x ~= nil
end

---An opened booster whose cards have been created (it may have had picks
---since, so it can hold fewer than its size).
---@return boolean
function M.populated()
  return SMODS.OPENED_BOOSTER ~= nil
    and G.STATE == G.STATES.SMODS_BOOSTER_OPENED
    and G.STATE_COMPLETE
    and G.pack_cards ~= nil
    and not G.pack_cards.REMOVED
    and #G.pack_cards.cards > 0
end

---Whether a tag is being applied: each holds a lock under its number, and a Boss
---Tag's reroll one of its own.
---@return boolean
function M.tag_applying()
  for key, held in pairs(G.CONTROLLER.locks) do
    if type(key) == "number" and held then
      return true
    end
  end
  return G.CONTROLLER.locks.boss_reroll and true or false
end

---Whether the game has run what it began: no event is left that others wait
---for, and no tag is being applied.
---@return boolean
function M.settled()
  for _, event in ipairs(G.E_MANAGER.queues.base) do
    if event.blocking and not event.complete then
      return false
    end
  end
  return not M.tag_applying()
end

---A clock for an event that reads it on every update, and that leaves pauses
---out. An event from before a pause doesn't run in it, so its next reading comes
---after the whole pause: no reading adds more than a long update does. So a
---pause adds up to 0.1 s, and updates skipped behind a blocking event are
---counted short: good enough for a limit on a wait, not for timing.
---@return fun(): number seconds of G.TIMERS.REAL since this call
function M.stopwatch()
  local last, total = G.TIMERS.REAL, 0
  return function()
    if not G.SETTINGS.paused then
      total = total + math.min(G.TIMERS.REAL - last, 0.1)
    end
    last = G.TIMERS.REAL
    return total
  end
end

---A check that holds once `ready` does and the game has settled. Should it
---never settle, `ready` is enough when it has held for 10 s. There is no limit
---on `ready` itself, as in every endpoint: the client's timeout is the limit.
---@param ready fun(): boolean
---@return fun(): boolean
function M.once_settled(ready)
  local elapsed = nil
  return function()
    if not ready() then
      elapsed = nil
      return false
    end
    elapsed = elapsed or M.stopwatch()
    return elapsed() >= 10 or M.settled()
  end
end

---An opened booster whose cards are there and whose hand, if it deals one, has
---been dealt for certain. Immolate may have destroyed some or all of that hand
---since, which shows if this API opened the booster or a card was picked.
---@return boolean
function M.ready()
  if not M.populated() then
    return false
  end
  local opened = SMODS.OPENED_BOOSTER
  return not M.draws_hand(opened) or opened.bb_dealt or #G.pack_cards.cards < M.size(opened) or M.hand_dealt()
end

---A booster just opened, with all of its cards and, if it deals one, its hand.
---Remembered on the booster (bb_dealt): Immolate can destroy that hand later.
---@param booster table? the booster Card expected to be open (nil: any)
---@param old_area table? G.pack_cards from before it was opened
---@return boolean
function M.just_opened(booster, old_area)
  local opened = SMODS.OPENED_BOOSTER
  if not M.populated() then
    return false
  end
  if (booster ~= nil and opened ~= booster) or (old_area ~= nil and G.pack_cards == old_area) then
    return false
  end
  if #G.pack_cards.cards < M.size(opened) then
    return false
  end
  if M.draws_hand(opened) and not M.hand_dealt() then
    return false
  end
  opened.bb_dealt = true
  return true
end

return M
