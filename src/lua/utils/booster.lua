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
