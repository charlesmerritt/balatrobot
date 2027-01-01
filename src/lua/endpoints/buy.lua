-- src/lua/endpoints/buy.lua

-- ==========================================================================
-- Buy Endpoint Params
-- ==========================================================================

---@class Request.Endpoint.Buy.Params
---@field card integer? 0-based index of card to buy
---@field voucher integer? 0-based index of voucher to buy
---@field pack integer? 0-based index of pack to buy
---@field use boolean? Use the consumable at once instead of keeping it (with card)

-- ==========================================================================
-- Buy Endpoint
-- ==========================================================================

---@type Endpoint
return {

  name = "buy",

  description = "Buy a card from the shop",

  schema = {
    card = {
      type = "integer",
      required = false,
      description = "0-based index of card to buy",
    },
    voucher = {
      type = "integer",
      required = false,
      description = "0-based index of voucher to buy",
    },
    pack = {
      type = "integer",
      required = false,
      description = "0-based index of pack to buy",
    },
    use = {
      type = "boolean",
      required = false,
      description = "Use the consumable at once instead of keeping it (with card)",
    },
  },

  requires_state = { G.STATES.SHOP },

  ---@param args Request.Endpoint.Buy.Params
  ---@param send_response fun(response: Response.Endpoint)
  execute = function(args, send_response)
    sendDebugMessage("Init buy()", "BB.ENDPOINTS")
    local gamestate = BB_GAMESTATE.get_gamestate()
    local area
    local pos
    local set = 0
    if args.card then
      area = gamestate.shop
      pos = args.card + 1
      set = set + 1
    end
    if args.voucher then
      area = gamestate.vouchers
      pos = args.voucher + 1
      set = set + 1
    end
    if args.pack then
      area = gamestate.packs
      pos = args.pack + 1
      set = set + 1
    end

    -- Validate that only one of card, voucher, or pack is provided
    if not area then
      send_response({
        message = "Invalid arguments. You must provide one of: card, voucher, pack",
        name = BB_ERROR_NAMES.BAD_REQUEST,
      })
      return
    end

    -- Validate that only one of card, voucher, or pack is provided
    if set > 1 then
      send_response({
        message = "Invalid arguments. Cannot provide more than one of: card, voucher, or pack",
        name = BB_ERROR_NAMES.BAD_REQUEST,
      })
      return
    end

    -- Validate that the area has cards
    if #area.cards == 0 then
      local msg
      if args.card then
        msg = "No jokers/consumables/cards in the shop. Reroll to restock the shop"
      elseif args.voucher then
        msg = "No vouchers to redeem. Defeat boss blind to restock"
      elseif args.pack then
        msg = "No packs to open"
      end
      send_response({
        message = msg,
        name = BB_ERROR_NAMES.BAD_REQUEST,
      })
      return
    end

    -- Validate card index is in range
    if not area.cards[pos] then
      local msg
      if args.card then
        msg = "Card index out of range. Index: " .. args.card .. ", Available cards: " .. area.count
      elseif args.voucher then
        msg = "Voucher index out of range. Index: " .. args.voucher .. ", Available: " .. area.count
      else
        msg = "Pack index out of range. Index: " .. args.pack .. ", Available: " .. area.count
      end
      send_response({
        message = msg,
        name = BB_ERROR_NAMES.BAD_REQUEST,
      })
      return
    end

    -- Get the card
    local card = area.cards[pos]

    -- Check if the card can be afforded (accounting for Credit Card joker via bankrupt_at)
    local available_money = G.GAME.dollars - G.GAME.bankrupt_at
    if card.cost.buy > 0 and card.cost.buy > available_money then
      send_response({
        message = "Card is not affordable. Cost: " .. card.cost.buy .. ", Available money: " .. available_money,
        name = BB_ERROR_NAMES.BAD_REQUEST,
      })
      return
    end

    -- "Buy and use" needs no slot, but a consumable that can be used right now
    if args.use then
      local to_use = args.card and G.shop_jokers.cards[pos]
      if not (to_use and to_use.ability and to_use.ability.consumeable) then
        send_response({
          message = "Only a consumable can be bought with 'use'",
          name = BB_ERROR_NAMES.BAD_REQUEST,
        })
        return
      end
      -- check_use: Ankh with full joker slots would be paid for and lost
      if not to_use:can_use_consumeable() or to_use:check_use() then
        send_response({
          message = "Consumable '" .. to_use.ability.name .. "' cannot be used at this time",
          name = BB_ERROR_NAMES.NOT_ALLOWED,
        })
        return
      end
    end

    -- A Negative card brings its own slot, which is enough unless there are more cards than slots
    local shop_card = args.card and G.shop_jokers.cards[pos]
    local own_slot = shop_card and shop_card.edition and shop_card.edition.negative and 1 or 0

    -- Ensure there is space in joker area
    if not args.use and card.set == "JOKER" then
      if gamestate.jokers.count >= gamestate.jokers.limit + own_slot then
        send_response({
          message = "Cannot purchase joker card, joker slots are full. Current: "
            .. gamestate.jokers.count
            .. ", Limit: "
            .. gamestate.jokers.limit,
          name = BB_ERROR_NAMES.BAD_REQUEST,
        })
        return
      end
    end

    -- Ensure there is space in consumable area
    if not args.use and (card.set == "PLANET" or card.set == "SPECTRAL" or card.set == "TAROT") then
      if gamestate.consumables.count >= gamestate.consumables.limit + own_slot then
        send_response({
          message = "Cannot purchase consumable card, consumable slots are full. Current: "
            .. gamestate.consumables.count
            .. ", Limit: "
            .. gamestate.consumables.limit,
          name = BB_ERROR_NAMES.BAD_REQUEST,
        })
        return
      end
    end

    local initial_shop_count = 0
    local initial_dest_count = 0
    local initial_money = G.GAME.dollars

    if args.card then
      initial_shop_count = gamestate.shop.count
      initial_dest_count = gamestate.jokers.count
        + gamestate.consumables.count
        + (G.deck and G.deck.config and G.deck.config.card_count or 0)
    elseif args.voucher then
      initial_shop_count = gamestate.vouchers.count
      initial_dest_count = 0
      for _ in pairs(gamestate.used_vouchers) do
        initial_dest_count = initial_dest_count + 1
      end
    end

    -- Get the buy button from the card
    local btn
    if args.card then
      btn = G.shop_jokers.cards[pos].children.buy_button.definition
    elseif args.voucher then
      btn = G.shop_vouchers.cards[pos].children.buy_button.definition
    elseif args.pack then
      btn = G.shop_booster.cards[pos].children.buy_button.definition
    end
    if not btn then
      send_response({
        message = "No buy button found for card",
        name = BB_ERROR_NAMES.NOT_ALLOWED,
      })
      return
    end

    -- Log what we're buying
    local item_name = card.name or (card.ability and card.ability.name) or card.label or "Unknown"
    local item_type = args.voucher and "Voucher" or args.pack and "Booster" or card.set or "item"
    sendDebugMessage(string.format("Buying %s '%s' for $%d", item_type, item_name, card.cost.buy), "BB.ENDPOINTS")

    -- A pack is answered only once it is open with all of its cards (and its
    -- hand, for packs that deal one): see utils/booster.lua. Until the booster's
    -- UI builds a new area, G.pack_cards is the previous pack's.
    local live_pack = args.pack and G.shop_booster.cards[pos] or nil
    local old_pack_area = G.pack_cards
    local pack_opened = BB_BOOSTER.once_settled(function()
      return BB_BOOSTER.just_opened(live_pack, old_pack_area)
    end)

    -- Use appropriate function: use_card for vouchers, buy_from_shop for others
    if args.voucher or args.pack then
      G.FUNCS.use_card(btn)
    elseif args.use then
      -- the shop's "buy and use" button is told apart by its id
      G.FUNCS.buy_from_shop({ config = { id = "buy_and_use", ref_table = G.shop_jokers.cards[pos] } })
    else
      G.FUNCS.buy_from_shop(btn)
    end

    -- The game charges the card's cost when the purchase lands (nothing if it is
    -- 0 by then): compare money with the live card's cost, not the price read
    -- before buying.
    -- Cards only: opening a pack or redeeming a voucher does not charge the
    -- live card's cost the same way (packs hung waiting on it), and a Coupon
    -- has already applied by the time cash_out answers (cash_out.lua).
    local live_card = args.card and G.shop_jokers.cards[pos] or nil
    local charged_at -- the cost when the card left the shop, the event that charged it
    local function charged()
      if charged_at then
        return charged_at
      end
      local cost = (live_card and type(live_card.cost) == "number") and live_card.cost or card.cost.buy
      if live_card and live_card.area ~= G.shop_jokers then
        charged_at = cost
      end
      return cost
    end

    -- Wait for buy completion with comprehensive verification
    local started, stall_logged = G.TIMERS.REAL, false
    G.E_MANAGER:add_event(Event({
      trigger = "condition",
      blocking = false,
      func = function()
        local done = false

        if args.use then
          -- What it did to money, slots or the shop depends on the card: wait until it is out of the
          -- shop and the game has finished using it
          local bought = live_card and live_card.area ~= G.shop_jokers
          local used = not G.CONTROLLER.locks.use and not (G.GAME.STOP_USE and G.GAME.STOP_USE > 0)
          done = bought and used and G.STATE == G.STATES.SHOP and G.STATE_COMPLETE
        elseif args.card then
          local shop_count = (G.shop_jokers and G.shop_jokers.config and G.shop_jokers.config.card_count or 0)
          local dest_count = (G.jokers and G.jokers.config and G.jokers.config.card_count or 0)
            + (G.consumeables and G.consumeables.config and G.consumeables.config.card_count or 0)
            + (G.deck and G.deck.config and G.deck.config.card_count or 0)
          local shop_decreased = (shop_count == initial_shop_count - 1)
          local dest_increased = (dest_count == initial_dest_count + 1)
          local money_deducted = (G.GAME.dollars == initial_money - charged())
          if shop_decreased and dest_increased and money_deducted and G.STATE == G.STATES.SHOP then
            done = true
          elseif not stall_logged and G.TIMERS.REAL - started > 3 then
            stall_logged = true
            sendWarnMessage(
              string.format(
                "buy() waiting: shop %d (was %d), dest %d (was %d: jokers %d, consumables %d, deck %d), dollars %s (was %s, cost %s), state %s",
                shop_count,
                initial_shop_count,
                dest_count,
                initial_dest_count,
                G.jokers and G.jokers.config.card_count or -1,
                G.consumeables and G.consumeables.config.card_count or -1,
                G.deck and G.deck.config.card_count or -1,
                tostring(G.GAME.dollars),
                tostring(initial_money),
                tostring(charged()),
                tostring(G.STATE)
              ),
              "BB.ENDPOINTS"
            )
          end
        elseif args.voucher then
          local shop_count = (G.shop_vouchers and G.shop_vouchers.config and G.shop_vouchers.config.card_count or 0)
          local dest_count = 0
          if G.GAME.used_vouchers then
            for _ in pairs(G.GAME.used_vouchers) do
              dest_count = dest_count + 1
            end
          end
          local shop_decreased = (shop_count == initial_shop_count - 1)
          local dest_increased = (dest_count == initial_dest_count + 1)
          local money_deducted = (G.GAME.dollars == initial_money - charged())

          if shop_decreased and dest_increased and money_deducted and G.STATE == G.STATES.SHOP then
            done = true
          end
        elseif args.pack then
          local money_deducted = (G.GAME.dollars == initial_money - charged())
          done = money_deducted and pack_opened()
        end

        if done then
          sendDebugMessage("Return buy()", "BB.ENDPOINTS")
          send_response(BB_GAMESTATE.get_gamestate())
          return true
        end

        return false
      end,
    }))
  end,
}
