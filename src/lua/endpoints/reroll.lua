-- src/lua/endpoints/reroll.lua

-- ==========================================================================
-- Reroll Endpoint Params
-- ==========================================================================

---@class Request.Endpoint.Reroll.Params

-- ==========================================================================
-- Boss Reroll (Director's Cut, Retcon)
-- ==========================================================================

local BOSS_REROLL_COST = 10

---Reroll this ante's boss, on the terms of the button at blind selection.
---@param send_response fun(response: Response.Endpoint)
local function reroll_boss(send_response)
  local vouchers = G.GAME.used_vouchers
  local allowed = vouchers["v_retcon"] or (vouchers["v_directors_cut"] and not G.GAME.round_resets.boss_rerolled)
  if not allowed then
    send_response({
      message = "The boss can't be rerolled: it takes Retcon, or Director's Cut once an ante",
      name = BB_ERROR_NAMES.NOT_ALLOWED,
    })
    return
  end

  local available_money = G.GAME.dollars - G.GAME.bankrupt_at
  if available_money < BOSS_REROLL_COST then
    send_response({
      message = "Not enough dollars to reroll the boss. Available: "
        .. available_money
        .. ", Required: "
        .. BOSS_REROLL_COST,
      name = BB_ERROR_NAMES.NOT_ALLOWED,
    })
    return
  end

  local expected_money = G.GAME.dollars - BOSS_REROLL_COST
  sendDebugMessage(string.format("Rerolling boss (money=$%d)", G.GAME.dollars), "BB.ENDPOINTS")
  G.FUNCS.reroll_boss({ config = {} })

  -- The new boss is picked in a delayed event, which releases the lock when it is done
  G.E_MANAGER:add_event(Event({
    trigger = "condition",
    blocking = false,
    func = function()
      local done = G.STATE == G.STATES.BLIND_SELECT
        and G.STATE_COMPLETE
        and not G.CONTROLLER.locks.boss_reroll
        and G.GAME.round_resets.boss_rerolled
        and G.GAME.dollars == expected_money
      if done then
        sendDebugMessage(string.format("Return reroll() boss money=$%d", G.GAME.dollars), "BB.ENDPOINTS")
        send_response(BB_GAMESTATE.get_gamestate())
      end
      return done
    end,
  }))
end

-- ==========================================================================
-- Reroll Endpoint
-- ==========================================================================

---@type Endpoint
return {

  name = "reroll",

  description = "Reroll the shop's cards, or the boss blind at blind selection",

  schema = {},

  requires_state = { G.STATES.SHOP, G.STATES.BLIND_SELECT },

  ---@param _ Request.Endpoint.Reroll.Params
  ---@param send_response fun(response: Response.Endpoint)
  execute = function(_, send_response)
    if G.STATE == G.STATES.BLIND_SELECT then
      reroll_boss(send_response)
      return
    end

    -- Check affordability (accounting for Credit Card joker via bankrupt_at)
    local reroll_cost = G.GAME.current_round and G.GAME.current_round.reroll_cost or 0
    local available_money = G.GAME.dollars - G.GAME.bankrupt_at

    if reroll_cost > 0 and available_money < reroll_cost then
      send_response({
        message = "Not enough dollars to reroll. Available: " .. available_money .. ", Required: " .. reroll_cost,
        name = BB_ERROR_NAMES.NOT_ALLOWED,
      })
      return
    end

    -- Log reroll with cost and money
    sendDebugMessage(string.format("Rerolling shop (cost=$%d, money=$%d)", reroll_cost, G.GAME.dollars), "BB.ENDPOINTS")
    G.FUNCS.reroll_shop(nil)

    -- Wait for shop state to confirm reroll completed
    G.E_MANAGER:add_event(Event({
      trigger = "condition",
      blocking = false,
      func = function()
        local done = G.STATE == G.STATES.SHOP
        if done then
          sendDebugMessage(string.format("Return reroll() money=$%d", G.GAME.dollars), "BB.ENDPOINTS")
          send_response(BB_GAMESTATE.get_gamestate())
        end
        return done
      end,
    }))
  end,
}
