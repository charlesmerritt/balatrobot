-- src/lua/endpoints/skip.lua

-- ==========================================================================
-- Skip Endpoint Params
-- ==========================================================================

---@class Request.Endpoint.Skip.Params

-- ==========================================================================
-- Skip Endpoint
-- ==========================================================================

---@type Endpoint
return {

  name = "skip",

  description = "Skip the current blind (Small or Big only, not Boss)",

  schema = {},

  requires_state = { G.STATES.BLIND_SELECT },

  ---@param _ Request.Endpoint.Skip.Params
  ---@param send_response fun(response: Response.Endpoint)
  execute = function(_, send_response)
    sendDebugMessage("Init skip()", "BB.ENDPOINTS")

    -- Get the current blind on deck (similar to select endpoint)
    local current_blind = G.GAME.blind_on_deck
    assert(current_blind ~= nil, "skip() called with no blind on deck")
    local current_blind_key = string.lower(current_blind)
    local blind = BB_GAMESTATE.get_blinds_info()[current_blind_key]
    assert(blind ~= nil, "skip() blind not found: " .. current_blind)

    if blind.type == "BOSS" then
      sendDebugMessage("skip() cannot skip Boss blind: " .. current_blind, "BB.ENDPOINTS")
      send_response({
        message = "Cannot skip Boss blind",
        name = BB_ERROR_NAMES.NOT_ALLOWED,
      })
      return
    end

    -- Get the skip button from the tag element
    local blind_pane = G.blind_select_opts[current_blind_key]
    assert(blind_pane ~= nil, "skip() blind pane not found: " .. current_blind)
    local tag_element = blind_pane:get_UIE_by_ID("tag_" .. current_blind)
    assert(tag_element ~= nil, "skip() tag element not found: " .. current_blind)
    local skip_button = tag_element.children[2]
    assert(skip_button ~= nil, "skip() skip button not found: " .. current_blind)

    -- Execute blind skip
    G.FUNCS.skip_blind(skip_button)

    -- skip_blind marks the blind skipped at once but applies the new tag in an
    -- event. A pack tag (Charm, Meteor, Buffoon, Ethereal, Standard) then takes
    -- a controller lock keyed by its ID and opens a free booster. Answer only
    -- after that event (the marker below runs after it), with no tag lock held,
    -- and, if a booster opened, once its cards exist: a call that ends the
    -- booster before then crashes the game (see utils/booster.lua).
    local tags_applied = false
    G.E_MANAGER:add_event(Event({
      func = function()
        tags_applied = true
        return true
      end,
    }))

    local function tag_lock_held()
      for k, v in pairs(G.CONTROLLER.locks) do
        if type(k) == "number" and v then
          return true
        end
      end
      return false
    end

    -- Not blocking: the events that open a tag's booster are queued after this one.
    G.E_MANAGER:add_event(Event({
      trigger = "condition",
      blocking = false,
      func = function()
        -- skip_blind itself holds a lock for 2.5 s of game time, in which the game takes no
        -- consumable: a `use` sent before it ends would be refused.
        if not tags_applied or tag_lock_held() or G.CONTROLLER.locks.skip_blind then
          return false
        end
        local done
        if G.STATE == G.STATES.SMODS_BOOSTER_OPENED then
          done = BB_BOOSTER.just_opened(nil, nil)
        else
          local blinds = BB_GAMESTATE.get_blinds_info()
          done = G.STATE == G.STATES.BLIND_SELECT
            and G.STATE_COMPLETE
            and G.GAME.blind_on_deck ~= nil
            and G.blind_select_opts ~= nil
            and blinds[current_blind_key].status == "SKIPPED"
        end
        if done then
          sendDebugMessage("Return skip()", "BB.ENDPOINTS")
          send_response(BB_GAMESTATE.get_gamestate())
        end
        return done
      end,
    }))
  end,
}
