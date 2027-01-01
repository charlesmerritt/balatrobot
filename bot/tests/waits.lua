-- Runs pack's wait and the dispatcher outside Balatro, on the few parts of the game
-- that they read. test_lua_waits.py loads this with ROOT set and reads RESULT.

local events = {}
local said = {}

Event = function(event)
  return event
end
G = {
  STATES = { SMODS_BOOSTER_OPENED = 1, SHOP = 2 },
  TIMERS = { REAL = 0 },
  SETTINGS = {},
  GAME = { modifiers = {} },
  CONTROLLER = {},
  FUNCS = {},
  E_MANAGER = {
    queues = {},
    add_event = function(_, event)
      events[#events + 1] = event
    end,
  },
}
SMODS = {
  load_file = function(path)
    return loadfile(ROOT .. path)
  end,
}
socket = {
  gettime = function()
    return 0
  end,
}
package.loaded.socket = socket
local function quiet() end
sendDebugMessage, sendWarnMessage, sendErrorMessage = quiet, quiet, error
BB_ERROR_NAMES = { BAD_REQUEST = "BAD_REQUEST", NOT_ALLOWED = "NOT_ALLOWED", INVALID_STATE = "INVALID_STATE" }
BB_GAMESTATE = {
  get_gamestate = function()
    return { name = "done" }
  end,
}
BB_BOOSTER = assert(loadfile(ROOT .. "src/lua/utils/booster.lua"))()
local pack = assert(loadfile(ROOT .. "src/lua/endpoints/pack.lua"))()

local function update(seconds)
  G.TIMERS.REAL = G.TIMERS.REAL + seconds
  local due = events
  events = {}
  for _, event in ipairs(due) do
    if not event.func() then
      events[#events + 1] = event
    end
  end
end

local function close()
  G.pack_cards, G.STATE = nil, G.STATES.SHOP
end

---A pack just opened, with its cards or still without, and a request to skip it.
---@return fun(): string what the request got by now
local function skip(cards)
  events = {}
  G.STATE, G.STATE_COMPLETE = G.STATES.SMODS_BOOSTER_OPENED, true
  G.CONTROLLER.locks, G.E_MANAGER.queues.base = {}, {}
  SMODS.OPENED_BOOSTER = { config = { center = {} }, ability = { extra = 2 } }
  G.pack_cards = { cards = cards, config = {} }
  G.FUNCS.skip_booster = close
  local answer
  pack.execute({ skip = true }, function(response)
    answer = response.name
  end)
  return function()
    return answer or "waits"
  end
end

local function say(what, answer)
  said[#said + 1] = what .. ": " .. tostring(answer)
end

local answer = skip({ {}, {} })
update(0.02)
update(0.02)
say("open", answer())

answer = skip({ {}, {} })
G.CONTROLLER.locks.boss_reroll = true
update(0.02)
update(0.02)
say("boss reroll", answer())
G.CONTROLLER.locks.boss_reroll = nil
update(0.02)
update(0.02)
say("boss rerolled", answer())

answer = skip({})
close()
update(0.02)
say("closed", answer())

answer = skip({})
SMODS.OPENED_BOOSTER = {}
update(0.02)
say("next pack", answer())

answer = skip({})
update(3600)
say("after a pause", answer())
for _ = 1, 130 do
  update(0.083)
end
say("after 10 s", answer())

assert(loadfile(ROOT .. "src/lua/core/dispatcher.lua"))()
local sent, respond = 0, nil
local server = {
  client_socket = "first",
  send_response = function()
    sent = sent + 1
  end,
}
BB_DISPATCHER.Server = server
BB_DISPATCHER.endpoints = {
  slow = {
    schema = {},
    execute = function(_, send_response)
      respond = send_response
    end,
  },
}
for _, now in ipairs({ "first", "second" }) do
  server.client_socket, sent = "first", 0
  BB_DISPATCHER.dispatch({ method = "slow" })
  server.client_socket = now
  respond({})
  say("answers to the " .. now .. " client", sent)
end

RESULT = table.concat(said, "\n")
