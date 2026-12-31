-- src/lua/utils/runtime.lua
--
-- Patches to the running game for bots, loaded by balatrobot.lua after the
-- server and its love.update hook are in place.
--   * Seed entropy: unseeded runs mix OS entropy into the seed (always on).
--   * BALATROBOT_QUIET_DT=1 and BALATROBOT_IDLE_SLEEP=<s>: speed for headless
--     bot instances (bot/src/balatro_rl/pool.py sets them).

-- Unseeded runs need entropy. Vanilla
-- generate_starting_seed() derives the seed from the cursor position and
-- cursor_hover.time (= G.TIMERS.TOTAL, reset to 12 by every main menu); in
-- headless fast mode the cursor never moves and dt is fixed, so instances
-- replay a few dozen seeds. Mix OS entropy into cursor_hover.time for the
-- duration of the original call (same random_string path, same legendary
-- check), restoring what a human's mouse jitter provides. The bot never
-- passes or reads the seed.
local function bb_entropy()
  local f = io.open("/dev/urandom", "rb")
  if f then
    local s = f:read(6)
    f:close()
    if s and #s == 6 then
      local v = 0
      for i = 1, 6 do
        v = v * 256 + s:byte(i)
      end
      return v / 281474976710656 * 1000003
    end
  end
  local port = tonumber(os.getenv("BALATROBOT_PORT") or "0") or 0
  return (love.timer.getTime() * 7919.123 + os.time() * 1.618 + port * 3.14159) % 1000003
end
if generate_starting_seed and not BB_SEED_ENTROPY_PATCHED then
  BB_SEED_ENTROPY_PATCHED = true
  local bb_orig_generate_starting_seed = generate_starting_seed
  generate_starting_seed = function(...)
    local ch = G and G.CONTROLLER and G.CONTROLLER.cursor_hover
    if not ch then
      return bb_orig_generate_starting_seed(...)
    end
    local t = ch.time
    ch.time = (t or 0) + bb_entropy()
    local ok, res = pcall(bb_orig_generate_starting_seed, ...)
    ch.time = t
    if not ok then
      error(res)
    end
    return res
  end
  sendInfoMessage("generate_starting_seed patched with OS entropy", "BB.BALATROBOT")
else
  sendWarnMessage("generate_starting_seed not patched (missing?)", "BB.BALATROBOT")
end

-- Speed, env-gated (bot/HANDOFF.md gotcha 17).
-- BALATROBOT_QUIET_DT=1: drop the per-frame "LONG DT" print (headless dt is
-- 4.99/60 > 0.05, so game.lua prints it every frame into game.log and the
-- lovely log). BALATROBOT_IDLE_SLEEP=<s>: while no client is connected, no
-- response was sent in the last 50 ms and no event is queued, block up to <s>
-- seconds in socket.select on the listening socket (wakes at once on a new
-- connection) instead of spinning idle frames at 100% CPU.
if os.getenv("BALATROBOT_QUIET_DT") == "1" then
  local bb_print = print
  print = function(first, ...)
    if type(first) == "string" and first:sub(1, 7) == "LONG DT" then
      return
    end
    return bb_print(first, ...)
  end
  sendInfoMessage("LONG DT print suppressed", "BB.BALATROBOT")
end
local bb_idle = tonumber(os.getenv("BALATROBOT_IDLE_SLEEP") or "")
if bb_idle and bb_idle > 0 then
  local bb_socket = require("socket")
  BB_IDLE_DEBUG = os.getenv("BALATROBOT_IDLE_DEBUG") == "1"
  local bb_last_active = 0
  local bb_send_response = BB_SERVER.send_response
  BB_SERVER.send_response = function(...)
    bb_last_active = love.timer.getTime()
    return bb_send_response(...)
  end
  local bb_inner_update = love.update
  love.update = function(dt) ---@diagnostic disable-line: duplicate-set-field
    bb_inner_update(dt)
    local now = love.timer.getTime()
    if BB_SERVER.client_socket then
      bb_last_active = now
      return
    end
    if now - bb_last_active < 0.05 then
      return
    end
    local q = G and G.E_MANAGER and G.E_MANAGER.queues
    if q then
      for qname, queue in pairs(q) do
        for i = 1, #queue do
          local ev = queue[i]
          -- the permanent background-spin event (game.lua start_run, purely
          -- cosmetic, never completes) does not count as activity
          if ev.bb_bg == nil then
            local info = ev.func and debug.getinfo(ev.func, "S")
            ev.bb_bg = (
              info
              and info.linedefined == 2377
              and info.short_src:sub(-8) == "game.lua"
              and ev.blocking == false
              and ev.blockable == false
            ) or false
          end
          if not ev.bb_bg then
            if BB_IDLE_DEBUG and now - (BB_IDLE_DEBUG_T or 0) > 1 then
              BB_IDLE_DEBUG_T = now
              local inf = ev.func and debug.getinfo(ev.func, "S")
              print(
                "BBIDLE busy queue "
                  .. qname
                  .. " n="
                  .. #queue
                  .. " state="
                  .. tostring(G.STATE)
                  .. " src="
                  .. (inf and (inf.short_src .. ":" .. inf.linedefined) or "?")
              )
            end
            return
          end
        end
      end
    end
    if BB_SERVER.server_socket then
      bb_socket.select({ BB_SERVER.server_socket }, nil, bb_idle)
    else
      love.timer.sleep(bb_idle)
    end
  end
  sendInfoMessage("idle sleep enabled: " .. bb_idle .. " s", "BB.BALATROBOT")
end

sendInfoMessage("BalatroBot loaded - version " .. SMODS.current_mod.version, "BB.BALATROBOT")
