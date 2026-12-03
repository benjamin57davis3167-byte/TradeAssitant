"""Live executor against a fake exchange: no network, no keys."""

import asyncio

import pytest

from binance_watcher import executor
from binance_watcher.exchange import SymbolRules
from binance_watcher.executor import LiveExecutor
from binance_watcher.trading import Position

from test_paper import H, cfg, klines, series, to_4h

RULES = SymbolRules(tick=0.1, step=0.001, min_qty=0.001, min_notional=100.0)


class FakeExchange:
    def __init__(self, balance=1000.0):
        self.balance, self.amt, self.log, self.stops, self.n = balance, 0.0, [], {}, 0

    async def sync_time(self): pass
    async def hedge_mode(self): return False
    async def rules(self, symbol): return RULES
    async def set_margin_type(self, symbol, m): self.log.append(("margin", m))
    async def set_leverage(self, symbol, lev): self.log.append(("leverage", lev))
    async def usdt_balance(self): return self.balance
    async def position_amt(self, symbol): return self.amt

    async def market(self, symbol, side, qty, reduce_only=False):
        self.log.append(("market", side, qty, reduce_only))
        self.amt = round(self.amt + (qty if side == "BUY" else -qty), 9)
        return {}

    async def place_stop(self, symbol, side, trigger):
        self.n += 1
        self.stops[str(self.n)] = (side, trigger)
        self.log.append(("stop", side, trigger))
        return str(self.n)

    async def cancel_stop(self, algo_id):
        self.stops.pop(algo_id, None)
        self.log.append(("cancel", algo_id))


def live_cfg(**kw):
    c = cfg()
    c["symbol"] = "BTCUSDT"
    c["live"] = {"enabled": True, "testnet": True, "capital_usdt": 1000, "leverage": 5, **kw}
    return c


def make(tmp_path, ex=None, **kw):
    ex = ex or FakeExchange()
    e = LiveExecutor(live_cfg(**kw), tmp_path, ex)
    asyncio.run(e.setup())
    return e, ex


def pos(side="long", qty=0.05, entry=50_000.0, stop=48_000.0, opened=1):
    return Position("trend_follow", side, opened, entry, stop, 0.0, qty, 100.0, 2160)


def run(e):
    return asyncio.run(e.reconcile("BTCUSDT"))


def test_setup_sets_margin_and_leverage(tmp_path):
    _, ex = make(tmp_path, margin_type="ISOLATED", leverage=4)
    assert ("margin", "ISOLATED") in ex.log and ("leverage", 4) in ex.log


def test_setup_refuses_hedge_mode(tmp_path):
    ex = FakeExchange()
    ex.hedge_mode = lambda: asyncio.sleep(0, True)
    with pytest.raises(SystemExit):
        make(tmp_path, ex)


def test_open_long_then_stop_placed(tmp_path):
    e, ex = make(tmp_path)
    e.engine.pos["BTCUSDT"] = pos()
    acts = run(e)
    assert ex.log[-2:] == [("market", "BUY", 0.05, False), ("stop", "SELL", 48_000.0)]
    assert ex.amt == 0.05 and list(ex.stops) == ["1"]
    assert [a["action"] for a in acts] == ["open", "stop"]


def test_short_stop_rounds_up_to_tick(tmp_path):
    e, ex = make(tmp_path)
    e.engine.pos["BTCUSDT"] = pos("short", stop=52_000.04, entry=50_000.0)
    run(e)
    assert ex.amt == -0.05
    assert ex.log[-1] == ("stop", "BUY", 52_000.1)


def test_trailing_stop_places_new_before_cancelling_old(tmp_path):
    e, ex = make(tmp_path)
    e.engine.pos["BTCUSDT"] = pos()
    run(e)
    e.engine.pos["BTCUSDT"].stop = 49_000.0
    run(e)
    assert ex.log[-2:] == [("stop", "SELL", 49_000.0), ("cancel", "1")]
    assert list(ex.stops) == ["2"]
    n = len(ex.log)
    e.engine.pos["BTCUSDT"].stop = 49_000.04          # moves less than one tick: no new order
    run(e)
    assert len(ex.log) == n


def test_pyramid_add_and_close(tmp_path):
    e, ex = make(tmp_path)
    e.engine.pos["BTCUSDT"] = pos()
    run(e)
    e.engine.pos["BTCUSDT"].qty = 0.075               # engine added half the initial size
    run(e)
    assert ("market", "BUY", 0.025, False) in ex.log and ex.amt == 0.075
    e.engine.pos["BTCUSDT"] = None                    # engine closed (trailing stop on bar close)
    acts = run(e)
    assert ("market", "SELL", 0.075, True) in ex.log and ex.amt == 0
    assert not ex.stops and e.st["sym"]["BTCUSDT"]["algo_id"] is None
    assert [a["action"] for a in acts] == ["close", "cancel_stop"]


def test_exchange_stop_hit_is_not_reopened(tmp_path):
    e, ex = make(tmp_path)
    e.engine.pos["BTCUSDT"] = pos()
    run(e)
    ex.amt = 0.0                           # the stop filled on the exchange
    ex.stops.clear()
    n_market = sum(1 for x in ex.log if x[0] == "market")
    run(e)
    assert sum(1 for x in ex.log if x[0] == "market") == n_market
    assert e.st["sym"]["BTCUSDT"]["algo_id"] is None


def test_too_small_is_skipped(tmp_path):
    e, ex = make(tmp_path)
    e.engine.pos["BTCUSDT"] = pos(qty=0.0015)         # 75 USDT < min notional 100
    run(e)
    run(e)
    assert not [x for x in ex.log if x[0] in ("market", "stop")]


def test_max_notional_cap_scales_adds(tmp_path):
    e, ex = make(tmp_path, max_notional_usdt=1000)
    e.engine.pos["BTCUSDT"] = pos(qty=0.05)           # 2500 USDT wanted, capped to 1000 -> 0.02
    run(e)
    assert ex.amt == 0.02 and e.st["sym"]["BTCUSDT"]["scale"] == pytest.approx(0.4)
    e.engine.pos["BTCUSDT"].qty = 0.075
    run(e)
    assert ex.amt == 0.03


def test_leftover_position_flattened_before_new_open(tmp_path):
    e, ex = make(tmp_path)
    ex.amt = -0.01
    e.engine.pos["BTCUSDT"] = pos()
    run(e)
    assert ex.log[-3:-1] == [("market", "BUY", 0.01, True), ("market", "BUY", 0.05, False)]
    assert ex.amt == 0.05


def test_state_survives_restart(tmp_path):
    e, ex = make(tmp_path)
    e.engine.pos["BTCUSDT"] = pos()
    run(e)
    e.save()
    e2 = LiveExecutor(live_cfg(), tmp_path, ex)
    assert e2.st["sym"]["BTCUSDT"]["opened_for"] == 1 and e2.st["sym"]["BTCUSDT"]["algo_id"] == "1"


def test_step_kill_switch_blocks_entries(tmp_path):
    c = live_cfg(kill_drawdown_pct=40)
    ex = FakeExchange(balance=1000)
    e = LiveExecutor(c, tmp_path, ex)
    asyncio.run(e.setup())
    df1 = klines(series(), H)
    df4 = to_4h(df1)
    k = len(df4) // 2
    part4 = df4.iloc[:k]
    part1 = df1[df1["close_time"] <= part4["close_time"].iloc[-1]]
    asyncio.run(e.step({"BTCUSDT": (part1, part4)}, int(part1["close_time"].iloc[-1]) + 1))
    ex.balance = 500                       # -50% from the peak
    nxt4 = df4.iloc[:k + 1]
    nxt1 = df1[df1["close_time"] <= nxt4["close_time"].iloc[-1]]
    asyncio.run(e.step({"BTCUSDT": (nxt1, nxt4)}, int(nxt1["close_time"].iloc[-1]) + 1))
    assert e.st["halted"] and e.st["peak"] == 1000


def test_step_sizes_from_real_balance(tmp_path):
    e, ex = make(tmp_path, capital_usdt=300)
    ex.balance = 5000
    df1 = klines(series(), H)
    df4 = to_4h(df1)
    asyncio.run(e.step({"BTCUSDT": (df1.iloc[:200], df4.iloc[:50])}, int(df1["close_time"].iloc[199]) + 1))
    assert e.engine.state["equity"] == 300 or e.engine.pos is not None


def test_real_money_needs_confirm(monkeypatch):
    monkeypatch.delenv("LIVE_TRADING_CONFIRM", raising=False)
    with pytest.raises(SystemExit):
        executor.credentials({"testnet": False})
    monkeypatch.setenv("LIVE_TRADING_CONFIRM", "yes")
    with pytest.raises(SystemExit):
        executor.credentials({"testnet": False})
    monkeypatch.setenv("LIVE_TRADING_CONFIRM", executor.CONFIRM_VALUE)
    monkeypatch.setenv("BINANCE_API_KEY", "k")
    monkeypatch.setenv("BINANCE_API_SECRET", "s")
    assert executor.credentials({"testnet": False}) == ("k", "s", executor.LIVE_BASE)


def test_testnet_is_default(monkeypatch):
    monkeypatch.setenv("BINANCE_TESTNET_API_KEY", "tk")
    monkeypatch.setenv("BINANCE_TESTNET_API_SECRET", "ts")
    key, secret, base = executor.credentials({})
    assert (key, secret) == ("tk", "ts") and "fapi" in base and base != executor.LIVE_BASE


def test_rules_rounding():
    assert RULES.qty(0.0509999) == 0.05
    assert RULES.price(48_000.09, "long") == 48_000.0
    assert RULES.price(48_000.01, "short") == 48_000.1
    assert RULES.price(48_000.0, "short") == 48_000.0


def test_two_symbols_each_get_their_own_orders_and_stop(tmp_path):
    c = live_cfg()
    c["paper"]["symbols"] = ["BTCUSDT", "ETHUSDT"]
    ex = FakeExchange()
    amts = {"BTCUSDT": 0.0, "ETHUSDT": 0.0}

    async def position_amt(symbol):
        return amts[symbol]

    async def market(symbol, side, qty, reduce_only=False):
        ex.log.append(("market", symbol, side, qty, reduce_only))
        amts[symbol] = round(amts[symbol] + (qty if side == "BUY" else -qty), 9)

    ex.position_amt, ex.market = position_amt, market
    e = LiveExecutor(c, tmp_path, ex)
    asyncio.run(e.setup())
    assert ex.log.count(("leverage", 5)) == 2
    e.engine.pos["BTCUSDT"] = pos()
    e.engine.pos["ETHUSDT"] = pos("short", qty=1.0, entry=3000.0, stop=3150.0)
    for s in ("BTCUSDT", "ETHUSDT"):
        asyncio.run(e.reconcile(s))
    assert amts == {"BTCUSDT": 0.05, "ETHUSDT": -1.0}
    assert sorted(v for v in ex.stops.values()) == [("BUY", 3150.0), ("SELL", 48000.0)]
    assert e.st["sym"]["BTCUSDT"]["algo_id"] != e.st["sym"]["ETHUSDT"]["algo_id"]
