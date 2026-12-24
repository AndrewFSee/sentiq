"""Tradier's dividend errors: lowered pre-ex closes and unadjusted dividend amounts."""

from __future__ import annotations

from datetime import date

import polars as pl
import pytest

from newsfeed.eval.prediv import off_grid_until, pre_ex_states, restore_pre_ex_closes
from newsfeed.eval.prices import CachedPrices, tradier_panel
from newsfeed.eval.targets import forward_returns
from tests.test_prices_pit import MemSource, weekdays

SPLITS = pl.DataFrame(schema={"ex_date": pl.Date, "factor": pl.Float64})


class Src(MemSource):
    def __init__(self, bars, divs):
        super().__init__(bars)
        self.divs = divs

    def dividends(self, symbol):
        return self.divs[symbol]


def frame(days, close, *, spread=1.0, scale=1.0):
    return pl.DataFrame(
        {
            "date": days,
            "open": [c * scale for c in close],
            "high": [(c + spread) * scale for c in close],
            "low": [(c - 0.2) * scale for c in close],
            "close": [c * scale for c in close],
            "volume": [1.0] * len(days),
        }
    )


def lower(bars, on, by):
    return bars.with_columns(
        pl.when(pl.col("date").is_in(on)).then(pl.col("close") - by).otherwise(pl.col("close"))
    )


def table(ex, amount):
    return pl.DataFrame({"ex_date": ex, "amount": [amount] * len(ex)})


def test_states_follow_evidence_and_leave_ties():
    assert pre_ex_states([0, 0, 0]) == [0, 0, 0]
    assert pre_ex_states([0, 1, 0, 1]) == [1, 1, 1, 1]
    # exchange change: the undecidable session in between stays unsettled
    assert pre_ex_states([1, 1, 0, -1, -1]) == [1, 1, 0, -1, -1]
    # one stray contradiction does not flip its neighbours, but keeps its own evidence
    assert pre_ex_states([1, 1, 0, -1, 0, 1, 1]) == [1, 1, 1, -1, 1, 1, 1]


def test_lowered_closes_restored_and_returns_right(tmp_path):
    days = weekdays(date(2021, 1, 4), 60)
    ex = [days[10], days[30], days[50]]
    pre = [days[9], days[29], days[49]]
    true = frame(days, [100.0] * 60)
    # the middle one closes high enough that its low proves nothing
    true = true.with_columns(
        pl.when(pl.col("date") == days[29]).then(99.0).otherwise(pl.col("low")).alias("low")
    )
    src = Src({"NY": lower(true, pre, 0.5)}, {"NY": table(ex, 0.5)})
    p, note = tradier_panel({"tradier": CachedPrices(src, tmp_path)}, "NY", days[0], days[-1])
    assert p["close"].to_list() == pytest.approx([100.0] * 60)
    assert note["restored"] == 3
    f = forward_returns(p, [1], ["close"])
    r = dict(f.select("date", "ret").iter_rows())
    assert r[days[9]] == pytest.approx(0.005) and r[days[8]] == pytest.approx(0.0)
    # the cache keeps the vendor's own value
    raw = pl.read_parquet(tmp_path / "NY.parquet").filter(pl.col("date") == days[9])
    assert raw["close"].item() == pytest.approx(99.5)


def test_correct_closes_are_untouched():
    days = weekdays(date(2021, 1, 4), 40)
    b = frame(days, [100.0] * 40, spread=0.1)  # close + dividend would exceed the high
    out, n = restore_pre_ex_closes(b, table([days[10], days[30]], 0.5))
    assert out.equals(b) and n == {"restored": 0, "intact": 2, "unsettled": 0}
    # nothing proven either way: left alone and reported
    b = frame(days, [100.0] * 40)
    out, n = restore_pre_ex_closes(b, table([days[10]], 0.5))
    assert out.equals(b) and n["unsettled"] == 1


def test_unrecorded_adjustment_rescales_dividends(tmp_path):
    days = weekdays(date(2021, 1, 4), 120)
    px = [100.0 + 0.37 * (i % 7) for i in range(120)]
    k = 0.7548  # spin-off factor applied to the bars only
    true = frame(days, px)
    spun = frame(days, px, scale=k)
    ex = [days[20], days[80]]
    ny = lower(spun, [days[19], days[79]], 0.5 * k)
    tr = Src({"SP": ny}, {"SP": table(ex, 0.5)})
    ti = Src({"SP": true}, {"SP": table(ex, 0.5)})
    caches = {
        "tradier": CachedPrices(tr, tmp_path / "a"),
        "tiingo": CachedPrices(ti, tmp_path / "b"),
    }
    assert off_grid_until(ny, SPLITS) is not None and off_grid_until(true, SPLITS) is None
    p, note = tradier_panel(caches, "SP", days[0], days[-1])
    assert note["rescaled"] == 2 and note["restored"] == 2
    assert p.filter(pl.col("div") > 0)["div"].to_list() == pytest.approx([0.5 * k] * 2)
    assert p["close"].to_list() == pytest.approx(spun["close"].to_list())
    # no second vendor: amounts and closes are left alone and reported
    p, note = tradier_panel({"tradier": caches["tradier"]}, "SP", days[0], days[-1])
    assert note["unchecked"] == 2 and note["restored"] == 0
    assert p["close"].to_list() == pytest.approx(ny["close"].to_list())
