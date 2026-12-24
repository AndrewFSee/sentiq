"""Repair of two Tradier errors around dividends (found 2026-12-23, user-approved fix).

1. **Pre-ex closes.** While a security is listed on NYSE / Arca, Tradier's close on the session
   before an ex-date has the dividend already subtracted (Nasdaq listings are right, and a name
   that changed exchange flips on that date). Total returns add the dividend on the ex-date, so
   it was counted twice. A day proves itself *lowered* when the close is below the day's low
   and adding the dividend puts it back inside the range, and *intact* when the close plus the
   dividend would exceed the high. Other days take the state of the evidence around them (at
   most a few switches over time); days the evidence does not settle are left alone.
2. **Dividend scale.** Bars adjusted for a spin-off, or for a split missing from Tradier's table
   (sector ETFs' 2:1 of 2025-12), come with dividends that are not adjusted. Such bars are off
   the whole-cent grid once recorded splits are undone; their dividends are taken from Tiingo,
   scaled by the ratio of the two vendors' opens on the ex-date.

Only the close of a pre-ex session and dividend amounts change. No return is looked at.
"""

from __future__ import annotations

from datetime import date

import polars as pl

TOL = 0.005  # half a cent
SWITCH_COST = 1.5  # contradicting evidence days needed (more than) to accept a change of state
GRID_SHARE = 0.6  # months with fewer opens on the cent grid carry an unrecorded adjustment
GRID_MONTHS = 3


def off_grid_until(bars: pl.DataFrame, splits: pl.DataFrame) -> date | None:
    """Last day of the last month whose bars carry an adjustment that ``splits`` (ex_date,
    factor) doesn't explain; None if fewer than GRID_MONTHS months do."""
    factor = pl.lit(1.0)
    for d, f in splits.select("ex_date", "factor").iter_rows():
        factor = factor * pl.when(pl.col("date") < d).then(f).otherwise(1.0)
    cents = pl.col("open") * factor * 100
    months = (
        bars.filter(pl.col("open").is_finite())
        .select(
            pl.col("date").dt.truncate("1mo").alias("m"),
            ((cents - cents.round()).abs() < 0.011).alias("on"),
        )
        .group_by("m")
        .agg(pl.col("on").mean())
    )
    off = months.filter(pl.col("on") < GRID_SHARE)
    return off["m"].dt.month_end().max() if off.height >= GRID_MONTHS else None  # type: ignore[return-value]


def rescale_dividends(
    bars: pl.DataFrame, divs: pl.DataFrame, other_bars: pl.DataFrame, other_divs: pl.DataFrame
) -> tuple[pl.DataFrame, set[date]]:
    """Dividends (ex_date, amount) on the scale of ``bars``, from a second vendor whose bars and
    dividends are consistent with each other. Returns them and the ex-dates inside the bars that
    could not be checked (kept at the original amount). Pass only the bars that need it: ex-dates
    outside them keep their amounts."""
    j = (
        bars.select("date", "open")
        .join(other_bars.select("date", pl.col("open").alias("o2")), on="date")
        .filter(pl.col("open").is_finite() & pl.col("o2").is_finite() & (pl.col("o2") > 0))
        .sort("date")
    )
    inside = set(divs["ex_date"].to_list()) & set(bars["date"].to_list())
    # the same security? daily moves must agree
    gap = j.select(
        ((pl.col("open").log().diff() - pl.col("o2").log().diff()).abs()).median()
    ).item()
    if gap is None or gap > 0.003:
        return divs, inside
    ratio = dict(j.select("date", pl.col("open") / pl.col("o2")).iter_rows())
    theirs = dict(other_divs.select("ex_date", "amount").iter_rows())
    out, unchecked = [], set()
    for d, a in divs.select("ex_date", "amount").iter_rows():
        if d in inside:
            if d in ratio and d in theirs:
                a = theirs[d] * ratio[d]
            else:
                unchecked.add(d)
        out.append((d, a))
    return pl.DataFrame(out, schema=divs.schema, orient="row"), unchecked


def pre_ex_states(evidence: list[int]) -> list[int]:
    """Per pre-ex session in date order: +1 lowered, -1 intact, 0 not settled. ``evidence`` uses
    the same codes. Least contradictions + SWITCH_COST per change of state; a session where both
    states cost the same stays 0. A session's own evidence always wins."""
    n = len(evidence)
    if not any(evidence):
        return [0] * n
    states = (1, -1)
    miss = [{s: float(e == -s) for s in states} for e in evidence]

    def sweep(order: list[int]) -> dict[int, dict[int, float]]:
        best: dict[int, dict[int, float]] = {}
        prev: dict[int, float] | None = None
        for i in order:
            cur = {
                s: miss[i][s] + (0.0 if prev is None else min(prev[s], prev[-s] + SWITCH_COST))
                for s in states
            }
            best[i] = prev = cur
        return best

    fwd, bwd = sweep(list(range(n))), sweep(list(range(n - 1, -1, -1)))
    out = []
    for i, e in enumerate(evidence):
        cost = {s: fwd[i][s] + bwd[i][s] - miss[i][s] for s in states}
        diff = cost[-1] - cost[1]
        out.append(e or (0 if abs(diff) < 1e-9 else (1 if diff > 0 else -1)))
    return out


def restore_pre_ex_closes(
    bars: pl.DataFrame, divs: pl.DataFrame, skip: set[date] | None = None
) -> tuple[pl.DataFrame, dict[str, int]]:
    """Bars with the dividend added back to lowered pre-ex closes, and counts per outcome.
    ``skip``: ex-dates whose amount is not trusted (no evidence taken, nothing restored)."""
    d = divs.filter(~pl.col("ex_date").is_in(list(skip or ())) & (pl.col("amount") > 0))
    p = bars.sort("date")
    ex = (
        p.with_columns(pl.col("date").shift(-1).alias("ex_date"))
        .join(d.select("ex_date", "amount"), on="ex_date")
        .filter(pl.all_horizontal(pl.col("low", "high", "close").is_finite()))
        .sort("date")
    )
    if not ex.height:
        return p, {"restored": 0, "intact": 0, "unsettled": 0}
    up = pl.col("close") + pl.col("amount")
    ex = ex.with_columns(
        pl.when(
            (pl.col("close") < pl.col("low") - TOL)
            & up.is_between(pl.col("low") - TOL, pl.col("high") + TOL)
        )
        .then(1)
        .when((up > pl.col("high") + TOL) & (pl.col("close") >= pl.col("low") - TOL))
        .then(-1)
        .otherwise(0)
        .alias("ev")
    )
    st = pre_ex_states(ex["ev"].to_list())
    fix = ex.select("date", "amount").filter(pl.Series([s == 1 for s in st]))
    out = (
        p.join(fix.rename({"amount": "_add"}), on="date", how="left")
        .with_columns(pl.col("close") + pl.col("_add").fill_null(0.0))
        .drop("_add")
        .sort("date")
    )
    counts = {"restored": st.count(1), "intact": st.count(-1), "unsettled": st.count(0)}
    return out, counts
