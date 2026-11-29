"""One row per event: superseded scores and co-registrant CIKs must not duplicate events
(found 2026-11-28 via kronolex: 36 masked 8-Ks with a pilot-lexicon score, 34 earnings 8-Ks
counted twice through holding-company CIKs)."""

from __future__ import annotations

from datetime import UTC, date, datetime

import polars as pl

from newsfeed.cli import event_scores
from newsfeed.storage import SCORES_SCHEMA
from newsfeed.universe_pit import drop_cik_duplicates


def _score(item, ticker, *, masked, sentiment, scored_at, mask_id, run_id):
    row = dict.fromkeys(SCORES_SCHEMA.names)
    return row | {
        "cache_key": f"{item}-{ticker}-{masked}-{mask_id}",
        "item_id": item,
        "ticker": ticker,
        "model": "m",
        "prompt_hash": "h",
        "masked": masked,
        "replicate": 0,
        "status": "ok",
        "relevance": "primary",
        "sentiment": sentiment,
        "event_type": "earnings",
        "mask_id": mask_id,
        "run_id": run_id,
        "scored_at": scored_at,
    }


def test_event_scores_keep_the_latest_scorer_version(store):
    t1, t2 = datetime(2026, 10, 10, 2, tzinfo=UTC), datetime(2026, 10, 12, 16, tzinfo=UTC)
    rows = [
        _score("a", "MSFT", masked=True, sentiment=0.2, scored_at=t1, mask_id="pilot", run_id="r1"),
        _score("a", "MSFT", masked=True, sentiment=-0.1, scored_at=t2, mask_id="v2", run_id="r2"),
        _score("b", "JPM", masked=True, sentiment=0.5, scored_at=t1, mask_id="pilot", run_id="r1"),
        _score("a", "MSFT", masked=False, sentiment=0.9, scored_at=t1, mask_id="", run_id="r1"),
    ]
    store.scores_dir.joinpath("r").mkdir(parents=True, exist_ok=True)
    store.write_scores(rows, "r")
    got = event_scores(store, masked=True, model="m", prompt_hash="h").sort("item_id")
    assert got.select("item_id", "canon", "sentiment").rows() == [
        ("a", "MSFT", -0.1),  # the current lexicon's score, not the pilot's
        ("b", "JPM", 0.5),  # a lone score is kept whatever its version
    ]
    unmasked = event_scores(store, masked=False, model="m", prompt_hash="h")
    assert unmasked["sentiment"].to_list() == [0.9]


def test_cik_duplicates_keep_the_member_cik_and_order():
    d1, d2 = date(2021, 5, 6), date(2023, 1, 10)
    df = pl.DataFrame(
        {
            "item_id": ["x", "x", "y", "z", "z", "x"],
            "ticker": ["APA", "APA", "AAPL", "XRX", "XRX", "APA"],
            "cik": [1841666, 6769, 320193, 1770450, 108772, 6769],
            "date": [d1, d1, d1, d2, d2, d2],
            "sentiment": [0.3, 0.3, 0.1, -0.2, -0.2, 0.3],
        }
    )
    members = pl.DataFrame(
        {
            "ticker": ["APA", "APA", "XRX"],
            "cik": [6769, 1841666, 999],
            "start": [date(1997, 7, 28), date(2022, 9, 1), date(2000, 1, 1)],
            "end": [date(2022, 9, 1), None, None],
        }
    )
    out = drop_cik_duplicates(df, members=members)
    assert out.select("item_id", "ticker", "cik", "date").rows() == [
        ("x", "APA", 6769, d1),  # Apache is the member in 2021, not APA Corp
        ("y", "AAPL", 320193, d1),
        ("z", "XRX", 108772, d2),  # neither CIK a member on that date: the smallest
        ("x", "APA", 6769, d2),  # same item on another date: a different row, kept
    ]
    assert drop_cik_duplicates(out, members=members).equals(out)  # no duplicates: unchanged


def test_rows_differing_beyond_the_cik_are_not_merged():
    df = pl.DataFrame({"ticker": ["A", "A"], "cik": [1, 2], "date": [date(2024, 1, 2)] * 2,
                       "sentiment": [0.1, 0.2]})  # fmt: skip
    assert drop_cik_duplicates(df).height == 2
