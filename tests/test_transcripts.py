"""Earnings-call transcripts adapter: conservative date-only timing, text cleaning, company
mapping through the current ticker map, membership windows, live polling."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import duckdb
import pytest

from newsfeed.ingest.runner import build_row
from newsfeed.ingest.transcripts import TranscriptsAdapter, end_of_day_ny, transcript_text
from newsfeed.tickers import TickerLinker, TickerMap, Universe


def para(n: int, speaker: str, content: str) -> str:
    c = content.replace("'", "''")
    return f"{{'paragraph_number': {n}, 'speaker': '{speaker}', 'content': '{c}'}}"


def write_fixture(path) -> None:
    rows = [
        # Tuesday 2026-07-28 call; current symbol of the company is "NEWT" (renamed from OLDT)
        ("NEWT", 2026, 2, "2026-07-28", 1,
         [para(1, "AI Insights", ""), para(2, "Operator", "Welcome to the call."),
          para(3, "Jane CFO", "Revenue grew 12%."), para(4, "Disclaimer*", "Legal text.")]),
        ("ZZZZ", 2026, 2, "2026-07-28", 2, [para(1, "Operator", "Not in universe.")]),
        ("NEWT", 2026, 1, "2026-04-28", 3, [para(1, "Operator", "Earlier quarter.")]),
        ("NEWT", 2026, 3, "2026-10-08", 4, [para(1, "Operator", "Latest quarter.")]),
    ]  # fmt: skip
    con = duckdb.connect()
    values = ",".join(
        f"('{s}', {y}, {q}, '{d}', {i}, [{', '.join(ps)}])" for s, y, q, d, i, ps in rows
    )
    con.execute(
        "CREATE TABLE t AS SELECT * FROM (VALUES "
        + values
        + ") v(symbol, fiscal_year, fiscal_quarter, report_date, transcripts_id, transcripts)"
    )
    con.execute(f"COPY t TO '{path.as_posix()}' (FORMAT PARQUET)")


@pytest.fixture
def adapter(cfg, tmp_path):
    p = tmp_path / "t.parquet"
    write_fixture(p)
    tcfg = cfg.sources.transcripts.model_copy(update={"path": p})
    tmap = TickerMap(ticker_to_cik={"NEWT": 42, "ZZZZ": 99})
    universe = Universe({42: ["NEWT", "OLDT"]})
    return TranscriptsAdapter(
        tcfg, universe, tmap, clock=lambda: datetime(2026, 10, 9, 12, tzinfo=UTC)
    )


def test_text_drops_placeholders_and_keeps_speakers():
    t = transcript_text(
        [{"paragraph_number": 2, "speaker": "B", "content": "two"},
         {"paragraph_number": 1, "speaker": "AI Insights", "content": ""},
         {"paragraph_number": 3, "speaker": "Disclaimer*", "content": "x"}],
        {"AI Insights", "Disclaimer*"},
    )  # fmt: skip
    assert t == "B: two"


def test_backfill_timing_mapping_and_filters(adapter, cfg, calendar):
    start, end = datetime(2026, 7, 1, tzinfo=UTC), datetime(2026, 8, 1, tzinfo=UTC)
    items = list(adapter.backfill(start, end, skip=lambda _id: False))
    assert [i.native_id for i in items] == ["defeatbeta:1"]  # ZZZZ not in universe
    it = items[0]
    assert it.tickers == ["NEWT", "OLDT"]  # all tickers of the company (fanned by membership)
    assert "AI Insights" not in it.body_text and "Disclaimer" not in it.body_text
    assert it.body_text.startswith("Operator: Welcome")
    assert it.published_at == end_of_day_ny(datetime(2026, 7, 28).date())
    assert it.published_at_raw == "2026-07-28" and it.meta["timing"] == "date_only_end_of_day"
    row = build_row(
        it,
        run_id="run",
        calendar=calendar,
        backfill_lag=timedelta(seconds=cfg.timing.lag_for("transcripts")),
        ingested_at=datetime(2026, 10, 9, tzinfo=UTC),
    )
    # Tuesday call (any time of day) -> tradable Wednesday 09:30 ET (13:30 UTC in summer)
    assert row["tradable_at"] == datetime(2026, 7, 29, 13, 30, tzinfo=UTC)


def test_membership_windows_and_skip(adapter):
    start, end = datetime(2026, 1, 1, tzinfo=UTC), datetime(2026, 12, 1, tzinfo=UTC)
    adapter.cik_windows = {42: (datetime(2026, 6, 1, tzinfo=UTC), datetime(2026, 9, 1, tzinfo=UTC))}
    got = [i.native_id for i in adapter.backfill(start, end, skip=lambda _id: False)]
    assert got == ["defeatbeta:1"]
    assert list(adapter.backfill(start, end, skip=lambda _id: True)) == []


def test_poll_is_live_with_first_seen_now(adapter):
    items = list(adapter.poll(skip=lambda _id: False))
    assert [i.native_id for i in items] == ["defeatbeta:4"]  # within poll_lookback_days
    assert items[0].ingest_mode == "live"
    assert items[0].first_seen_at == datetime(2026, 10, 9, 12, tzinfo=UTC)
    assert adapter.last_activity_at == end_of_day_ny(datetime(2026, 10, 8).date())


def test_tags_follow_the_company_on_the_call_date(cfg, tmp_path):
    from datetime import date

    from newsfeed.ingest.transcripts import TranscriptsAdapter as TA

    # IR: CIK 1 (old Ingersoll-Rand, now trades as TT) held IR until 2020-03-02; CIK 2 (Gardner
    # Denver, symbol IR today) holds IR after. DIS: CIK 3 re-registered as CIK 4 (3 has no
    # ticker today), Wikipedia showing the new CIK only from 2020-10.
    spells = {
        "IR": [(date(2010, 1, 1), date(2020, 3, 2), 1), (date(2020, 3, 2), None, 2)],
        "TT": [(date(2020, 3, 2), None, 1)],
        "DIS": [(date(2010, 1, 1), date(2020, 10, 1), 3), (date(2020, 10, 1), None, 4)],
    }
    tmap = TickerMap(ticker_to_cik={"TT": 1, "IR": 2, "DIS": 4})
    uni = Universe({1: ["IR", "TT"], 2: ["IR"], 3: ["DIS"], 4: ["DIS"]})
    a = TA(cfg.sources.transcripts, uni, tmap, spells=spells)
    d19, d21 = date(2019, 7, 30), date(2021, 7, 30)
    assert a._tags(2, d19) == []  # Gardner Denver 2019 call never gets IR (old IR plc's ticker)
    assert a._tags(2, d21) == ["IR"]
    assert a._tags(1, d19) == ["IR", "TT"]  # old Ingersoll-Rand's own calls keep IR then
    assert a._tags(4, d19) == ["DIS"]  # predecessor CIK 3 has no ticker today: same company


def test_linker_uses_source_cik_for_shared_tickers():
    lk = TickerLinker(Universe({1: ["IR", "TT"], 2: ["IR"]}), None, None, ["transcripts"])
    plain = lk.link(title=None, body=None, source_tickers=["IR", "TT"], source="transcripts")
    assert {(x.ticker, x.cik) for x in plain} == {("IR", 2), ("TT", 1)}  # ambiguous lookup
    fixed = lk.link(
        title=None, body=None, source_tickers=["IR", "TT"], source="transcripts", source_cik=1
    )
    assert {(x.ticker, x.cik) for x in fixed} == {("IR", 1), ("TT", 1)}


def test_section_views(cfg, tmp_path):
    from newsfeed.ingest.transcripts import TranscriptsAdapter as TA
    from newsfeed.ingest.transcripts import split_sections

    p = tmp_path / "s.parquet"
    con = duckdb.connect()
    paras = [
        para(1, "Operator", "Welcome. A question-and-answer session will follow."),
        para(2, "Jane CFO", "Revenue grew 12%."),
        para(3, "Operator", "[Operator Instructions] Our first question comes from Al at UBS."),
        para(4, "Al", "What about margins?"),
    ]  # fmt: skip
    con.execute(
        "COPY (SELECT 'NEWT' AS symbol, 2026 AS fiscal_year, 2 AS fiscal_quarter, "
        f"'2026-07-28' AS report_date, 9 AS transcripts_id, [{', '.join(paras)}] AS transcripts"
        f") TO '{p.as_posix()}' (FORMAT PARQUET)"
    )
    tcfg = cfg.sources.transcripts.model_copy(update={"path": p})
    tmap, uni = TickerMap(ticker_to_cik={"NEWT": 42}), Universe({42: ["NEWT"]})
    win = (datetime(2026, 7, 1, tzinfo=UTC), datetime(2026, 8, 1, tzinfo=UTC))
    qa = list(TA(tcfg, uni, tmap, section="qa").backfill(*win, skip=lambda _: False))
    prep = list(TA(tcfg, uni, tmap, section="prep").backfill(*win, skip=lambda _: False))
    assert (qa[0].source, qa[0].native_id) == ("transcripts_qa", "defeatbeta:9:qa")
    assert qa[0].body_text.startswith("Operator: [Operator Instructions] Our first question")
    assert "Revenue grew" in prep[0].body_text and "margins" not in prep[0].body_text
    assert prep[0].source == "transcripts_prep" and prep[0].native_id == "defeatbeta:9:prep"
    assert split_sections(["Operator: Welcome.", "CEO: Hello."]) is None


def test_calls_without_an_id_are_kept_once(cfg, tmp_path):
    """The source leaves transcripts_id empty on many rows that have the text. They were dropped
    silently; now they are identified by symbol + call date. A call the source holds more than
    once (two fiscal labels, preferred shares) is taken once, preferring the row with an id."""
    rows = [
        ("NEWT", 2025, 1, "2025-04-29", "NULL", "First quarter."),
        ("NEWT", 2025, 4, "2026-02-24", "NULL", "Year end, first copy."),
        ("NEWT", 2026, 4, "2026-02-24", "NULL", "Year end, second copy."),
        ("NEWT", 2022, 3, "2022-11-16", "NULL", "Copy without id."),
        ("NEWT", 2023, 3, "2022-11-16", 7, "Copy with id."),
        ("NEWT-PA", 2022, 3, "2022-11-16", "NULL", "Preferred-share copy."),
        ("NEWT-PA", 2025, 2, "2025-07-29", "NULL", "Preferred share only."),
        ("ZZZZ", 2025, 1, "2025-04-29", "NULL", "Not in universe."),
    ]
    p = tmp_path / "t.parquet"
    values = ",".join(
        f"('{s}', {y}, {q}, '{d}', {i}, [{para(1, 'Operator', x)}])" for s, y, q, d, i, x in rows
    )
    duckdb.connect().execute(
        f"COPY (SELECT * FROM (VALUES {values}) v(symbol, fiscal_year, fiscal_quarter, "
        f"report_date, transcripts_id, transcripts)) TO '{p.as_posix()}' (FORMAT PARQUET)"
    )
    a = TranscriptsAdapter(
        cfg.sources.transcripts.model_copy(update={"path": p}),
        Universe({42: ["NEWT"]}),
        TickerMap(ticker_to_cik={"NEWT": 42, "NEWT-PA": 42, "ZZZZ": 99}),
    )
    start, end = datetime(2022, 1, 1, tzinfo=UTC), datetime(2026, 7, 1, tzinfo=UTC)
    got = {i.native_id: i.body_text for i in a.backfill(start, end, skip=lambda _id: False)}
    assert got == {
        "defeatbeta:7": "Operator: Copy with id.",
        "defeatbeta:NEWT:2025-04-29": "Operator: First quarter.",
        "defeatbeta:NEWT:2026-02-24": "Operator: Year end, first copy.",
    }
    assert (a.stats["no_id"], a.stats["no_id_copy"]) == (2, 4)
