# CLAUDE.md — newsfeed

Research pipeline: financial news/filings → point-in-time (PIT) correct, LLM-scored features →
test for *incremental* tradable signal. **Correctness (no look-ahead, reproducibility) beats
speed and polish.** It is not a trading system.

## Working agreement
- Build one milestone at a time, run `ruff` + `pytest` after each, then stop for review.
- Ask before decisions that change research semantics (timing rules, universe, targets).
- Status: **M1 done** (scaffold, config, storage, EDGAR 8-K). **M2 done** (collect loop +
  heartbeat/outage detection, news adapter on fixtures, ticker linking, dedupe/stories,
  multi-process safety). **M3 done** (LLM scoring: structured outputs, cache, batches, cost,
  masking/replicate/validation studies, re-parse). **M4 done** (coverage tracking, LM/FinBERT
  baselines, embeddings + novelty, point-in-time features with frozen-store causality tests).
  **M5 done** (Tradier prices, total-return targets over an entry x horizon x adjustment grid,
  PIT controls, purged CV, frozen holdout, rank IC + incremental lift, bootstrap + BH).
  **M6 done** (branch `m6-sp500`): point-in-time S&P 500 universe 2019–present, per-CIK
  backfill windows, price routing (Tradier / renamed / Tiingo for delisted), split-consistent
  market caps, PIT sector ETFs, member-only feature rows, Massive vendor news, masked-score
  leakage checks, pre-registered tests 1–9 (incl. earnings-call transcripts, partial IC vs the
  release, delay sensitivity, LLM surprise, attention → volatility, 8-K item event study,
  daily IC / quintile view) + exploratory per-type and text-cluster breakdowns (results in
  the decisions log). Ongoing: live collection of 8-Ks, transcripts and Fed documents
  (`scripts\collect_window.cmd`) for the holdout; `transcripts-latency` once the Q3-2026
  season has data; the single pre-registered holdout look (H1 earnings, H2 guidance, H4 daily
  8-K tone → SPY, ≥ 10,000 bootstrap reps) is on/after 2027-08-31; H3 (S&P 1000) stage 1
  on/after 2027-05-31.
- Every command that calls the model costs money: run `score --dry-run` first; jobs estimated
  above `scoring.confirm_above_usd` need `--yes`. Never run paid jobs without the user's OK.

## Commands
```
# Smart App Control is OFF since 2026-10-26, so `uv run newsfeed …` / `uv run pytest` work again.
# Fallback if it is ever back on (it blocked the venv's own .exe launchers): the base interpreter
# + scripts/nf.py, as below; the collector (boot task \Sentiq\Collector + collect_window.cmd, both
# via scripts/collect_service.py) always uses this route (works either way).
# PY=%APPDATA%\uv\python\cpython-3.11.12-windows-x86_64-none\python.exe
uv sync --extra finbert                   # install (Python >=3.11; extra = CUDA torch)
"$PY" scripts/nf.py -m pytest              # no network: pytest-socket --disable-socket
"$PY" scripts/nf.py -m ruff check . && "$PY" scripts/nf.py -m ruff format --check .
"$PY" scripts/nf.py backfill --start 2025-01-01 --end 2026-01-01 [--tickers AAPL,MSFT] [--source news_api]
"$PY" scripts/nf.py collect                   # loop; --once for cron; --check = health exit code
"$PY" scripts/nf.py derive [--full]           # rebuild ticker links + stories (normally automatic)
"$PY" scripts/nf.py inspect
"$PY" scripts/nf.py reparse                   # re-parse stored EDGAR items after a parser fix
"$PY" scripts/nf.py score --dry-run           # plan + cost estimate (count_tokens is free)
"$PY" scripts/nf.py score [--mode batch --wait] [--start/--end] [--limit N]
"$PY" scripts/nf.py score --masked --sample 200        # leakage study
"$PY" scripts/nf.py score --replicates 2 --sample 100  # noise floor
"$PY" scripts/nf.py score --model claude-sonnet-5-5 --sample 100   # validation
"$PY" scripts/nf.py score-batches [--wait]    # collect submitted batches
"$PY" scripts/nf.py score-fed --dry-run       # Fed documents (own prompt fed_v1 -> fed_scores)
"$PY" scripts/nf.py backfill --source fed --start 2019-01-01 --end 2026-11-19
"$PY" scripts/nf.py scripts/record_fed_fixtures.py [--presconf-only]  # Fed test fixtures (network)
"$PY" scripts/nf.py agreement --compare masked|model|replicates
"$PY" scripts/nf.py cost                      # spend per run from the usage ledger
"$PY" scripts/nf.py coverage [--rebuild-from-runs]   # collected ranges per source/ticker
"$PY" scripts/nf.py features --start 2025-01-01 --end 2026-10-01   # build + store a feature set
"$PY" scripts/nf.py eval [--feature-set ID]   # pre-holdout grid report -> data/reports/
"$PY" scripts/nf.py eval --use-holdout        # FINAL test on the frozen holdout (each look counts)
"$PY" scripts/nf.py media-tone-h4 --config config/variants/media_tone.yaml  # H4 pre-holdout check;
                                              # --use-holdout = THE H4 look (refused before 2027-08-31)
"$PY" scripts/nf.py distill-data              # distillation dataset (data/distill/v1)
"$PY" scripts/nf.py scripts/distill_train.py --name X ... # train a student (needs the finbert extra)
bash scripts/distill_walkforward.sh                 # walk-forward students wf1-wf4 (skips finished)
"$PY" scripts/nf.py recall-check --config config/variants/sp500_noemb.yaml
"$PY" scripts/nf.py migrate-text-hash         # one-time, done 2026-10-22 (idempotent)
"$PY" scripts/nf.py scripts/record_edgar_fixtures.py   # re-record test fixtures (needs network)
```

## Point-in-time rules (most important)
- All timestamps are tz-aware UTC. Naive datetimes are rejected (`timeutil.ensure_utc`,
  pydantic validators, ruff `DTZ` rules). Parquet columns are `timestamp[us, tz=UTC]`.
- Every item stores `published_at` (source's time), `first_seen_at` (when *we* saw it; always
  truthful, even for backfill), `ingest_mode` (live|backfill), `tradable_at`, `tradable_rule`.
- `tradable_at` (`timeutil.compute_tradable_at`, applied only in `ingest.runner.build_row`):
  - live: `max(published_at, first_seen_at)`
  - backfill: `published_at + timing.backfill_lag_seconds[source]` (user decision, M1)
  - then pushed to the next XNYS regular-session open if outside [open, close). Half days and
    holidays come from `exchange_calendars`. Close is exclusive, open inclusive.
- Anything "as of T" reads items **only** via `Store.items_as_of(T)` (`tradable_at <= T`) or
  `dedupe.stories_as_of(T)`. Do not query the `items` view directly in feature/eval code.
  Causality tests in `tests/test_storage.py` probe every tradable_at boundary.
- `first_seen_at` is stamped *after* the listing response arrives, never before (tests advance
  the clock during the request to enforce this).
- On duplicate item_ids (only possible via a race) the view keeps the **live** row, then the
  earliest `first_seen_at`.
- Story aggregates (n_outlets, first/last seen) are computed as of T from members with
  `tradable_at <= T`. Never store or use a precomputed count.

## EDGAR facts (verified against live SEC data, 2026-10)
- Authoritative acceptance time = `<ACCEPTANCE-DATETIME>` in `<accession>.hdr.sgml`, which is
  **Eastern wall clock**. Convert with `zoneinfo("America/New_York")`, never a fixed offset.
- `data.sec.gov/submissions` `acceptanceDateTime` (ends in `Z`) is **unreliable and
  filer-dependent**: correct UTC for e.g. MSFT/NVDA/GOOGL/WMT/JNJ/XOM, but *true UTC + ET offset*
  (offset applied twice; 4h late in EDT, 5h in EST) for e.g. AAPL/AMZN/BRK/JPM/META. Read
  literally it is always ≥ the true time, so it is only used as an upper bound for coarse
  filtering (≥1-day margins). Each item records `meta.json_convention`; a value other than
  `utc`/`double_offset`/`feed` logs a warning and must be investigated.
- The "latest filings" Atom feed (`browse-edgar?action=getcurrent`) gives `<updated>` with an
  explicit offset, equal to the header acceptance time. Newest first; co-registrants appear
  once per filer CIK.
- `filingDate` is never used for timing: filings accepted after 17:30 ET get the next
  business day's filingDate.
- 8-Ks accepted after 17:30 ET are disseminated the next business day (the live feed shows
  nothing after 17:30); the session push (to 09:30 at the earliest) keeps us conservative.
- SEC fair access: ≤10 req/s across sec.gov hosts (we default to 8), descriptive
  `SEC_USER_AGENT` with contact email (from `.env`). 403 = blocked → check UA / rate.
- Submissions JSON pages older history in `filings.files[]`; fetched only when needed.
- Co-registrant filings appear under several CIKs → one item per accession, tickers unioned.
- `company_tickers.json` is a *current* snapshot (not PIT). Items are labelled with today's
  ticker(s) for the CIK; delisted names are missing (survivorship bias in backfills).

## Dedupe / stories (`dedupe.py`)
- Order: URL match (any distance) → exact content hash (within `window_hours`) → MinHash
  near-dup (word 5-shingles, Jaccard ≥ `near_dup_threshold`, within window) → new story.
  Ticker overlap required when both items have linked tickers.
- Causal assignment: items processed in (tradable_at, published_at, item_id) order; each joins
  ONE earlier item's story or founds its own (`story_id` = founder's item_id). **No retroactive
  merges**: a later bridging article must not regroup earlier ones. Founder = first appearance
  = the item to score once.
- Incremental rebuilds recompute from the earliest unassigned item (an out-of-order backfill
  recomputes everything after it) and rewrite only affected month files. Config or version
  change → full rebuild (`config_hash` on each row).
- Content hash uses the body, or title + body when the body is < 200 chars (headline-only).

## Ticker linking (`tickers.TickerLinker`)
- Only universe tickers. Methods/confidence: source tags 1.0 (vendor tags, EDGAR filer CIK),
  exchange tag "(NASDAQ: X)" 0.95, cashtag 0.9, company-name alias in title 0.8 / body 0.6.
- Names are case-sensitive and word-bounded; config `universe.aliases` + cleaned SEC name. URLs
  and "on Facebook/LinkedIn…" boilerplate are stripped before name matching.
- A name mention links all share classes of the CIK (GOOG + GOOGL); `cik` is stored so M3 can
  score per entity.
- `linker_id` = LINKER_VERSION + hash(universe, aliases, titles, shared-ticker spells); a change
  triggers a relink.
  The `item_tickers` view keeps the newest batch per item; a NULL-ticker row marks "linked,
  nothing found".

## Live collection (`collect.py`)
- Per cycle: poll each source → ingest → derive (under `state/derive.lock`) → health →
  heartbeat. State in `data/state/collect-<source>.json` makes `--once` (cron) equivalent to
  one loop tick; `--check` evaluates health from state only (exit 1 if unhealthy).
- EDGAR live poll = the Atom feed (all companies, ~12 8-Ks/hour in market hours). Catch-up every
  `catch_up_every_minutes` = feed + per-CIK submissions sweep (recovers anything beyond the
  feed's paging window). Catch-up items are still `live` (we genuinely see them only now).
- Outage = no *market-wide* feed activity (`adapter.last_activity_at`, any company) for
  `silence_alert_minutes` of **regular-session time**: a quiet universe is normal, a quiet feed
  is not. Also `poll_failing` (N consecutive failures) and `stalled` (no successful poll for N
  intervals of market time). Alerts → log WARNING + `alerts` table, re-raised at most every
  `realert_minutes`, cleared on recovery.
- News: vendor-agnostic `NewsVendor` protocol; `FixtureVendor` until a vendor is licensed.
  Live polls re-request `poll_overlap_minutes` before the watermark (vendors back-date and
  index late); the watermark comes from storage, so cron runs resume without local state.

## LLM scoring (`scoring/`)
- Unit = (story founder, company): founders only (score once, on first appearance); links per
  `scoring.link_policy`; one canonical ticker per CIK (first in `universe.tickers` order), so
  GOOG/GOOGL is scored once and features fan out to both.
- Request: static system prompt from `scoring/prompts/<version>.md` with `cache_control`
  (≥512 tokens, so it caches); user turn = target + doc type + source + title + body (no dates).
  `output_config.format` JSON schema (structured outputs), `effort` from config, adaptive
  thinking. **No temperature/top_p/top_k** (Haiku 5.5 / Sonnet 5.5 reject non-defaults) and
  **no forced tool_choice** (Sonnet 5.5 rejects it). Read response blocks by type.
- Ranges and the 25-word rationale are validated client-side; out-of-range = `invalid`, never
  clamped. Statuses: ok | invalid | refusal | max_tokens | empty are final (cached);
  API errors and expired/errored batch requests are not stored, so they are retried.
- Cache key = sha256(item_id, ticker, model, prompt_hash, masked, replicate, text_hash,
  mask_id). `prompt_hash` covers prompt text + schema + effort/thinking/max_tokens (not the
  model). `text_hash` = items view hash of title+body, so a re-parsed item is re-scored.
  The `scores` view keeps one row per key (first ok draw); `scores_all` keeps every attempt.
- Never edit a prompt version in place once used; copy to a new version. Each new prompt_hash
  is recorded in the `experiments` table (multiple-testing accounting).
- Ledger `llm_usage` has one row per call incl. failures; `cost_usd` uses `pricing` in config
  (Haiku 5.5 switches rate card for prompts >100K tokens; batch discount stacks with cache).
- Batches: submission is recorded right after the API accepts it; uncollected requests are
  excluded from planning; collection is idempotent (re-collect may double-count the ledger).
- Studies only cover documents with an ok primary score on the same text; pair on
  (item_id, ticker, text_hash). Judge masked/model gaps against the replicate noise floor.
- Masking replaces universe company names, tickers, products, people and places (config
  `universe.products/people/places`) with [COMPANY_A]/[TICKER_A]/[PRODUCT_n]…; the target is
  always A. Non-universe companies and dates stay visible. `mask_residuals` counts leftovers.
- Timing caveat for M4: a score is a deterministic function of text available at `tradable_at`,
  but in live use it only exists at `scored_at`; features for the live/holdout period should use
  max(tradable_at, scored_at).

## Fed documents (`ingest/fed.py`, `scoring/fed.py`, source `fed`)
- federalreserve.gov, Board site only: FOMC statements ("Federal Reserve issues FOMC
  statement" releases), FOMC minutes (the minutes page linked from the "Minutes of the Federal
  Open Market Committee" release), Board members' speeches and testimony, FOMC press
  conferences (added 2026-11-18, see below). Regional presidents are not collected (user
  decision 2026-11-18).
- Press conferences (verified 2026-11-18, HTTP headers + Wayback captures): one PDF per meeting,
  `/mediacenter/files/FOMCpresconf<YYYYMMDD>.pdf`, posted twice -- PRELIMINARY = the Chair's
  opening statement only (~1,000 words), up that afternoon (2026-10-28: Last-Modified 15:06 ET,
  during the Q&A); FINAL = opening + Q&A (~5-9k words), 1 day to 3 weeks later, sometimes
  re-uploaded much later (June 2026's FINAL is dated Oct 5). Kinds `presconf_opening` /
  `presconf_transcript`, one item each per meeting (`<kind>_<date>`; FINAL re-uploads are
  ignored once a transcript is stored). published_at = the version's HTTP Last-Modified (the
  text we hold provably existed then); live = first seen. Detection by HEAD: every poll for
  `presconf_live_days` (2) after an FOMC statement in the feed, every catch-up for
  `presconf_catch_up_days` (30) from statements + the calendar page; each version is downloaded
  once (`data/raw/fed/presconf_<date>/v<Last-Modified>.pdf`). PDF text via pypdf, running page
  headers removed; the Chair is the scoring SPEAKER. History has only the FINAL (backfill:
  today's file at Last-Modified + 60 s; user decision 2026-11-18); same-day opening statements
  exist only from live collection on.
- Timing: published_at = the Fed's release time. JSON listings (`/json/ne-press|ne-speeches|
  ne-testimony.json`) give New York wall clock ("11/18/2026 2:00:00 PM"), RSS feeds the same
  instant in GMT (test checks they agree). Backfill lag 60 s (user decision); live = first seen.
  Live polls read the two RSS feeds (~15 entries each) every cycle; catch-ups (hourly) and
  backfills read the JSON listings. Pages cached in `data/raw/fed/<kind>_<page>/`.
- Market-level source (`config.MARKET_SOURCES`, a constant on purpose): never linked to tickers,
  never in stories, left out of the derive fingerprint -- so no company scoring, no per-ticker
  features, and adding it triggered no relink / story rebuild. Coverage is recorded under the
  pseudo-ticker `FED`.
- Scoring: one score per document, prompt `fed_v1` (`scoring.fed_prompt_version`), schema
  `fed/1`: policy_relevance (high/medium/low), stance (-1 dovish .. +1 hawkish, null if no
  policy direction), rate_path (hike/hold/cut/unclear), inflation / growth / labor (-1..1,
  null if not discussed), confidence, rationale. Table `fed_scores` (view: first ok draw per
  cache key = sha256(item_id, model, prompt_hash, text_hash)); usage in `llm_usage`. The live
  hook scores new Fed documents every collect cycle when `fed` is in `collect.sources`.
  `build_params` / `PromptSpec.hash` take the schema as an argument; the company defaults are
  unchanged (`test_company_prompt_hash_is_unchanged` pins score_v1 = 6108c555090fa4b3).

## Coverage (`coverage.py`)
- "No rows" must not be read as "no news": the ops `coverage` table records what was collected.
  Backfills store their published-time range; merged per ticker on that axis, a range [S, E)
  covers tradable time [push(S + lag), E). Live polls extend [previous ok poll, now]; stalls
  leave gaps. `backfill` records coverage automatically; `coverage --rebuild-from-runs`
  recreates it from the runs log (assumes the configured universe hasn't changed).
- Feature windows (lo, hi] outside coverage of every `features.coverage_sources` are null;
  volume_z needs its whole baseline covered.

## Features (`features/`)
- `build_features(store, cfg, as_of_times, …)` → one row per (ticker, as_of), columns
  `<window>_<feature>` for windows `features.windows_hours` (1h, 1d, 5d = one calendar week),
  each over (T − w, T]. Grid: each session close − `decision_lag_minutes` (or open + lag).
- Events: volume from all qualified links (same link policy as scoring) fanned out to all share
  classes; LLM/LM/FinBERT from story founders. Availability: items at `tradable_at`; LLM
  scores at `tradable_at` (backfill) or max(tradable_at, scored_at) (live); baselines instant.
- LLM sentiment aggregates skip relevance < `features.min_relevance`; `llm_coverage` = share of
  founder events in the window with a score (refusals etc. show up here).
- Loads via `items_as_of(T_max)` then slices per T. Tests: a frozen-store test rebuilds the
  whole pipeline from items tradable by T and requires identical features, with the full store
  built over a multi-T grid (so per-T slicing, not the loader, must hide the future); boundary
  tests at T and T − 1µs; future-perturbation invariance; live scored_at. Mutations (1h
  look-ahead, ignoring scored_at) are caught — keep it that way.
- Fixed dtypes (counts Int64, else Float64) so all-null columns don't change the schema.
- `feature_set_id` = hash(FEATURE_VERSION, features config, link policy, LLM model + prompt hash,
  LM version, FinBERT model); every built set is recorded in `experiments`.
- Baselines (`features/baselines.py`): LM tone (pos − neg)/(pos + neg) with negation rule,
  removed words excluded; current dictionary for all dates (small look-ahead for words added
  after 2009 — irrelevant for 2024+ data). FinBERT optional (`features.finbert: true`,
  `uv sync --extra finbert`). Both document-level, computed in `derive` for story founders,
  keyed by (item_id, text_hash, method, method_version). LM CSV lives in `data/ref/lm/`
  (free for academic use, not committed); tests use a 34-word excerpt fixture.

## Embeddings (`features/embeddings.py`)
- fastembed BAAI/bge-small-en-v1.5 (local ONNX, cached in `data/ref/models`), vectors for
  story founders in `derive`. Novelty = 1 − max cosine sim to the ticker's strictly earlier
  stories within 30 days (null if the look-back isn't covered). Tests use `HashEmbedder`.

## Evaluation (`eval/`)
- Prices (`eval/prices.py`): Tradier daily bars are split-adjusted, NOT dividend-adjusted;
  dividends endpoint amounts are split-adjusted too → total returns add dividends on ex-dates.
  Intraday history is only 20–40 sessions, so only daily horizons are testable. Cache in
  `data/ref/prices/`. Token env var: TRADIER_TOKEN or TRADIER_API_TOKEN.
- Targets (`eval/targets.py`): decision 15:50 ET (= feature as-of = NYSE MOC cutoff). Entry
  `close`: close[i] → close[i+h]; `next_open`: open[i+1] → open[i+1+h]. Dividends count if held
  over the ex-date. Adjusted = minus SPY / sector ETF over the same window. `label_end` = exit.
- Controls use only closes/volumes through i−1 plus today's open (gap); intraday move to 15:50
  is not observable with daily bars (not a leak; just an uncontrolled factor).
- Size buckets: PIT market cap = SEC shares (filed date + 1 day) × previous close; terciles
  within the universe; Berkshire = unknown (custom share tag).
  A shared ticker's shares come only from the CIK that carries it on the date (`market_caps(
  holders=)`). `eval.sample_companies_file` (CSV with `cik`) keeps ticker-days of listed
  companies before prices / sizes are built, so terciles are ranked within that sample.
- CV (`eval/cv.py`): walk-forward (train labels end before the test block) or blocked with
  purge + embargo. Holdout: rows whose decision or label end ≥ `eval.holdout_start` are dropped
  unless `--use-holdout`; holdout looks are counted in `experiments` and warned about.
- Report (`eval/report.py`): univariate pooled rank IC (+ by size bucket) and OOS ridge/LGBM
  on M0 controls / M1 + non-LLM news / M2 + LLM; lift = IC(M2) − IC(M1). Inference: circular
  block bootstrap over *calendar* sessions with block = label length (h+1 close, h+2 open);
  BH at `fdr_q` across all tests of the run. Every eval run is an `experiments` row.
- Bootstrap gotcha (fixed 2026-10-10): blocks over *sampled* news days + non-circular blocks
  made 20-day CIs narrower than the naive SE and produced 5 spurious "discoveries" in the first
  run. `test_block_bootstrap_matches_analytic_se_for_overlapping_labels` guards it.
- Placebo check (shuffled targets): OOS IC centres at −0.01..−0.03 (sd 0.07–0.10), so small
  negative M0 ICs are noise; lifts are differences and cancel this bias.

## Universe (M6, `universe_pit.py`, `universe.mode: sp500_pit`)
- Membership: github fja05680/sp500 (MIT) pinned at `universe.fja_sha` (daily ticker lists,
  last snapshot 2026-08-18); after that, monthly Wikipedia snapshots. CIK, name and GICS sector
  come from monthly revisions of Wikipedia's constituents table (`data/ref/universe/`).
  `newsfeed universe --build` refetches; `newsfeed universe` summarises.
- Spells: (ticker, cik, start, end exclusive). A ticker's CIK on day x = latest Wikipedia
  snapshot ≤ x, else its first snapshot. 18 tickers changed CIK (reorgs, e.g. Disney 2019).
- Ingestion: per-CIK windows = the *ticker's* whole membership window (all its CIKs) widened
  by `ingest_margin_before/after_days` (90/30) — immune to Wikipedia lagging a CIK change.
  Items outside a CIK's window are skipped at backfill; coverage is recorded per window.
- Linking: `name_linking: aliases_only` in PIT mode (filer CIK + aliases; no SEC-name body
  matching across 650 names). Features: rows only while the ticker is a member on the
  decision date (`build_features(member_spans=...)`).
- `PitUniverse.as_universe()` maps each CIK to *all* tickers it ever had (FB and META); the
  membership filter decides which ticker carries a row on a given day.
- Shared tickers (`tickers.TickerHolders`, linker v4, FEATURE_VERSION 2): a ticker two CIKs
  held (IR: Ingersoll-Rand plc/Trane → Gardner Denver 2020-04; BBT: BB&T/Truist → Beacon
  2026-07) is resolved by date. Linking: source tags use the item's own CIK (`meta.cik`: EDGAR
  filer, transcript company), other tags the holder on the publication date (nearest spell
  outside membership), name mentions their own CIK. Fan-out (`load_events`,
  `Context.fan_out` for event studies): CIK c's event on date d reaches shared ticker t only
  if c holds t on d, or c is a member under no ticker on d and c and the holder are never
  members together from d on (re-registrations and Wikipedia's CIK lag: DIS 2019, VIAC
  filed by CBS's CIK, FOX/FOXA 2019–20). Event studies take the event's CIK from the current
  link whose canonical ticker the score is stored under, not the score's own `cik`.

## Prices (M6, `eval/prices.py`)
- `route_prices`: SEC's current map still gives the ticker to one of its CIKs → Tradier
  (`current`); else a current ticker of the same CIK → Tradier under that symbol (`renamed`:
  FB→META, BK→BNY, EQR→VMRK); else Tiingo under the old ticker (`delisted`). A ticker reused
  by an unrelated company is never fetched from Tradier under that ticker. Each route covers
  only its membership window (+45 days); `build_panel` falls back to Tiingo when Tradier has
  < 50% of the window's sessions (e.g. DISCA→WBD: WBD history starts 2022-04).
- Delisted: after the last real bar, up to 25 synthetic sessions at the last close (cash).
  Caveats: bankruptcies' final recovery may be below the last exchange trade; stock-for-stock
  deals ignore the acquirer's returns after the close. Non-current series that don't reach
  back to their window start are dropped (unpriced), not padded.
- Vendor facts (verified 2026-10-10): Tradier has deterministic gaps for some *listed* names
  (NOC none before 2020-08-24, CSX missing 2024-06..2026-06, BEN/TDG/ROK/DG/AIG start late)
  → any Tradier series that starts late or is < 98% dense is replaced by Tiingo's if better.
  Tiingo files a security under its *last* ticker (FRC→FRCB, SIVB→SIVBQ, CDAY→DAY,
  COG→CTRA, DISCA→WBD, HCP/PEAK→DOC); same-CIK tickers and Tiingo name search are tried
  automatically, the rest are `eval.price_overrides` (each verified against a known price).
- Unpriced (no free source): APC, NFX, SCG, STI, INFO, WRK, and
  FOX/FOXA before 2019-03-12 (then 21st Century Fox) — ~11 of ~3700 member ticker-years.
  `scripts/prefetch_prices.py` warms both caches and writes `data/reports/prices-prefetch.csv`.
- Tiingo bars are unadjusted + `divCash`/`splitFactor`; converted to Tradier's convention
  (split-adjusted bars and dividends, no dividend adjustment). Free tier: 50 req/hour, 1000/day,
  500 symbols/month → `eval.tiingo_requests_per_hour: 48`. Cache: `data/ref/prices_tiingo/`.
- Splits: Tradier `/beta/markets/fundamentals/corporate_actions`; Tiingo `splitFactor`.
  Market cap = adj prev close × reported shares × prod(split factors with ex_date ≥
  available_from). Before this fix (M5) pre-split caps were understated by the split ratio.
- Each eval writes `eval-<run>-prices.csv` (source, reason, coverage, last real bar, padding).
- Sector ETF per (ticker, date) from the monthly GICS snapshots (`gics_sector_etfs`; the first
  snapshot also covers earlier dates). Static mode keeps `eval.sector_etfs`.

## Re-parsing
- Items are append-only; `reparse` writes a new row per item with the current parser, copying
  `published_at`, `published_at_raw`, `first_seen_at`, `ingest_mode`, `tradable_at`,
  `tradable_rule` **verbatim** (never recomputed). The view prefers the newer parser_version
  among rows with identical timing. Links follow `text_hash`; stories are rebuilt in full.

## Storage conventions
- `data/lake/items/src=<source>/ym=<YYYY-MM>/part-<run_id>-<seq>-<rand>.parquet`, append-only,
  written to a temp name then atomically renamed. DuckDB view `items` reads them.
- Derived Parquet: `lake/item_tickers/` (append-only parts), `lake/item_story/ym=*/stories.parquet`
  (month files replaced atomically). All are rebuildable from `items`.
- `data/raw/<source>/<native_id>/<file>.gz`: verbatim source documents. Adapters read through
  this cache, so re-parsing never needs to re-download. `raw_json` on each row holds source
  metadata (submissions row or feed entry, SGML header, index listing; vendor record).
- `data/newsfeed.duckdb`: operational tables (`runs`, `failures`, `alerts`), opened per
  operation with lock retry. Parquet is read via an in-memory DuckDB (no file lock), so a
  `collect` loop and a `backfill` can run at the same time (verified live).
- Windows: `os.replace` onto a file another process is reading can fail; `write_table_atomic`
  retries.
- `item_id = sha256("<source>:<native_id>")[:32]`, deterministic.
- `text_hash` (sha256 hex of title + "\n" + body, `storage.item_text_hash`) is stored in every
  item row since 2026-10-22; the view reads the column only while the marker
  `lake/items/_text_hash_migrated` exists (derive drops it, and the view computes hashes
  again, if a row without one appears). Empty schema templates are named by a schema hash
  (`lake/_empty_<name>_<hash8>.parquet`) so a schema change never replaces a file in use.
- Every run records `run_id`, `config_hash` (non-secret, path-independent), git SHA, versions.
- Archive (moved off C: 2026-10-14, see `D:\sentiq-archive\README.md`): the defeatbeta pin
  860d42ac253f.parquet (transcripts backfill version), full SEC companyfacts JSON (the
  project keeps slim copies with only the three share-count tags; verified identical share
  histories), the fastembed model, M6 run logs. The v1 transcript backup and `data/configs/`
  (copies of `config/variants/`) were deleted. `data/raw` stays: re-parsing and live
  collection use it.
- Bump `PARSER_VERSION` in an adapter when its parsing output changes.

## Code conventions
- Python 3.11+, type hints everywhere, pydantic models with `extra="forbid"`, config-driven
  (`config/default.yaml`). Secrets only in `.env` (gitignored), see `.env.example`.
- Source adapters implement `ingest.base.SourceAdapter` (`backfill`, `poll(catch_up=)`,
  `last_activity_at`), produce `RawItem`, and never compute `tradable_at` themselves.
- HTTP goes through `ingest.http.HttpClient` (rate limiter + tenacity retries on 429/5xx/transport).
- Tests use recorded fixtures under `tests/fixtures/` replayed via `httpx.MockTransport`; no
  network. Clocks, sleeps and rate limiters are injectable for determinism.
- Ruff line length 100. Shell heredocs mangle escapes: a `\u` escape became a literal character,
  and a regex `\b` became a backspace byte that silently broke matching. Use the Edit/Write tools
  for regexes, `\N{NAME}` for non-ASCII, and keep `tests/test_hygiene.py` passing.

## Decisions log
- 2026-10-08: backfill `tradable_at` = published + per-source lag (EDGAR 60s, news 300s).
- 2026-10-08: no news vendor yet → news adapter built against fixtures (`tests/fixtures/news`).
- 2026-10-08: price data for M5 = **Tradier** (token via `TRADIER_TOKEN`).
- 2026-10-08 (M2): outage detection uses market-wide feed activity, not universe items.
- 2026-10-08 (M2): stories never merge retroactively (PIT); n_outlets is computed as of T.
- 2026-10-09 (M3): scoring model `claude-haiku-5-5` (effort low, adaptive thinking),
  validation `claude-sonnet-5-5`.
- 2026-10-09 (M3): links scored = source/exchange/cashtag/title + body-name with ≥2 mentions
  (revisit after looking at relevance labels).
- 2026-10-09 (M3): structured outputs (`output_config.format`) instead of forced tool use.
- 2026-10-09 (M3): sampled scores (temperature 0 unavailable) + replicate noise study.
- 2026-10-09 (M3): masking covers names, tickers, products, people, places (not dates).
- 2026-10-09 (M3): EDGAR parser v2 fixes table-of-contents filings (20/252 items had truncated
  or TOC-only bodies); items re-parsed with timing preserved.
- 2026-10-10 (M3 studies, n = 150/200/60): re-draw noise floor sentiment r 0.989 (MAE 0.020);
  masked vs unmasked r 0.939 (MAE 0.053, mean diff 0.000); Sonnet vs Haiku r 0.915 (Haiku
  +0.04 more positive). Novelty is the noisiest field (kappa 0.69 re-draw, 0.18 vs Sonnet).
- 2026-10-10 (M5): grid = entries {close, next_open} × horizons {1,2,5,10,20} sessions ×
  {market, sector}-adjusted; holdout from 2026-07-01 (never evaluated yet); sample = news days.
- 2026-10-10 (M5, eval 2b0709, pre-holdout, ~175 OOS rows/cell, ~120 decision days): no
  univariate IC or LLM lift survives BH (q 0.10) out of 200 tests. LLM sentiment IC is negative
  at 1–2 day horizons (≈ −0.2, reversal after the move) but not significant. Power is the
  binding constraint: 10 tickers, 8-Ks only.
- 2026-10-10 (M4): windows 1h/1d/5d(=168h) wall-clock; LLM aggregates exclude 'passing';
  features null outside coverage. Feature set 58e14e54d4af was built before coverage gating
  (volume_z wrong in early 2025) — superseded by 95e2118e52e1; both count as tried variants.
- 2026-10-10 (M6): scale to the PIT S&P 500 from 2019-01-01 (fja05680/sp500 + Wikipedia);
  keep the full entry × horizon × adjustment grid; delisted prices from Tiingo (free tier).
- 2026-10-10 (M6): full EDGAR backfill = 651 CIKs, ~48k 8-Ks; ~5–6 SEC requests per filing at
  8 req/s → ~15–17 h. Don't run other SEC-heavy jobs (companyfacts for eval) concurrently.
  Actual: 53,050 8-Ks in ~12 h, 0 failures. Embedding derive is the slow part (bge-small on
  CPU, ~1–3 chunks/s × ~355k 300-word chunks, single write at the end): left running.
- 2026-10-11 (M6): batch scoring 55,493 requests (7 batches, byte-capped), done in ~25 min,
  $15.91 (55,471 ok, 22 max_tokens). Feature set 8990ee7a9775 (embeddings off, config
  `config/variants/sp500_noemb.yaml`): 984,567 rows, 1,954 sessions, ~504 members/day.
- 2026-10-11 (M6, eval e1a1af, pre-holdout, ~52k news ticker-days, 1,878 sessions, 659
  tickers): no BH discovery out of 180 tests. LLM sentiment univariate IC is small and
  positive for `close` entry (≈ +0.01–0.016 at 1–2d; best p 0.01, sector-adj), ≈ 0 for
  `next_open` (the effect, if any, is overnight), stronger in the small tercile (≈ +0.02 vs
  +0.004 large). LLM lift over controls + LM/volume: |lift| ≤ 0.01 IC, none significant. The
  M5 negative 1–2d IC (10 tickers) did not replicate — it was noise.
- 2026-10-11 PRE-REGISTERED (before running) — follow-up tests, run one at a time, each a new
  eval config (all count as tried variants):
  1. **Earnings-only**: `eval.sample_event_types: [earnings]` (ticker-days with ≥1 LLM
     event_type=earnings founder in the 1d window), feature set 8990ee7a9775, same grid/models.
     Primary: `1d_llm_sent_cwmean` IC > 0 at close entry, h ∈ {1, 2}, market-adjusted.
     After-close releases become tradable at the next open → this is post-announcement drift
     from the first close after tradability, not the announcement reaction.
  2. Size-stratified (small tercile), 3. novelty/embeddings set, 4. news vendor — each
     pre-registered here before it runs.
- 2026-10-11 RESULT test 1 (eval a82bca, eval config f6fefba49188; ~15.7k earnings ticker-days,
  1,544 sessions, 653 tickers): primary `1d_llm_sent_cwmean` close/market IC h1 +0.018
  (p 0.096), h2 +0.032 (CI [+0.006, +0.056], p 0.018; ×2 primary cells = 0.036). No BH
  discovery across the run's 180 tests (min p 0.002 vs first BH threshold 0.00056). Sentiment
  IC ≈ +0.03 at close/2–10d (both adjustments), ≈ half that at next_open → part of the drift is
  overnight. LM tone is *negative* on the same sample (−0.01..−0.02). LLM lift over M1 small
  (+0.005..+0.014; best p 0.010). By size: mid/large ≈ +0.03..+0.046, small ≈ +0.01..+0.02 —
  the opposite of the full-sample size pattern.
- 2026-10-11 PRE-REGISTERED test 2 (size): `eval.sample_size_buckets: [small]` on the full news
  sample (not earnings-only), feature set 8990ee7a9775, same grid/models. Primary:
  `1d_llm_sent_cwmean` IC > 0 at close entry, h ∈ {1, 2}, market-adjusted. Buckets are PIT
  terciles of mcap among all index members on each date (`market_caps`).
- 2026-10-12 RESULT test 2 (eval aea12f, config 33cda6f54b63; ~17.2k small-tercile news
  ticker-days, 372 tickers): primary FAILS — close/market IC h1 +0.013 (p 0.26), h2 +0.017
  (p 0.17). Sector-adjusted h1 +0.024 (p 0.03) is not a primary cell. No BH discovery (best
  lift p 0.002, close/2 sector lgbm). The full-sample small-cap hint does not hold up.
- 2026-10-12 PRE-REGISTERED test 3 (novelty): embeddings done (51,915 founder vectors,
  bge-small, full documents; derive took ~24 h on CPU). New feature set = default config
  (embeddings on), full news sample, same grid/models. Primary: rank IC of
  `1d_llm_sent_x_novelty` (= `1d_llm_sent_cwmean` × `1d_emb_novelty_mean`, `add_derived`)
  > 0 at close entry, h ∈ {1, 2}, market-adjusted. Novelty is null when its 30-day look-back
  isn't covered, so the first month has no interaction values.
- 2026-10-12 RESULT test 3 (feature set c35f16b5bccb rebuilt, eval 9909b6, config
  ec5249afad6f, 220 tests): primary FAILS — `1d_llm_sent_x_novelty` close/market IC h1
  +0.006 (p 0.39), h2 +0.013 (p 0.084), i.e. no better than sentiment alone (+0.007 / +0.013).
  Novelty alone ≈ +0.003..+0.008. No BH discovery (best lift p 0.004, next_open/20 sector).
- 2026-10-12 BUG (fixed): `feature_set_id` did not include the universe, so the S&P 500
  embeddings build reused the 12-ticker M5 id c35f16b5bccb. Reads keep the latest build per
  (ticker, as_of) and all 984,567 rows came from the new build, so eval 9909b6 is valid; the
  M5 rows are shadowed. Ids now hash `cfg.universe` + the PIT membership table.
- 2026-10-12 HOLDOUT PLAN (user: wait & collect; holdout NOT looked at). Holdout so far has
  533 earnings ticker-days / 58 sessions (≈ one season; ~530 per quarter) → ~15–20% power
  for IC 0.03, so it is not spent yet. PRE-REGISTERED confirmatory test, ONE look only:
  earnings sample (`sample_event_types: [earnings]`), `1d_llm_sent_cwmean`, close entry,
  h = 2, market-adjusted; pass = IC > 0 with one-sided bootstrap p < 0.05 (two-sided p < 0.10).
  Same feature config / link policy / Haiku 5.5 prompt 6108c555090fa4b3 (if the model is
  retired, the test is re-planned, not silently switched). Look date: first run on or after
  **2027-08-31** (after the Q2-2027 season, expected n ≈ 2,600, power still only ~40%); not
  earlier, regardless of interim results. The other 179 cells are reported as exploratory.
- 2026-10-12: live collection for the holdout: `scoring.live_in_collect: true` (≈ $0.50/month,
  live features need scores at `scored_at`), `collect.interval_seconds: 120` = period of the
  Windows scheduled task running `collect --once` (live coverage needs ok polls ≤ 3 intervals
  apart). The holdout from 2026-07-01 to 2026-10-10 is backfill-rule data; later is live-rule.
- 2026-10-12: run live collection in ONE labelled console window, `scripts\collect_window.cmd`
  (title "sentiq - COLLECTING 8-Ks", one `collect --once` per 120 s, `[FAILED]`/`[UNHEALTHY]`
  appended to the title), not a 2-minute scheduled task (that flashes a console window every
  run). EDGAR silence on US federal holidays (`timeutil.edgar_closed_dates`: NYSE open, EDGAR
  closed — Columbus/Veterans Day) no longer raises `silent_feed`; found live on 2026-10-12.
- 2026-10-12 test 4 vendor: Massive (ex-Polygon) `/v2/reference/news`, free Basic key (2 years
  of history, 5 req/min). WRDS/RavenPack not available (alumni). Tiingo News: 3 months only.
  Measured: ~170–250 articles/day market-wide, ~75–105/day tagged with S&P 500 tickers; mostly
  Motley Fool, GlobeNewswire (incl. law-firm notices), Benzinga, Investing.com — no Reuters/DJ.
  Text = title + `description` (a machine-written summary; no body). Only `published_utc`
  (minute precision), no vendor first-seen time. Massive's per-ticker `insights` sentiment is
  dropped at ingest (look-ahead risk). Config variants used by tests live in `config/variants/`.
- 2026-10-12 PRE-REGISTERED test 4 (vendor news): `config/variants/news_massive.yaml`
  (features.sources = coverage_sources = [news_api], embeddings off), backfill 2024-10-13 →
  2026-10-12, Haiku 5.5 prompt 6108c555090fa4b3 on title + summary, news sample = ticker-days
  with ≥1 vendor-news story in 1d, pre-holdout only. Primary: `1d_llm_sent_cwmean` IC > 0 at
  close entry, h ∈ {1, 2}, market-adjusted. Timing: backfill rule published + 300 s → session.
  If the primary passes, pre-planned robustness checks: (a) longer lag (published + 1 h) and
  (b) headline-only scoring (rules out hindsight in vendor summaries) before any holdout use.
- 2026-10-12 LEAKAGE (user question): Haiku 5.5's training data very likely covers most or all
  of the pre-holdout period, so the model may "remember" outcomes; that bias looks exactly like
  positive IC. All pre-holdout ICs are upper bounds; the holdout (after the training cutoff,
  especially the live part) is the clean test. Masking (names/tickers/products/people/places;
  dates and numbers stay) reduces but cannot remove recall.
- 2026-10-12 PRE-REGISTERED leakage check A (earnings, before scoring): masked rescore of the
  pre-holdout earnings founders (`score --masked --event-types earnings --end 2026-07-01`),
  masked feature set (`features.llm_masked: true`). On the identical rows of the test-1 earnings
  sample, compare IC(masked) vs IC(unmasked) of `1d_llm_sent_cwmean`, primary cell close/2/
  market, paired block bootstrap of the difference. Reading: masked IC keeps ≥ half of the
  unmasked IC and the difference CI covers 0 → no evidence that recall drives test 1; masked IC
  ≈ 0 with the difference CI excluding 0 → test 1 is likely recall, not reading.
- 2026-10-12 AMENDED test 4 (before any scoring or outcomes): score news founders unmasked and
  masked; the **masked** feature set is primary (same primary cells), unmasked is secondary.
- 2026-10-12 RESULT leakage check A (masked rescore 16,210 requests, $8.11; masked feature set
  ba818990bf17; `newsfeed leakage` run 73e752, 15,720 identical rows): primary close/2/market
  IC unmasked +0.032, masked +0.033, diff +0.000 [−0.005, +0.006], p 0.87 → by the
  pre-registered reading, no evidence that recall drives test 1. Masked/unmasked sentiment
  correlate 0.94. Longer horizons (10–20d) show small consistent negative diffs (−0.003 to
  −0.005, p ≈ 0.06–0.13): at most mild recall there. Limits: dates and numbers stay visible, so
  recall through them is not tested; the holdout remains the clean test. The unmasked IC
  reproduces test 1 exactly (eval-inputs refactor check).
- 2026-10-12 RESULT test 4 (vendor news; scoring 112,698 unmasked + 112,959 masked requests,
  $12.05; feature sets masked 57330b614405 / unmasked 9fb97ec0eadc; evals 3ee8cf / af6e68;
  ~38k news ticker-days, 426 sessions, 539 tickers, 2024-10-15 → 2026-06-29): primary FAILS —
  masked `1d_llm_sent_cwmean` close/market IC h1 +0.002 (p 0.81), h2 +0.003 (p 0.72); unmasked
  −0.000 / +0.003. No BH discovery in either run (best univariate p ≈ 0.09). The conditional
  robustness checks (longer lag, headline-only) are not needed. Caveat: Massive's feed is
  Motley Fool / GlobeNewswire / Benzinga / Investing.com headlines + machine summaries, not a
  real-time wire, so this is a null for that feed, not for news in general.
- 2026-10-12 Test-4 data profile (user asked about cleaning/categories): of 113k scored news
  pairs 60% are 'passing' mentions, 35% event_type macro, 34% other; Motley Fool = 54%; 15% of
  articles tag ≥4 tickers; ~6.6% of titles are law-firm class-action solicitations (almost all
  GlobeNewswire), plus "Market Size … by 2035" research releases. Test 4 pooled all of it.
- 2026-10-12 PRE-REGISTERED test 4b (confirmatory, cleaned news; no new LLM cost):
  `config/variants/news_clean_masked.yaml` = test-4 masked set + `llm_event_types`
  [analyst_action, product, earnings, legal_regulatory, m&a, guidance] (relevance ≥ secondary
  as always) + `exclude_title_regex` (law firms, market-research releases) + `eval.sample: llm`
  (days with ≥1 qualifying LLM event). Primary: masked `1d_llm_sent_cwmean` IC > 0 at close,
  h ∈ {1, 2}, market-adjusted. Robustness checks (lag, headline-only) only if it passes.
- 2026-10-12 PRE-REGISTERED tier 2 (EXPLORATORY, `newsfeed explore-types`): per event type on
  "pure" samples (all qualifying LLM events in the 1d window of that type), news = test-4b
  feature set (masked) × [analyst_action, product, earnings, legal_regulatory, m&a, guidance],
  8-K = 8990ee7a9775 (unmasked; only earnings has a masked rescore) × [earnings, guidance, m&a,
  legal_regulatory, product, other]; cells close/1/market and close/2/market → 24 tests, one BH
  (q 0.10). Survivors are candidates for live/holdout confirmation only, not findings.
- 2026-10-12 RESULT test 4b (cleaned news, masked; feature set 237fddb5e2f7, eval faee2b;
  ~12.1k ticker-days, 425 sessions, 512 tickers): primary FAILS — close/market IC h1 −0.001
  (p 0.99), h2 +0.003 (p 0.75). No BH discovery (180 tests). Not pre-registered, noted only:
  20d IC +0.039 (close/market p 0.004; LM tone +0.029, p 0.27).
- 2026-10-12 RESULT tier 2 (explore-types 86a94c, 24 tests): no BH survivor. News: every type
  ≈ 0 except analyst_action (+0.020 / +0.027, p 0.29 / 0.15). 8-K: earnings +0.019 / +0.031
  (p 0.09 / 0.03, = test 1), guidance +0.037 / +0.078 (n 1,406; p 0.31 / 0.03), m&a, legal,
  product ≈ 0, other (26.7k rows) +0.007 / +0.005 — the full-sample 8-K IC comes from
  earnings + guidance. Candidates only (8-K guidance), not findings.
- 2026-10-12 Categorisation notes: event_type and relevance are Haiku labels from the same
  scoring call (definitions in `scoring/prompts/score_v1.md`; "results + guidance together →
  earnings"). Not human-validated. Spot checks: 8-K guidance = outlook raises/cuts/withdrawals,
  pre-announcements, investor-day targets (some also contain results). News analyst_action is
  mostly Motley Fool / Zacks "which stock is a better buy" pieces, not broker rating changes.
- 2026-10-12 HOLDOUT PLAN AMENDED (holdout still unseen; user decision): two pre-registered
  hypotheses at the same single look (on/after 2027-08-31), α split by Bonferroni:
  **H1 earnings** — unchanged definition (test-1 sample, `1d_llm_sent_cwmean`, close/2/market),
  pass = IC > 0 with one-sided p < 0.025 (two-sided p < 0.05; was one-sided 0.05).
  **H2 guidance** — `config/variants/sp500_noemb_guidance.yaml` (pure-guidance sample:
  all qualifying LLM events in the 1d window are 8-K guidance; unmasked, same feature config as
  test 1), `1d_llm_sent_cwmean`, close/2/market, pass = IC > 0 with one-sided p < 0.025. H2 was
  found by exploration (pre-holdout IC +0.078, n 1,411 — likely inflated by selection), so its
  holdout test is the first real test. Expected holdout n ≈ 210 (≈188/yr; 38 so far) → power
  roughly 20% even if the true IC were 0.078.
- 2026-10-12 Hand-labelling: private artifact "News Label Desk" (claude.ai/artifact/
  7ptLUVXwLY4oxSHYEZxVdb), 200 news pairs stratified 25 per model event type (seed 2026,
  `scripts/make_label_sample.py`), blind; answer key `data/labeling/news_sample_v1_key.csv`.
  Labels land in the artifact's db collection `labels`.
- 2026-10-12 PRE-REGISTERED (EXPLORATORY) text clusters, `newsfeed cluster-explore` with
  `config/variants/news_massive_masked.yaml`: news founders, title + summary, TF-IDF (1–2-grams,
  min_df 5, max_df 0.5) → SVD 100 → k-means k = 25, seed 7, fitted on pre-holdout documents;
  events = masked LLM scores with relevance ≥ secondary, dated to the first decision at or after
  tradable_at, fanned out to the member ticker; per-cluster IC at close/1 and close/2 market;
  one BH across ≤ 50 tests. Candidates only.
- 2026-10-12 RESULT text clusters (run 01c43f, 50 tests): no BH survivor (smallest p 0.010 vs
  first threshold 0.002). Clusters are interpretable themes — ETFs, 13F stake changes,
  market-research releases, "article discusses" listicles, two law-firm clusters, IPOs/deals,
  dividends, AI press releases, generic stock picks, Tesla, Lilly, Nvidia, biotech trials, big
  tech AI, earnings recaps, Buffett, dividend declarations, data centres, quantum, oil/market,
  tariffs, analyst-opinion pieces. Largest (nominal) ICs: law-firm Rosen cluster +0.121 at 1d
  (p 0.010, n 534), IPO/deals +0.062 at 2d (p 0.010), biotech trials −0.101 at 2d (p 0.026),
  tariffs −0.094 at 2d (p 0.038); all within what 50 tests produce by chance.
- 2026-10-13 Transcripts source (`ingest/transcripts.py`, `sources.transcripts`): defeatbeta
  `stock_earning_call_transcripts`, pinned commit 860d42a, local copy in `data/ref/defeatbeta/`.
  12,415 S&P 500 calls 2019 → 2026-10 (11,873 after merging share-class duplicates); 1,419 hit
  the 16k-token cap. Date-only timing → published = end of call date (NY), tradable next open
  (all 09:30). Linking: `universe.source_only_linking: [transcripts]` (own company only).
  Relink now streams items on its own cursor (bodies exceeded a 2 GB Arrow buffer; writing on
  the reading connection had ended the stream after one batch).
- 2026-10-13 PRE-REGISTERED test 5 (earnings calls, before scoring): score transcript founders
  unmasked and masked (Haiku 5.5, prompt 6108c555090fa4b3, doc type "earnings call
  transcript"); feature sets `config/variants/transcripts_masked.yaml` (PRIMARY) and
  `transcripts_unmasked.yaml` (features.sources = coverage_sources = [transcripts], embeddings
  off, `eval.sample: llm`), 2019-01-01 → 2026-10-10, pre-holdout eval. Primary: masked
  `1d_llm_sent_cwmean` IC > 0 at close entry, h ∈ {1, 2}, market-adjusted (decision = first
  15:50 after the 09:30 open following the call, i.e. the day after the call). Secondary 5b
  (incremental over the press release): on the primary rows, partial rank IC = Spearman of the
  return with the residual of rank(transcript sentiment) regressed on rank(8-K
  `5d_llm_sent_cwmean`, feature set 8990ee7a9775, same ticker/as_of); same cells, block
  bootstrap. Robustness (only if the primary passes): headline-free check not applicable;
  instead Q&A-only text vs prepared remarks.
- 2026-10-13 SHARED TICKERS (found by the scoring duplicate check): 17 universe tickers belong
  to two CIKs. Most are re-registrations of one company (DIS, CI, MDT, AVGO, BLK, XOM, XRX,
  APA, BG, …); IR (old Ingersoll-Rand plc → TT vs Gardner Denver → IR from 2020-04) and
  FOX/FOXA (21st Century Fox vs Fox Corp) are different companies. The linker's ticker→CIK
  lookup is ambiguous for them. Fixes: (1) transcripts parser v2 tags a call with ticker T only
  if T's membership spell on the call date belongs to the same CIK or to a predecessor CIK
  with no current ticker (5 Gardner Denver 2019 calls dropped, 26 IR tags removed from them and
  from TT's post-2020 calls); (2) linker v3 takes `source_cik` for source tags (transcripts
  pass `meta.cik`); (3) `candidate_pairs` skips duplicate (item, canonical ticker) pairs with
  a warning; (4) relink also redoes items whose links predate their stored row; (5)
  `derive --relink-source <src>` forces a fresh link batch (needed once: a collector cycle had
  relinked the v1 rows under linker v3 while they were being replaced). Lesson: don't move
  lake files while a collector process is running. 8-K and news links are unchanged.
- 2026-10-13 RESULT test 5 (transcripts; scoring 11,871 + 11,853 requests, $20.40; feature
  sets masked 09557d983019 / unmasked b695ae2d4c10; evals a92fbd / 9b6eb3; ~11.3k call-days,
  1,130 sessions, 565 tickers). Primary (masked) close/market IC h1 +0.029 (CI [+0.004,
  +0.057], p 0.026), h2 +0.035 (CI [+0.004, +0.067], p 0.024) → passes nominally (×2 for the
  two primary cells: 0.052 / 0.048). Unmasked +0.029 / +0.031 (p 0.024 / 0.054): masking does
  not lower it. LM tone negative again (−0.01..−0.03). Masked run: first BH discoveries of the
  project, both LightGBM lifts (M2 − M1) — close/20/market +0.016 and next_open/1/sector
  +0.019, bootstrap p "0.000" = < 1/1000, at the 1000-rep resolution limit vs the first BH
  threshold 0.00056 → needs more reps before it counts; not in the unmasked run.
  Test 5b partial IC (transcript sentiment given the 8-K `5d_llm_sent_cwmean`, 11,182 rows):
  h1 +0.012 (p 0.30), h2 +0.015 (p 0.21); on the same rows the 8-K sentiment alone has IC
  +0.031 / +0.037 → the call mostly repeats the press release; no significant increment.
- 2026-10-13 defeatbeta latency: the HF repo keeps no history (single squashed commit "Compact
  finance data history <date>", ~05:29 UTC daily), so past arrival times can't be
  reconstructed. Forward: collector checks hourly (`sources.transcripts.catch_up_every_minutes:
  60`), `newsfeed transcripts-latency` reports hours from the Item 2.02 8-K to first_seen and
  the share in hand by the next open / next 15:50 decision (Q3 season from 2026-10-14).
- 2026-10-13 RESULT delay sensitivity (masked transcripts, event-level, run 8969bd): close/
  market IC h1/h2 at +0 sessions +0.030 / +0.035 (reproduces test 5), +1: +0.018 / +0.017
  (p 0.16 / 0.24), +2: +0.014 / +0.023, +5: +0.010 / +0.016. About half the signal is gone if
  the call is usable one session later than assumed → a source that lags a day loses most of
  the significant part.
- 2026-10-13 CORRECTION: test 5's two "BH discoveries" (masked LightGBM lifts) were a
  bootstrap-resolution artefact: with 1,000 reps they had p = 0, below any BH threshold. Rerun
  at 10,000 reps (configs `transcripts_masked_boot_*`): close/20/market lift +0.016, p 0.0016;
  next_open/1/sector lift +0.019, p 0.005 → BH over the run's 180 tests with these p: no
  discovery. Fix: `boot_summary` uses (k + 1)/(B + 1) (p is never 0; floor 2/(B+1)), and each
  report states whether the floor is below the first BH threshold q/n (1,000 reps over 180
  tests is not: cells at the floor need ≥ 3,600 reps). Use ≥ 10,000 reps for the holdout look.
- 2026-10-13 RESULT delay sensitivity, earnings 8-Ks (event-level; unmasked / masked): close/
  market IC h1/h2 at +0 sessions +0.020 / +0.031 (reproduces test 1), +1: +0.029 / +0.031
  (p 0.016 / 0.036), +2: +0.021 / +0.020 (p ≈ 0.09 / 0.14), +5: +0.023 / +0.013; masked the
  same. The release-based signal holds for ~1–2 sessions, then fades. Transcript delay 0 is
  already ~1 session after the release (date-only timing), so the transcript curve is this
  curve shifted: it drops once it passes ~2 sessions after the release. Conclusion: what
  matters is reading the release within a session or two; the 8-K arrives within minutes via
  EDGAR (live collector + live scoring), so live call transcription would add little.
- 2026-10-14 PRE-REGISTERED test 5 robustness (owed: the test-5 primary passed nominally) —
  Q&A vs prepared remarks, before any backfill/scoring. Section views of each call from the
  pin (D:\sentiq-archive\defeatbeta_pin\860d42ac253f.parquet): sources `transcripts_qa` /
  `transcripts_prep`; split at the first paragraph after the opening that says questions start
  now (`transcripts.split_sections`, found in 95.5% of calls; calls without it are skipped);
  each section capped at 16k tokens; same date-only timing; `dedupe.isolated_sources` keeps
  them out of the full call's story. Scored MASKED only (`score --masked --unpaired`), Haiku
  5.5, prompt 6108c555090fa4b3. Feature sets `config/variants/transcripts_{qa,prep}_masked.yaml`.
  Readout: masked `1d_llm_sent_cwmean` IC of each section at close/1 and close/2 market, and
  the paired difference IC(Q&A) − IC(prepared) on identical rows (`newsfeed leakage` used as a
  generic paired comparison: --feature-set prep --masked-set qa). Reading: Q&A carries the
  signal if its IC ≥ the full-call IC and the difference CI excludes 0; otherwise no evidence
  that either section dominates. Descriptive robustness, not a new BH family.
- 2026-10-15 RESULT test 5 robustness (sections: 11,866 items each, 544 calls without a Q&A
  boundary skipped; masked scoring 11,355 + 11,354 requests, $10.59; feature sets Q&A
  a8fa32903f0c / prepared 69b725996572). Identical rows (10,811), close/market IC h1/h2:
  prepared +0.028 / +0.031, Q&A +0.020 / +0.030, diff Q&A − prepared −0.008 (p 0.28) / −0.001
  (p 0.87); vs the full call (10,773 rows, +0.028 / +0.034): Q&A −0.008 / −0.004, n.s. Section
  sentiments correlate 0.68. By the pre-registered reading: no evidence that either section
  dominates; both carry similar signal (Q&A slightly higher at 5–20d, +0.011..+0.016,
  p 0.10–0.20, n.s.). Test 5's signal is not an artefact of one part of the call.
- 2026-10-15 PRE-REGISTERED tests 6–9 (signal families of "Machine Learning for Trading"
  §10.5 that were not yet tested; no LLM cost, existing scores and feature sets only;
  pre-holdout; each run counts as a tried variant):
  6. **LLM earnings surprise** (`newsfeed event-ic`): events = 8-K story founders with LLM
     event_type earnings, relevance ≥ secondary, unmasked Haiku 5.5 prompt 6108c555090fa4b3,
     non-null `surprise_vs_expectations` (≈ 22% of releases: the prompt asks for null unless the
     text compares results with expectations); event-level, dated to the first 15:50 decision
     ≥ tradable_at (as `delay-sensitivity` at delay 0), fanned out to member tickers. Primary:
     rank IC of surprise > 0 at close entry, h ∈ {1, 2}, market-adjusted. Secondary: (a)
     semi-partial IC of surprise given LLM sentiment on the same rows (beyond sentiment?), (b)
     masked surprise, (c) transcript surprise. Exploratory: sentiment IC by materiality (high
     vs medium/low).
  7. **Attention → volatility** (`newsfeed vol-test`): all member ticker-days of feature set
     8990ee7a9775 (8-K attention) where the feature is non-null. Targets, close entry, raw:
     RV_h = sd of daily log close-to-close returns over sessions i+1..i+h, h ∈ {5, 20}, and
     |r| close[i] → close[i+1]. Statistic: partial rank correlation (Pearson of the rank
     residuals of feature and target, each regressed on the ranks of ctl_vol_20d, |ctl_gap|,
     |ctl_ret_1d|, ctl_log_dvol_20d, ctl_volume_ratio), circular block bootstrap over sessions
     (block h + 1). Primary: `1d_n_stories` vs RV5, partial IC > 0. Secondary: `1d_volume_z`,
     `5d_n_stories`, `1d_llm_sent_maxabs` (news days only), targets RV20 and |r1|, and every
     cell again on non-earnings days (`1d_llm_evt_earnings` = 0). Expectation: the primary is
     positive mostly through earnings releases (known event-volatility effect), so the
     non-earnings rows are the informative ones. A pass says attention predicts risk, not
     direction (not a return signal).
  8. **8-K item event study** (`newsfeed item-study`): original 8-Ks (form 8-K, not 8-K/A),
     one event per (member ticker, decision date, item code) from `meta.items`; codes with
     ≥ 100 pre-holdout filings except 9.01 (exhibits): 2.02, 7.01, 8.01, 5.02, 1.01, 5.07, 2.03,
     5.03, 1.02, 2.01, 3.03, 3.02, 2.05, 3.01, 2.06 (15 codes; 4.02 restatements has only 14,
     not tested). Decision = first 15:50 ≥ tradable_at. Statistic: mean abnormal return =
     market-adjusted return minus the same-date equal-weighted mean market-adjusted return of
     all index members (removes the equal- vs cap-weighted drift), close entry, h ∈ {1, 5, 20};
     circular block bootstrap over sessions; two-sided; one BH (q 0.10) over the 45 tests.
     Sector-adjusted abnormal returns reported, not tested. This is drift after the first
     tradable decision, not the announcement reaction.
  9. **ICIR + quintile spreads** (reporting, no new hypothesis): for univariate cells, daily
     cross-sectional rank IC on sessions with ≥ 10 names (mean, sd, ICIR = mean/sd, days) and
     the Q5 − Q1 mean return (quintiles by within-day rank), averaged over days, CIs by
     circular block bootstrap over sessions. Descriptive only, never added to a BH family; the
     pooled IC stays the pre-registered statistic. Reported by `newsfeed ic-detail` for the
     primaries of test 1, test 5 (masked) and H2 guidance (pre-holdout), and in future eval
     reports.
- 2026-10-15 RESULT test 6 (LLM earnings surprise, event-level; runs 6ef6e6 primary, 3cbc44
  semi-partial, 21de45 masked, d5c0ac transcripts, ea04fb materiality; sanity: `--value
  sentiment` run ebe354 reproduces the 8-K earnings delay-0 IC +0.020 / +0.031). Surprise is
  present on 3,504 of 15,938 earnings events. Primary close/market IC h1 +0.033 (p 0.078), h2
  +0.040 (CI [+0.001, +0.075], p 0.044; ×2 primary cells = 0.088) → weak: h2 nominal only.
  (a) Beyond sentiment: semi-partial IC −0.011 / −0.015 (p 0.52 / 0.35); on the same rows
  sentiment alone has IC +0.047 / +0.060 → surprise adds nothing; sentiment already contains
  it. (b) Masked surprise +0.045 / +0.044 (p 0.006 / 0.018): masking does not lower it. (c)
  Transcript surprise +0.007 / +0.021 (n 6,502, n.s.). Materiality split uninformative: 94% of
  earnings releases are "high" (high +0.018 / +0.029; medium/low n 904, ≈ 0). Not
  pre-registered, noted only: sentiment IC is about twice as large on releases that state a
  comparison with expectations (+0.060 at h2) as on all releases (+0.031) — a candidate
  subgroup, not a finding.
- 2026-10-15 RESULT test 7 (attention → volatility, run e58be9; ~0.93M member ticker-days,
  1,000 reps so p ≥ 0.002): primary FAILS — `1d_n_stories` vs rv_5 partial IC −0.001
  (p 0.64; raw +0.012): once trailing volatility, |gap|, |yesterday's return|, dollar volume
  and volume ratio are controlled, the 8-K count adds nothing. Secondary (no BH family, read
  with care): `1d_volume_z` partial +0.047 (rv_5) / +0.097 (rv_20), same on non-earnings days;
  `5d_n_stories` −0.036 / −0.077; `1d_llm_sent_maxabs` (news days only, n ≈ 47k) +0.026
  (rv_5), +0.048 (|r1|; non-earnings +0.024). Caveat: volume_z = (count − own baseline mean)
  / sd is mostly a *cross-sectional* filing-frequency measure on the ~95% of days with no
  8-K (frequent filers sit below zero), so its sign may reflect who files often rather than
  attention shocks; checking it only on days with an 8-K would separate the two. Strong LLM
  |sentiment| days are followed by bigger moves, as expected for material news.
- 2026-10-15 RESULT test 8 (8-K item event study, run 81e0c0; 15 codes × close/{1,5,20},
  45 market-adjusted tests): no BH discovery (smallest p 0.052: 3.01 delisting notices, 5d,
  −118 bp, n 88). The large codes (2.02 n 15.8k, 8.01 13.3k, 7.01 11.6k, 5.02 9.5k, 1.01 5.1k,
  5.07 4.1k) sit within a few bp of zero at 1–5 days (1.01 −11 bp at 5d, p 0.08). For S&P 500
  members the filing type alone carries no drift after the first tradable decision; whatever
  the market does with the item happens before 15:50 on the first day.
- 2026-10-15 RESULT test 9 (descriptive daily view, `ic-detail`; `1d_llm_sent_cwmean`,
  close/market h1 / h2 / h5). Test 1 earnings (run 817cdc): pooled +0.019 / +0.032 / +0.031;
  only 464 sessions have ≥ 10 earnings names; daily IC +0.011 / +0.012 / +0.011 (all n.s.),
  ICIR ≈ 0.04 per day, Q5 − Q1 +8 / +9 / +1 bp (n.s.). Test 5 transcripts masked (run
  322f51): pooled +0.031 / +0.036 / +0.032; 332 days; daily IC +0.037 (p 0.022) / +0.036
  (p 0.050) / +0.026, ICIR 0.13 / 0.13 / 0.09 per day, Q5 − Q1 +16 / +5 / −3 bp (n.s.). H2
  guidance (run a99584): pooled +0.041 / +0.082 / +0.054, but no session has ≥ 10 guidance
  names, so no daily view. Reading: for earnings 8-Ks most of the pooled IC is not a same-day
  cross-sectional ranking on busy days — either it lives on thin days (< 10 releases) or in the
  between-day component (days with more positive releases are followed by better
  market-adjusted returns); the pooled statistic of H1 stays as pre-registered. Quintile
  spreads are small and noisy everywhere (a few bp per 1–2 days, CIs ±20–40 bp).
- 2026-10-15 (user decision) eval horizons += 60 sessions (default config; variants keep their
  own lists, so earlier eval ids are unchanged). Price windows and post-delisting cash padding
  now scale with the longest horizon (`prices.horizon_days`: 20 → 45 days / 25 sessions as
  before, 60 → 105 days / 65 sessions). Caveat grows with the horizon: delisted names are held
  as cash at the last trade for up to 65 sessions. Cache: a series that stopped > 30 days
  before the end of the window it was fetched for is treated as ended (no refetch for a later
  end).
- 2026-10-15 (user: "that order sounds good") new source `edgar_periodic` = 10-K / 10-Q
  originals (no amendments), primary document only, full visible text (no truncation in
  practice), section offsets in `meta.sections` (10-K items 1, 1A, 7, 7A; 10-Q MD&A "I-2" found
  by its title, risk factors "II-1A"; cross-referenced sections, e.g. banks' MD&A, are
  missing). Same header timing as 8-Ks (backfill lag 60 s). Raw HTML on D:
  (`sources.edgar_periodic.raw_dir`); ingest windows start 400 days before membership so each
  filing has its year-earlier comparison. Excluded from stories; not in `collect.sources`; the
  live scoring hook now plans only `collect.sources` (guard: a 10-K is ~100k tokens). Not added
  to `universe.source_only_linking` (that would change the linker id → full relink); analyses
  use the filer CIK from `meta.cik`.
- 2026-10-16 Collector cycles had slowed from ~30 s (10-12) to ~2 min (each derive step scans
  every stored item: relink 39 s, baselines 35 s, live-scoring plan 29 s, stories 22 s, even
  when nothing was ingested), so poll gaps exceeded the 6-min live-coverage limit more often
  (16 on 10-15). Fixes: the collect loop's derive returns `unchanged` when the item lake
  fingerprint (Parquet count / size / newest mtime + derive inputs) matches the last
  successful derive, and live scoring then runs only after API errors; `dedupe.excluded_
  sources: [edgar_periodic]` keeps 10-K / 10-Q items out of stories (standalone documents;
  their out-of-order backfill would otherwise force a full story recompute — ~8 min — every
  cycle). Manual `derive` and backfills always run in full. Cycles with new 8-Ks still pay the
  ~2-min scan; coverage gaps already recorded stay as they are (gaps are honest nulls).
- 2026-10-15 Infra: Tiingo name searches and 404 (unknown ticker) answers are now cached in
  the price cache (`search/`, meta `not_found`); before, every eval repeated about a dozen
  throttled requests for unpriced names (~25 min, and 429s when runs overlapped).
- 2026-10-16 PRE-REGISTERED test 10 (document change, "Lazy Prices", Cohen-Malloy-Nguyen; no LLM
  cost; written before any similarity was computed). Documents: `edgar_periodic` 10-K / 10-Q
  originals. Pair each filing with the same CIK's filing of the same form whose period of
  report is 300–430 days earlier (10-K vs the prior 10-K; 10-Q vs the same fiscal quarter's
  10-Q a year earlier; closest to 365 days if several); no pair → no event. Text: full visible
  text, lower-cased, words = runs of ≥ 2 letters (numbers dropped), term-frequency vectors.
  Primary measure: cosine similarity of the two term-frequency vectors (high = little change).
  Event = filing dated to the first 15:50 decision ≥ tradable_at, fanned out to the filer's
  member tickers on that date, pre-holdout (label end before 2026-07-01). Primary: event-level
  rank IC of cosine similarity > 0 (non-changers outperform) at close entry, h ∈ {20, 60},
  market-adjusted; reported like earlier tests (nominal p per cell, ×2 for the two cells).
  Secondary (no BH family): sector-adjusted; h ∈ {1, 5, 10}; 10-K and 10-Q separately; Jaccard
  similarity of word sets; section-level cosine for MD&A (10-K item 7 / 10-Q "I-2") and risk
  factors (10-K item 1A) where both filings have the section; semi-partial IC given log market
  cap (stable large firms may change their filings less); the daily view (sessions with ≥ 10
  filings: daily IC, ICIR, Q5 − Q1). Expectation from the paper (monthly portfolios, months of
  drift): a small positive IC that grows with the horizon.
- 2026-10-16 (user decision) LIVE COVERAGE RULE: was "successful polls ≤ 3 intervals (360 s)
  apart"; collect cycles of 2–3 min plus the 120 s pause broke live coverage 34 times since
  10-12 (22 gaps of 6–8 min, 10 of 11–64 min, 2 of 7.8 h / 14.5 h), so no live interval lasted
  24 h and every 1d feature of the live holdout period was null. New rule: a successful poll
  covers [previous successful poll, now] if that is ≤ `collect.coverage_max_gap_minutes` (60)
  AND the poll saw everything since the previous one — the 8-K feed paged back to an entry at
  or before the previous poll (`EdgarAdapter.last_poll_reach`; the feed holds 500 entries ≈
  40 h), or a catch-up sweep ran, or the adapter re-reads its whole dataset (transcripts).
  Items from a gap are still timed by when we first saw them, so nothing becomes earlier.
  Past gaps re-evaluated with `coverage --bridge-live-since 2026-10-12` (adds tagged
  `bridge-*` live rows for gaps ≤ 60 min; recorded rows are never edited). Gaps > 60 min stay.
- 2026-10-16 10-K/10-Q backfill done: 19,294 filings fetched (18,535 distinct items; 0
  failures, 14 truncated above 400k tokens), ~7 h with two processes at 3.5 req/s. The first
  collect cycle that saw a new 8-K afterwards linked the whole 18.5k-item backlog (50 min, then
  18 and 12 min); those cycles ran under the old rule, so live coverage has an 87-min gap on
  10-16 10:03–11:30 UTC (pre-open) that the bridge cannot close (the polls in between were never
  recorded). Quiet collect cycles now take ~13 s.
- 2026-10-16 RESULT test 10 (document change, run a1d37f; 15,976 filings with a year-earlier
  pair, 15.5k member-ticker events, 657 tickers): primary FAILS — cosine similarity close/
  market IC h20 −0.011 (CI [−0.063, +0.048], p 0.69), h60 −0.029 (p 0.33): wrong sign, n.s.
  10-K alone −0.010 / −0.051, 10-Q −0.029 / −0.010; Jaccard, MD&A and risk-factor similarity,
  size-controlled and sector-adjusted versions all ≈ 0 (one secondary cell of ~60 at p < 0.05:
  10-Q risk factors h60 +0.060, p 0.026 — chance level). Daily view: h20 +0.001, h60 +0.020
  (CI [−0.006, +0.046]), Q5 − Q1 −19 / +55 bp, n.s. Caveat on the measure: median cosine is
  0.997 (raw term frequencies are dominated by function words; no stop-word removal or TF-IDF,
  as pre-registered), so the cosine ranks small differences; Jaccard on word sets avoids that
  and is null too. Lazy Prices does not show up in the 2019–2026 S&P 500 (the paper's sample
  ends before publication; the anomaly may have been arbitraged away).
- 2026-10-20 RESULT hand labels vs Haiku 5.5 (news sample v1, 200 pairs, 25 per model event
  type; labels exported from the News Label Desk db to `data/labeling/news_sample_v1_labels.csv`
  (data/ is gitignored, so this file and the artifact db are the only copies);
  `scripts/label_agreement.py`, stratified bootstrap, rates also reweighted to the population's
  model event-type mix). **Sentiment is read well**: Spearman(model sentiment, hand direction)
  +0.886 [+0.850, +0.914], AUC positive vs negative 0.996, 3-class kappa 0.83 with the model
  neutral band |s| ≤ 0.1, one opposite sign (INTU "beat and raise" but the stock fell; the hand
  label followed the price move). Masked: Spearman +0.775, AUC 0.988. **Relevance**: unmasked
  exact 0.885 (kappa 0.88), "≥ secondary" agreement 0.945; masked clearly worse (exact 0.745,
  "≥ secondary" 0.81), so masked feature sets filter on noisier relevance. **Event type**:
  agreement 0.64 (weighted 0.665, kappa 0.59). Precise: other 0.96, legal 0.88, m&a 0.84,
  earnings 0.80. Weak: analyst_action 0.08 (19/25 hand "other", Motley Fool picks citing Wall
  Street targets, no event), guidance 0.48 (10/25 hand "earnings": results + outlook, which the
  prompt itself assigns to earnings), macro 0.48 (11/25 "other": stock-pick lists), product
  0.60. The test-4 null is not explained by misread sentiment; test 4b's type filter kept
  analyst_action, which is almost all non-events. News sample only, so it says nothing about
  8-K labels (H2 guidance); one labeller.
- 2026-10-20 PRE-REGISTERED (descriptive, written before any 8-K hand label) 8-K label check:
  `make_label_sample.py --source edgar --name edgar_8k_sample_v1 --counts guidance=60,earnings=40
  --qualifying` (8-K founders with unmasked model relevance ≥ secondary, published before
  2026-07-01, seed 2026; 99 8-K + one 8-K/A, 52 cut at the 6k-token cap, text = what the model
  saw). Blind desk "8-K Label Desk" (claude.ai/artifact/HXR6qd5UChabPouMDxf6Xb, labels in db
  collection `labels`): has_results, has_outlook (yes/no), event_type, direction, relevance.
  Readouts: (1) precision of model guidance and model earnings vs the hand event type under the
  same rubric; (2) share of model-guidance filings with reported results (has_results = yes),
  i.e. how much of what the model calls guidance is results + outlook, which the rubric assigns
  to earnings; (3) sentiment agreement as in the news check. Reading: H2's definition stays
  frozen; this only describes what its events are. If fewer than half of model-guidance filings
  are outlook-only (has_outlook yes, has_results no), H2 is reported as "8-Ks the model labels
  guidance (mostly results + outlook)", not as guidance-only releases. Sample covers guidance
  founders in general, not only H2's pure-guidance days (a superset). No BH family.
- 2026-10-20 RESULT transcripts-latency, first look (29 live calls, 10-13 → 10-20, early
  reporters, mostly banks): 28 of 29 were first seen before the next 09:30 open after the call
  date (2–8 h after the call day ends, i.e. overnight; defeatbeta's daily compaction runs ~05:30
  UTC), so live tradable_at equals the backfill rule's (next open after the call date) and test
  5's timing assumption holds on this sample. Exception: LW (call 10-06, first seen 10-13).
  Versus the earnings 8-K: median 19.7 h after the release, 18% in hand by the first 15:50
  decision after it (the call is ~1 session behind the release, as delay sensitivity assumed).
  Re-run later in the season (small n, one sector).
- 2026-10-21 New laptop (C:\Users\andre; Seagate back on D:). Preinstalled McAfee throttled
  downloads to ~0.45 MB/s and HF closed the 2.3 GB transcripts response after ~110 MB, so every
  hourly refresh restarted from zero and failed (10-20 calls stuck); removed → ~16 MB/s. Fixes
  kept regardless: `hf_refresh` resumes a dropped download with HTTP Range from
  `<sha12>.parquet.part`, caps each poll at `sources.transcripts.download_minutes_per_poll` (5)
  and resumes on every poll while a part file exists, and checks the LFS sha256 before use.
  Collector cycles with new 8-Ks had grown to 30–40 min: every live-scoring item lookup went
  through the `items` view, which dedupes and hashes the whole 3.3 GB lake (2.1 GB of it 10-K /
  10-Q text) before the id filter. `Store.items_by_id` / `items_relation` filter ids before the
  dedupe window (same rows: the window partitions by item_id) and read only the needed `src=`
  partitions: 5 ids 204 s → 4.2 s. Torch for the finbert extra now comes from the PyTorch cu128
  index (RTX 5060, CUDA 12.8; `uv sync --extra finbert`, plain `uv sync` removes it).
- 2026-10-21 Distillation step 1 (user-approved plan: local student model for (1) free
  rescoring and (2) a recall check — student IC vs teacher IC on the same rows, with each
  period scored only by a model trained on earlier periods, pre-registered before it runs):
  `newsfeed distill-data` → `data/distill/v1/dataset.parquet`, 147,716 pre-holdout unmasked
  Haiku 5.5 pairs (8-K 54k, news 93.6k; text = the exact user turn, 99.86% match the stored
  `user_text_hash`, the rest are the M5 12-ticker names), per-source chronological 70/10/20
  train/val/test, 300 hand-labelled pairs held out as gold. Found while building: 54 8-K pairs
  had a second, Sonnet validation score (now filtered to `scoring.model`). Smoke run
  (ModernBERT-base, 8k news rows, 256 tokens, 1.4 min): vs Haiku on news test sentiment r 0.72,
  relevance 87%, event type 72%; vs hand labels sentiment Spearman 0.71 (Haiku 0.89), event
  type 62.5% (Haiku 64%).
- 2026-10-21 (user decision) NASDAQ-100 EXTRAS: `universe.extra_members` in default.yaml = the
  Nasdaq-100 members (as of 2026-10-21) that are not in the S&P 500 and file 8-Ks: SPCX
  (SpaceX, listed 2026-06-11), ALNY, ALAB (2024-03-20), CRWV (2025-03-28), MELI, MSTR, RKLB
  (from the 2021-08-25 SPAC merger, not the SPAC listing), SHOP (8-Ks only since 2025). NOT
  point-in-time: picked by today's index, members from max(2019-01-01, listing) on —
  survivorship bias, exploratory use only. The seven 6-K filers (ARM, ASML, CCEP, FER, NBIS,
  PDD, TRI) are left out (EDGAR source reads 8-Ks). Added in memory by
  `PitUniverse.load_for` (never written to `sp500_members.parquet`); `UniverseConfig.hashable()`
  and `universe_sig` ignore an empty list, so the frozen S&P 500 variants (H1/H2, tests 1–10)
  keep their samples and ids. Backfills: 569 8-Ks (2018-10 → 2026-10-21, 4 req/s) and 128
  calls from defeatbeta's *current* version (not the test-5 pin), all `backfill` rule; share
  counts fetched. Full relink: 165,139 items, stories recomputed (97 month files) — S&P
  stories can differ only where an item now links an extra. Scoring not run yet (dry-run →
  user OK). News (Massive) not backfilled for the extras.
- 2026-10-21 FEATURE-SET IDS: they hashed the absolute `features.embedding_cache` path, so ids
  depended on the machine (old laptop: C:\Users\Andrew\…); now excluded. Ids also change
  whenever FeaturesConfig gains a field, and 8990ee7a9775 predates the universe joining the
  hash (10-12), so recorded ids are build fingerprints, not reproducible names. Checked
  against the `experiments` records: today's sp500_noemb (H1/H2) and transcripts_masked (test
  5) feature settings equal the recorded ones except fields added later at neutral defaults
  (None / [] / False). The holdout look rebuilds features anyway; it is pinned by config file
  + model + prompt hash.
- 2026-10-21 DERIVE LOCK: a 35-min manual relink outlived `FileLock.stale_after` (30 min); the
  collector broke the lock and started a second full relink (two ~15 GB processes, commit
  63/63.5 GB on this 16 GB laptop). Fix: the holder touches the lock file every
  min(60 s, stale_after/4) from a daemon thread; a killed process still goes stale. RAM is the
  binding constraint until the 32 GB upgrade: run heavy jobs (full derive, training,
  backfill + its derive) one at a time. Distillation trainer now keeps tokens as flat int32
  arrays (Python int lists of 148k documents were paged out and starved the GPU at 17%), reads
  only the selected sources lazily, pre-cuts texts to 8 chars/token and caches tokenization in
  `data/distill/v1/tok_cache/`; GPU memory capped at 92% (Windows spills to system RAM instead
  of raising OOM; 2×2048-token batches = 6k tok/s, 4×2048 thrashed at 1k tok/s).
- 2026-10-22 RESULT distillation step 2 (run `full_v1`: ModernBERT-base, 8-K + news train
  splits = 103,284 rows, 8-Ks cut at 2,048 tokens (Haiku saw ≤ 6k), 1 epoch, 3,072-token
  batches × 10 accumulation, lr 5e-5, 206 min on the RTX 5060; weights
  `data/distill/runs/full_v1/student.pt`). Student vs Haiku on the held-out test periods:
  8-K sentiment r 0.85 (Spearman 0.78), event type 95.7% (macro F1 0.68), relevance 98.9%;
  news sentiment r 0.82 (Spearman 0.71), event type 77.5%, relevance 89.9%. Vs the 200 news
  hand labels: sentiment Spearman 0.77 (Haiku 0.89), event type 65% (Haiku 64%), relevance
  87.5% (Haiku 88.5%). Reading: as good as Haiku on type/relevance, clearly weaker on
  sentiment (below the Sonnet–Haiku r 0.915) — a usable free scorer for exploration, not a
  replacement. The 8-K hand-label comparison is added when that sample is labelled. Step 3
  (walk-forward students for the recall check) is pre-registered before it runs.
- 2026-10-22 Scored the Nasdaq-100 extras' history (+ stragglers): 775 batch requests, all ok,
  $0.28.
- 2026-10-22 (user-approved) STORED TEXT HASH: the `items` view used to hash every body on
  each query that touched `text_hash` (relink, scoring plans, baselines), which made collector
  cycles with new items take up to 30–40 min and ~11–15 GB. Writers now store `text_hash`;
  `newsfeed migrate-text-hash` rewrote all 15,165 existing item files once (the only
  exception to append-only: one added column, every other value unchanged; each file's
  hashes checked against DuckDB's sha256 before the atomic replace; backup of the pre-migration
  lake in `D:\sentiq-archive\lake_items_backup_20261022`). After: whole-lake text_hash query
  4.9 s; 181,897 of 181,909 ok unmasked scores match their item's current hash (the 12 others
  are scores of pre-re-parse text, as before). First attempt crashed replacing
  `_empty_items.parquet` while a collector query had it open → templates are now named by
  schema hash.
- 2026-10-23 LIVE COVERAGE GAP 04:24 → 07:53 ET (~3.5 h, > the 60-min rule, so it stays a gap;
  pre-market; items from it are timed by when we first saw them). Cause: a collector cycle
  spent 3.5 h / 15 GB in the LM-baseline step — `compute_baselines` (and `relink`) selected
  title/body from the `items` view with an id filter DuckDB can't push below the dedupe
  window, so every body in the lake was read and ordered. Both now take two steps: ids via a
  text-free query (stored text_hash), then `items_by_id` for just those. The cycle also
  starved the walk-forward training (0.9 rows/s vs 8): wf1 took 6.2 h, wf2 ~8 h incl. a
  cuBLAS internal error and a checkpoint resume.
- 2026-10-24 Walk-forward students done (`scripts/distill_walkforward.sh`, settings as
  full_v1; student k trained on non-gold rows tradable before cut k, scores [cut k, cut k+1)):
  wf1 < 2021-01 (15,861 rows) → 2021-01..2022-06, wf2 < 2022-07 (26,965) → ..2023-12, wf3
  < 2024-01 (36,807) → ..2025-06, wf4 < 2025-07 (77,064) → ..2026-06; predictions in
  `data/distill/runs/wf*/predictions.parquet`. Out-of-period 8-K sentiment vs Haiku r 0.807 /
  0.797 / 0.835 / 0.867. No returns looked at. Infra lessons: the laptop thermally throttles
  (GPU 85–90 °C, P4) and a CUDA OOM left the driver slow until a reboot; the vendor fan mode
  "Performance" helped; the trainer now saves a final checkpoint before predicting. The
  comparison with returns waits for the pre-registration to be approved.
- 2026-10-24 PRE-REGISTERED (user-approved, written before any student score met a return)
  RECALL CHECK, distillation step 3 (`newsfeed recall-check`, config
  `config/variants/sp500_noemb.yaml` = the S&P 500 universe of test 1, no Nasdaq extras).
  Events: test-1 earnings 8-Ks at event level as in test 6 — 8-K story founders, unmasked
  Haiku 5.5 prompt 6108c555090fa4b3 event_type earnings, relevance ≥ secondary, dated to the
  first 15:50 decision ≥ tradable_at, fanned out to member tickers — restricted to t_use in
  2021-01-01 → 2026-07-01 (the walk-forward students' period). Values on identical events:
  Haiku sentiment vs the walk-forward student's sentiment (wf1–wf4, each scoring only
  documents after its training cutoff); the sample stays defined by Haiku's labels. Primary:
  the paired difference IC(student) − IC(Haiku) at close/2/market (the H1 cell) and each IC,
  circular block bootstrap over sessions, 10,000 reps. Secondary (reported, not tested):
  close/1/market, close/{1,2}/sector, and the same cells for 8-K guidance events. Reading:
  student IC ≥ half of Haiku's and the difference CI covering 0 → the signal is learnable from
  the text by a model that saw no outcomes after its cutoff → no evidence that recall drives
  test 1. Student IC ≈ 0 with the difference CI excluding 0 → ambiguous (recall, or the
  student's weaker reading: out-of-period r 0.80–0.87 with Haiku); not evidence of recall on
  its own. Pre-holdout only; one run.
- 2026-10-24 SMART APP CONTROL (Windows, enforcing since ~14:44 ET) blocks the unsigned
  `.venv\Scripts\newsfeed.exe` launcher uv generates ("An Application Control policy has
  blocked this file", os error 4551; Code Integrity events 3033/3077). The collector failed
  every cycle from 18:44 to 23:17 UTC (~4.5 h, Saturday, EDGAR closed; a recorded live gap).
  Fix without weakening Windows security: `newsfeed/__main__.py`, and everything runs as
  `uv run python -m newsfeed …` (signed python.exe is allowed); `scripts\collect_window.cmd`
  updated. Read every `uv run newsfeed …` in this file as `uv run python -m newsfeed …`.
- 2026-10-24 RESULT recall check (run c4fc80, 10,000 reps; report
  `data/reports/recall-check-20261024T231936Z-c4fc80.md`). Earnings: 11,811 Haiku events in
  2021-01 → 2026-07, 11,706 with a student score. Primary close/2/market (n 11,622): IC Haiku
  +0.025 (p 0.043), student +0.009 (p 0.43), diff −0.016 [−0.030, −0.001], p 0.033;
  corr(Haiku, student) 0.777. By the pre-registered reading: the student keeps < half and the
  difference CI excludes 0 → AMBIGUOUS (recall, or Haiku reads these releases better than the
  student); not evidence of recall on its own. Other earnings cells the same pattern (close/1
  market +0.016 vs +0.003; sector close/1 +0.021 vs +0.011, close/2 +0.029 vs +0.013, diff
  p 0.019). Guidance (n 948): +0.080 vs +0.050, diff −0.030 [−0.079, +0.020] — student keeps
  ~60%, CI covers 0. Not pre-registered, noted only: pure measurement noise at r 0.78 would
  leave ~0.019 of the IC; the student keeps 0.009, so the predictive part sits
  disproportionately in what it doesn't reproduce — consistent with both readings. Together
  with leakage check A (masking didn't lower the IC): pre-holdout ICs remain upper bounds; the
  holdout look (after Haiku's training cutoff, mostly live) stays the clean test; H1/H2
  unchanged.
- 2026-10-26 SMART APP CONTROL, round 2: it now also blocks `.venv\Scripts\python.exe` (and
  every other venv launcher: pytest.exe, …). These are small per-environment executables uv
  generates, so they have no cloud reputation; uv's *base* interpreter
  (`%APPDATA%\uv\python\cpython-3.11.12-windows-x86_64-none\python.exe`, also unsigned but
  widely used) is allowed. Live gap 22:41 UTC 10-26 → 00:03 UTC 10-27 (~1 h 22 min, after the
  close; recorded). Fix, Smart App Control left on: `scripts/nf.py` runs `newsfeed`, any venv
  module (`-m pytest`, `-m ruff`) or a script with the base interpreter after adding the
  venv's site-packages (and exports PYTHONPATH so child processes see them too).
  `collect_window.cmd` and `distill_walkforward.sh` use it; all tests pass that way. If the
  base interpreter ever gets blocked too, the remaining options are a python.org (signed)
  interpreter for the venv, or turning Smart App Control off (user decision; irreversible
  without a Windows reset).
- 2026-10-26 (user decision) Smart App Control turned OFF (Defender antivirus, SmartScreen and
  the firewall stay on). Verified: `uv run python`, `uv run newsfeed`, `uv run pytest` work
  again. `scripts/nf.py` stays as the fallback and the collector window keeps using it.
- 2026-10-27 (user decision) `sources.edgar.silence_alert_minutes` 45 → 120. `silent_feed`
  fired on almost every trading day (1–4×/day, 10-12 → 10-27), always on genuine market-wide
  lulls: e.g. 10-27 the SEC 8-K feed itself had no entry from 09:46 to 10:34 ET after 100+
  pre-open filings; our polls had seen every entry. Our own failures are caught by `stalled` /
  `poll_failing`; `silent_feed` only backstops a frozen SEC feed, for which 2 h is enough.
  Monitoring only — no effect on data, timing or coverage.
- 2026-10-29 RESULT 8-K label check (pre-registered 10-20; `scripts/label_agreement_8k.py`;
  labels exported to `data/labeling/edgar_8k_sample_v1_labels.csv`, committed; one labeller,
  37 of 100 marked unsure, so every readout is also given on the 63 confident ones). (1)
  Precision: model earnings → hand earnings 40/40 (1.00, CI [0.91, 1.00]); model guidance →
  hand guidance 28/60 = 0.47 [0.35, 0.59] (confident 16/32 = 0.50). The other model-guidance
  filings: 17 hand earnings (results + outlook, which the rubric assigns to earnings) and 14
  "other" — conference decks restating *unchanged* guidance (ESS, DD, USB, AIV, DTE, MAA, CI
  with exec changes) and crisis updates whose main event is something else (XOM impairment, CVX
  capex cut, GPS/BBY COVID liquidity actions with guidance withdrawn), mostly marked unsure. (2)
  Model-guidance filings with reported results 18/60 = 0.30; outlook-only 26/60 = 0.43
  [0.32, 0.56] (confident 15/32 = 0.47) → by the pre-registered rule (< half outlook-only) H2 is
  described as "8-Ks the model labels guidance: outlook-only releases about as often as results
  + outlook, plus reaffirmation decks and crisis updates", not as guidance-only releases. On
  the confident labels it is close to an even split. H2's definition stays frozen. (3) Sentiment:
  Haiku vs hand direction Spearman +0.863 (confident +0.889), AUC pos vs neg 0.998 — 8-K tone
  is read as well as news tone. Student full_v1 (never trained on these filings) +0.764, AUC
  0.975. Not pre-registered, noted only: on event type the student matches the hand label more
  often than Haiku (87% vs 68%), but the sample was drawn by Haiku's own labels (60 "guidance"),
  which selects Haiku's errors, so that comparison is biased in the student's favour.
- 2026-10-29 (user decision) 8-K RUBRIC CLARIFICATIONS, `docs/8k_label_rubric.md`: R1 results
  present → earnings; R2 pre-announced / preliminary figures for an ended period are results;
  R3 guidance = new or changed outlook (initiated, raised, lowered, narrowed, withdrawn, new
  multi-year targets), incl. quantitative operating guidance; R4 reaffirmed-unchanged guidance
  alone → other (has_outlook = no); R5 fixed priority results → outlook change → dominant
  remaining event (replaces "dominant event" for these two types); R6 label only visible text.
  Motivated by the 37 unsure labels, where reaffirmations (5 guidance vs 6 other),
  pre-announcements and operating guidance had been labelled both ways. For future labelling
  and any new prompt version only; `score_v1` (frozen), existing scores, H1 and H2 unchanged.
- 2026-10-29 PRE-REGISTERED **H3** (user decisions: S&P 1000; two-stage look; own α), written
  before any S&P 1000 data was collected. An independent replication of H1 on other companies.
  **Universe:** S&P MidCap 400 + SmallCap 600 constituents as of 2026-07-01 (Wikipedia page
  revisions at or before that date), frozen: every company stays in the sample until the end of
  the test (acquired/delisted names stop filing and are priced as delisted); no overlap with the
  S&P 500 or the Nasdaq extras. **Data:** 8-Ks from 2026-07-01 (backfill rule, published + 60 s
  → session, until live collection of these companies starts; live rule afterwards), scored
  unmasked with Haiku 5.5 prompt 6108c555090fa4b3 (if retired: re-planned, not switched);
  features as H1 (`sp500_noemb` feature settings, link policy) on the frozen universe.
  **Test:** H1's definition — earnings sample (`sample_event_types: [earnings]`),
  `1d_llm_sent_cwmean`, close entry, h = 2, market-adjusted (SPY), pooled rank IC, circular
  block bootstrap over sessions, ≥ 10,000 reps; pass = IC > 0 with one-sided p below the
  stage threshold. **Two-stage look** (Lan-DeMets O'Brien-Fleming spending, overall one-sided
  α = 0.025, information fraction ≈ 0.8 at stage 1; thresholds fixed now): stage 1 on/after
  **2027-05-31** (after the Q1-2027 season), pass if one-sided p < **0.012** → stop; else stage
  2 on/after **2027-08-31**, pass if one-sided p < **0.023**. Only rows whose label ends before
  the look date count. **α:** H3 is its own family (one-sided 0.025 overall); H1 and H2 keep
  their thresholds. Planning numbers (assumed, not tested): ~1,000 earnings events per season
  → ~4,000 at stage 1, ~5,000 at stage 2; power ≈ 63% overall at IC 0.03 (≈ 45% to stop at
  stage 1), ≈ 35% at IC 0.02 (S&P 500 small caps showed IC ≈ 0.01–0.02). Other cells reported
  as exploratory; sector-adjusted reported (SPY is a large-cap benchmark for small caps).
- 2026-10-30 (user decision) SHARED-TICKER FIX (found by duplicate-pair warnings while planning
  the S&P 1000 scoring). Links resolved a ticker held by two CIKs to an arbitrary one of them,
  and features / event studies fanned each CIK out to every ticker it ever had, filtered only
  by the ticker's membership. Different companies were mixed: IR ← Trane (Trane kept
  Ingersoll-Rand plc's CIK; from 2020-04 IR is Gardner Denver): 66 Trane 8-Ks, 27 10-K/Qs,
  54 news, 22 calls landed on IR, and Gardner Denver's 74 8-Ks / 26 10-K/Qs on TT, which were
  also scored with Trane named as the target; BBT ↔ Truist/Beacon (H3 extra); 15 CBS 8-Ks on
  VIAB in 2019 (VIAC ambiguity); 27 Truist 10-K/Qs missed TFC. Fix (`TickerHolders`, linker
  v4, FEATURE_VERSION 2; rules under "Universe" above; tests in test_linking/test_features):
  source tags use the item's own CIK, other tags the holder by date, fan-out date-aware.
  Re-registrations (DIS, MDT, CI, AVGO, XOM, APA, …) and Wikipedia's CIK lag (Fox Corp
  2019–20, ViacomCBS filing as CBS) are unchanged. Full relink run 20261030T122659Z-59047f
  (173,455 items, ~55 min, run alone; collector kept polling). Consequences: (1) H1/H2
  definitions unchanged; their holdout rows for IR/TT (and VIAB 2019, pre-holdout) are now
  correct — rows computed differently from the pre-holdout tests 1–10, which ran with the bug
  on ~2 of ~500 tickers (not re-run). (2) Not fixed: scores are keyed (item, canonical
  ticker) and Trane's and Gardner Denver's canonical tickers are both IR, so Gardner Denver
  items keep their cached scores from the Trane-named prompt (~100 8-K/10-K/Q, sentiment
  read from the filing itself), and an item linking both companies gets one score for both
  (same for BBT with Truist/Beacon). Changing canonical tickers would re-key all of Trane's
  scores; left as is. (3) S&P 1000 history scored only after the relink, so Beacon's filings
  are scored under Beacon's name.
- 2026-10-30 H3 data so far: S&P 1000 8-K backfill 2026-04-01 → 10-29 (run
  20261030T031317Z-71f854; 6,433 filings, 0 failures; history before 2026-07-01 only feeds the
  volume / novelty baselines), live collection of the 1,000 CIKs since 10-29. Scored after the
  shared-ticker relink: batch msgbatch_01SXLKXtDCRczbTiTSCjgXGc, 3,634 requests from
  tradable 2026-06-20 (3,629 ok, 5 max_tokens), $1.14; the live hook had already scored 454
  recent S&P 1000 filings ($0.52) on 10-29/30.
- 2026-10-30 Same bug in market caps: a ticker's share history concatenated every CIK that ever
  had it, so IR's caps since 2020 used whichever of Trane / Gardner Denver filed last, and BBT's
  (from 2026-07) Truist's or Beacon's. Now a CIK's filings size the ticker only on dates its
  events reach it (`TickerHolders.restrict`); unshared tickers and re-registrations unchanged.
  Affects size buckets only (test 2 and size breakdowns; not re-run).
- 2026-10-30 H3 SETUP (no look; all H3 rows are holdout data). `config/variants/sp1000_h3.yaml` =
  H1's `sp500_noemb_earnings.yaml` + `universe.extra_members_file` (frozen list) +
  `eval.sample_companies_file` (same list: ticker-days whose ticker belongs to a listed CIK on
  that date, so promoted companies stay in) + `bootstrap_reps: 10000`. SEC share counts for the
  1,000 CIKs cached (8 without a share history → size 'unknown'). Feature set d70fcff284ea
  (2026-07-01 → 10-29, 85 sessions, 1,507 tickers). Sample check without prices or returns:
  85,000 H3 ticker-days (all 1,000 companies, no coverage gaps), 1,297 earnings ticker-days
  (959 companies; Q2 season Jul–Sep ≈ 1,030, as planned; Q3 in progress), primary feature
  never null. Price windows start at the membership start (2026-07-01), so 20-day controls
  are short in July: affects the exploratory model cells, not the univariate primary. The
  looks rebuild features with this config: stage 1 on/after 2027-05-31, stage 2 on/after
  2027-08-31 (`eval --use-holdout --config config/variants/sp1000_h3.yaml`).
- 2026-10-30 H3 prices: of the 1,000 routes 980 are Tradier `current`, 5 `renamed`, 15 `delisted`
  → Tiingo (AVNS, BLD, CPRX, GTLS, JHG, LEG, NE, NSA, SEM, STEL, TMHC, VNOM, WBS, WEN, WSR: the
  10-08 SEC ticker map no longer gives these tickers to their CIK; mostly 2026 acquisitions).
  The prefetch stopped at Tiingo's monthly 500-symbol cap, which Tiingo answers with HTTP 200 +
  `{"detail": ...}`; that body now raises `TiingoLimitError` and is never cached (before, a
  search would have cached it as "no hits"; no cache file was written that way — the 10
  empty searches of 10-15 are the documented unpriced names). Re-run
  `scripts/prefetch_prices.py` after the reset (11-01); the looks fetch through the look date
  anyway.
- 2026-11-07 H3 prices prefetched after Tiingo's reset (77 min, `data/prices_prefetch_20261107.log`):
  all 15 Tiingo names priced; BLD, JHG, SEM, STEL last traded 2026-06-30 (deals closed as the list
  was frozen), CPRX/GTLS/WSR/NSA/TMHC/WBS/LEG in Jul-Aug, all held as cash afterwards; AVNS, NE,
  VNOM, WEN still trade. MSGS was unpriced: CIK 1636519 spun off the Rangers (MSGR, 2026-10-26)
  and became MSG Knickerbockers (MSGK); both vendors moved the history to MSGK, so
  `price_overrides` MSGS -> tradier:MSGK (spin-adjusted history: the return through the
  distribution includes the MSGR shares). Unpriced list unchanged otherwise.
- 2026-11-09 PRE-REGISTERED test 11 (user-approved; MD&A tone with local scorers, no LLM cost;
  written before any tone was computed). Documents: `edgar_periodic` 10-K / 10-Q originals, S&P 500
  (`config/variants/sp500_noemb.yaml`, no Nasdaq extras); text = the MD&A section only (10-K item
  7, 10-Q "I-2"; filings without a detected MD&A, ~9%, mostly banks, are left out). Pairing as in
  test 10 (same CIK and form, period of report 300-430 days earlier, closest to 365). Measure: LM
  tone (pos - neg) / (pos + neg) with the baseline negation rule. **Primary: dTone** = MD&A tone of
  the filing minus that of its year-earlier pair (Feldman et al. 2010); no pair or no MD&A in either
  -> no event. Events dated to the first 15:50 decision >= tradable_at, fanned out to the filer's
  member tickers, pre-holdout (label end before 2026-07-01). Primary: event-level rank IC of dTone
  > 0 at close entry, h in {20, 60}, market-adjusted, circular block bootstrap; nominal p per cell,
  x2 for the two cells. Secondary (no BH family): tone level; LM negative-word share (level and
  change); FinBERT on the same MD&As (400-word chunks averaged, `finbert_score`; level and change);
  h in {1, 5, 10}; sector-adjusted; 10-K and 10-Q separately; semi-partial IC of dTone given the 8-K
  `5d_llm_sent_cwmean` (feature set of `sp500_noemb`) on the same ticker / as_of; daily view
  (sessions with >= 10 filings). Expectation: small positive IC at 20-60 days; LM tone was null or
  negative on 8-Ks and news here, so a null is as plausible. The distilled student is not part of
  this test (would need its own Haiku validation on MD&A and its own pre-registration).
- 2026-11-10 RESULT test 11 (MD&A tone, run 7ca3df; config `config/variants/mdna_tone.yaml` =
  sp500_noemb + the 60-session horizon; tones `data/reports/mdna-tone-<run>-tones.parquet`;
  FinBERT fp32 on the GPU ~5 h). 18,535 filings, 16,941 with an MD&A, 14,450 with a year-earlier
  pair that has one; 14.0k member-ticker events, 643 tickers. Primary FAILS: dTone close/market
  IC h20 -0.016 (CI [-0.049, +0.015], p 0.37), h60 -0.017 (p 0.17) -- wrong sign, n.s.; 10-K and
  10-Q alike. Secondary (~57 correlated cells, no BH): the sign is consistently the reverse of
  Feldman et al. -- more positive tone change, slightly lower returns: change in negative-word
  share h60 +0.031 (p 0.036), FinBERT change -0.024..-0.027 (10-K h20 -0.049, p 0.034), sector-
  adjusted h60 -0.025 (p 0.040), given the 8-K release sentiment -0.023 (h60 p 0.060); levels
  ~ 0; h1 +0.020 (p 0.064). Daily view (425 / 413 days): -0.008 / -0.005, Q5 - Q1 -26 / -21 bp,
  n.s. A handful of nominal p < 0.05 among ~57 overlapping cells is chance level. Reading: no
  support for MD&A tone change as a drift signal in the 2019-2026 S&P 500; dictionary tone again
  leans the wrong way, as on 8-Ks (test 1) and transcripts. The paid Haiku rescoring is not
  warranted by this result. Ops note: a launch mistake ran two identical copies from 17:07; the
  first (run 6c688a, status stuck at 'running', no output) was killed at ~17:50 and is not a
  second look; the earlier run 0f0956 died of OOM (`items_as_of(item_ids=)` deduped the whole
  lake per call; the command now loads bodies with `items_by_id`).
- 2026-11-16 COLLECTOR MEMORY (user: numerai-signals saw nf.py at ~15 GB; laptop now 32 GB RAM).
  Sampled every 5 s for 2 h: cycles without new items peak ~3.6 GB, the two cycles that ingested
  an 8-K peaked at 16.7 / 18.6 GB for ~30 s and ran 5-9 min (so the 6-min `stalled` check fired at
  the end of such a cycle; next poll fine, no coverage gap). Cause: `dedupe._load_texts` (story
  near-dup texts of the 72 h before a new item) selected title/body from the `items` view, so
  DuckDB read every body in the lake (10-K/10-Q text incl.) before the id filter -- same trap as
  10-23. Now `items_by_id` with the needed sources (same rows; 79 ids: 2.5 s, no memory rise).
  DuckDB has no memory_limit set (default 80% of RAM, ~25 GB since the upgrade); not capped.
  Also 11-13: a TickerLake buyback probe fetching 8-K text at 8 req/s plus the collector's
  sweep exceeded SEC's ~10 req/s -> HTTP 429 for 22 min (bridged, no gap); run other SEC
  fetchers at <= 2 req/s while the collector runs.
- 2026-11-18 LIVE-SCORING OUTAGE (found while building the dashboard): every live scoring call
  from 2026-11-09 to 11-12 00:00 UTC failed with HTTP 401 `invalid x-api-key` (~218 cache keys).
  API errors aren't stored, so the collector retried them, but only inside
  `scoring.live_lookback_hours` (48): 167 were scored 25-50 h late (their live features use
  max(tradable_at, scored_at), so most miss their 1d window — fewer live holdout events, timing
  still PIT), 51 fell out of the look-back and were scored by hand on 11-18
  (`score --start 2026-11-01 --end 2026-11-19`, 51 ok, $0.04). `collect --check` does not watch
  scoring errors; the dashboard shows unresolved ones.
- 2026-11-18 DASHBOARD: `scripts/publish_news_to_hub.py` publishes scored 8-Ks / calls, collector
  health, scoring errors, spend and holdout progress (event counts only) to the market-compass hub
  (job `sentiq`, page "Filings & Calls"; nightly in HubRefresh, hourly on weekdays 04:35-19:35 ET
  via `\MarketCompass\SentiqHourly`). It shows **no prices or returns** (holdout stays unseen).
  Read-only on the store; no SEC or model calls.
- 2026-11-18 SLOW MORNINGS (recorded 08:30-11:00 ET): not the collector. Another project's
  18-worker batch job pinned all 20 CPU threads, and a local Ollama model (busy with another
  project's extraction) held 16 GB; quiet cycles went ~20 s → ~85 s, cycles with a new 8-K
  ~160 s → 650-1,240 s. Polls stayed ≤ 21 min apart (no coverage gap); `stalled` fired. Only the
  freshness of live first_seen / scored_at suffers. Run heavy batch jobs at below-normal priority.
- 2026-11-18 (user decision) BOOT COLLECTOR: a Windows Update restart on 11-11 00:29 ET stopped
  collection for 7.3 h (until login; the collector only started from the Startup folder), and
  every gap > 60 min breaks live coverage, nulling 1d features for a day and 5d for a week. Now
  the scheduled task `\Sentiq\Collector` (S4U = runs before/without login, no stored password;
  boot trigger + 1 min, normal priority, restart on failure; registered by the admin-only
  `scripts/install_boot_collector.ps1`, which also made `\MarketCompass\SentiqHourly` S4U) runs
  `scripts/collect_service.py --mode boot`: the old cmd loop (collect --once, --check, 120 s) in
  Python, holding `data/state/collector.lock` (OS byte-range lock, freed when the process dies).
  `collect_window.cmd` runs the same loop: while the boot copy holds the lock the window stands by
  (title shows the active copy's last result from `data/state/collector-status.json`) and takes
  over within 30 s if it stops — never two collectors (SEC rate). Stopping all collection = close
  the window AND `Stop-ScheduledTask -TaskPath \Sentiq\ -TaskName Collector` (admin). Service
  events: `data/collector-service.log`. Windows Update: active hours 04-22, notify before
  restart. Switched 11-18 18:11 UTC with no gap; boot-task polls verified (8-K + transcripts ok).
- 2026-11-18 Descriptive (no prices): earnings-release tone dips in weeks with few releases
  (weekly mean 0.26 at <= 40 releases vs 0.33 in peak weeks), mostly composition — off-cycle
  reporters' usual tone is lower (0.26-0.31 vs 0.33) and off-season "earnings" 8-Ks include
  pre-announcements / updates without item 2.02 (tone 0.13). Same company vs its release ~1 year
  earlier, Aug 1 - Nov 13: 2021 +0.32, 2022 -0.27, 2023 0.00, 2024 +0.01, 2025 +0.06, 2026
  +0.05; 2026 by month +0.15 (Apr), +0.18 (May), +0.13 (Aug), +0.04 (Oct), -0.01 (Nov so far).
- 2026-11-18 PRE-REGISTERED test 12 (user-approved; aggregate earnings tone vs the market; no LLM
  cost; written before any market return was computed for it; the measure was chosen after the
  descriptive tone look above, which used no prices). Releases: S&P 500 earnings 8-Ks as test 1
  (story founders, unmasked Haiku 5.5 prompt 6108c555090fa4b3, event_type earnings, relevance >=
  secondary, `config/variants/sp500_noemb.yaml` universe, member on the release date), each
  dated by t_use in New York. **Measure** for calendar month m: mean over the month's releases
  of (sentiment - sentiment of the same CIK's earnings release 320-410 days earlier, closest to
  365); months with < 10 pairs are dropped. **Target**: SPY total return (dividends included,
  Tradier bars) from the last close of month m to the last close of month m + 1. **Sample**:
  m from 2020-01 (first month with year-earlier pairs) to 2026-05 (target ends before the
  holdout, 2026-07-01); ~77 months. **Statistic**: Spearman correlation across months,
  circular block bootstrap over months (block 3), 10,000 reps, two-sided p. **Primary**:
  correlation > 0 with p < 0.05. Secondary (reported, not tested): (a) 3-month smoothing —
  mean of months m-2..m vs SPY over m+1..m+3 (overlapping, block 6); (b) contemporaneous, month
  m vs SPY in month m (not tradable; descriptive); (c) level measure = mean firm-demeaned
  sentiment (each release minus the company's mean over *earlier* releases only); (d) raw mean
  tone. Expectation (Kothari, Lewellen & Warner 2006): aggregate earnings news does not
  predict market returns positively and is often negatively related contemporaneously, so a
  null or negative result is the base case. Power is low (~77 months). The holdout months
  (from 2026-07) are not used.
- 2026-11-18 PRE-REGISTERED test 13 (user-approved; does Haiku's materiality label track price
  impact? no LLM cost; written before any return was computed for it). Events: 8-K story
  founders, all event types, unmasked Haiku 5.5 prompt 6108c555090fa4b3, relevance >=
  secondary, materiality not null, dated to the first 15:50 decision >= t_use (session i),
  fanned out to member tickers (`config/variants/sp500_noemb.yaml`), pre-holdout (label end
  before 2026-07-01). Value: materiality as rank low 0 < medium 1 < high 2. **Primary target:
  the reaction** = |market-adjusted total return close[i-1] -> close[i]| (covers the release:
  after-close and pre-open releases through the next open, intraday ones from the previous
  close; descriptive of impact, not a tradable signal). Statistic: partial rank correlation
  given ctl_vol_20d and ctl_log_dvol_20d (known before the release), circular block bootstrap
  over sessions (block 2). **Primary**: partial IC > 0 with two-sided p < 0.05. Secondary (no
  BH family): rv_5 after the decision with test 7's controls; earnings vs non-earnings events
  separately; mean |reaction| by materiality level (for the dashboard's explanation).
- 2026-11-18 RESULT test 12 (run 5c8bca, 10,000 reps; 16,929 releases, 77 months 2020-01 ..
  2026-05, median 192 pairs per month): primary FAILS — same-company tone change vs next month's
  SPY return, Spearman -0.058 (CI [-0.233, +0.130], p 0.55). Secondary: 3-month smoothed -0.118
  (p 0.45); contemporaneous -0.03 / -0.05 (n.s.); firm-demeaned level vs next month -0.211
  (p 0.023); raw mean tone vs next month -0.250 (CI [-0.404, -0.072], p 0.009), raw 3-month vs
  next 3 months -0.294 (p 0.087). Direction = Kothari-Lewellen-Warner (upbeat earnings months,
  weaker market after), not the user's hypothesis. Not pre-registered, noted only: not
  seasonality (calendar month explains 8% of raw tone's variance; deseasonalised raw -0.198,
  p 0.040, yoy -0.070, p 0.46); split halves raw 2020-22 -0.318 (p 0.013, n 36), 2023-26 -0.104
  (p 0.45, n 41) — the raw-tone result leans on 2020-22 (2021's euphoric releases before the 2022
  drawdown); a persistent regressor in 77 months, so treat as a hint, not a finding.
  Infra found on the way: Tradier now needs `BRK/B`-style class-share symbols (dotted symbols
  answer HTTP 400 "symbol not found"; they used to return no bars, so class shares were always
  priced from Tiingo, whose closes match). `vendor_symbol` maps `-` to `/`; a 400 "symbol not
  found" is treated as no bars. Cached class-share series stay on Tiingo (Tradier's cached
  series are empty, so an extension starts late and loses to Tiingo): earlier tests unaffected.
- 2026-11-18 RESULT test 13 (run 2bf52e, 10,000 reps; 53,427 member-ticker 8-K events, 49,849
  with a pre-holdout reaction and controls; a first launch crashed in price loading on the
  Tradier class-share 400 above, before any statistic): primary PASSES — materiality rank vs
  |market-adjusted reaction close[i-1] -> close[i]|, partial IC +0.413 (CI [+0.401, +0.425],
  p < 0.001 at the bootstrap floor). Pooled across types it partly reflects event type (earnings
  are mostly 'high' and move most); within type it holds: earnings +0.148, non-earnings +0.148
  (both CI excluding 0). Mean |reaction| earnings low / medium / high 172 / 224 / 423 bp (share
  > 5%: 6.6 / 10.0 / 30.9%; n 151 / 758 / 15,076); other 8-Ks 135 / 179 / 307 bp (2.9 / 6.2 /
  17.0%; n 23.8k / 7.4k / 3.4k). After the decision, rv_5 given test 7's controls: +0.019
  (p 0.064); earnings +0.033 (p 0.001); non-earnings +0.010 (n.s.). Reading: the label tracks
  how much the news moved the stock on the day it became usable (size, not direction), and says
  little about volatility afterwards. Not a return signal; the reaction mostly happens before
  the first 15:50 decision. Caveat: pre-holdout, so the model may partly recall which filings
  mattered.
- 2026-11-18 (user decisions) FED DOCUMENTS, forward-looking: new source `fed` (Board site only:
  FOMC statements, minutes, Governors' speeches and testimony; see "Fed documents" above),
  backfill 2019-01-01 → 2026-11-18 at release time + 60 s (run 20261118T213404Z-6111f6: 817
  backfill items, 0 failures; speeches 641, statements 65, minutes 64, testimony 56 incl. the
  live ones). Parser fed/2 (some speech pages end in an attachments column that fed/1 took as
  the body; 97 texts fixed) and fed/3 (HTML entities in titles; 30) re-parsed with timing kept
  verbatim; max_tokens 24k (12 minutes had hit 16k; now none truncated). Slip: fed was briefly
  in `collect.sources` while being built, and one collector cycle (run 20261118T213237Z-f03072)
  ingested 9 live items (Nov 10–18, first seen 21:33 UTC, truthful) and live-scored them
  ($0.007) before the user's OK; kept. History is context / baselines only: any test of Fed
  scores against returns is pre-registered first and uses documents from the live start
  (fed added to `collect.sources` 2026-11-18 22:58 UTC) on. Scoring (run
  20261118T225316Z-8b852d, prompt fed_v1/8ff3b06318a23853, Haiku 5.5, live): 819 documents,
  815 ok, 4 max_tokens (speeches; the 2,048-token output cap used up; final), $0.54. Sanity:
  statement stance -1.0 for the March 2020 emergency cuts, +0.7 for the 2026-09 hike; 307 of
  643 speeches policy_relevance low (stance null). Dashboard: "Federal Reserve" section on the
  hub page (stance chart, latest documents; `fed` frame from publish_news_to_hub.py; no returns).
- 2026-11-18 (user decisions) FOMC PRESS CONFERENCES added to `fed` (after declining live YouTube
  transcription: the book's evidence was 5 press conferences with overlapping 60-s windows and
  in-sample thresholds, and a 30-s horizon is beyond daily bars and our latency). Found while
  building: the same-day PDF is PRELIMINARY = opening statement only; the Q&A arrives in the
  FINAL 1 day to 3 weeks later (Last-Modified of all 92 PDFs since 2012; Wayback first captures
  same afternoon for most). User choices: collect both versions as separate documents, each
  timed by when we first see it live; history = FINAL only at its Last-Modified + 60 s (no
  Wayback recovery of past opening statements). Backfill run 20261119T014651Z-54f2e0: 63
  transcripts 2019-01-30 .. 2026-10-28, 0 failures. Scored (run 20261119T015316Z-3b28c9,
  fed_v1/8ff3b06318a23853 unchanged by the new doc-type labels): 63 ok, $0.106. Descriptive:
  press-conference stance vs the same meeting's statement r 0.93; largest gaps are cuts the
  Chair framed hawkishly (2025-10 -0.3 vs +0.1, 2025-12 -0.3 vs +0.2). A test of the Q&A's
  incremental content would need the live era (opening statements exist only from Dec 2026 on).
- 2026-11-22 PRE-REGISTERED test 14 (user-approved; market-level media tone vs the market, after
  Tetlock 2007, the gap found against "Machine Learning for Trading" 7.1; no LLM cost; written
  before any return was computed for it; `newsfeed media-tone --describe` counted documents
  only). Documents: Massive news story founders minus test 4b's title regex (law firms,
  market-research releases), all event types, masked Haiku 5.5 prompt 6108c555090fa4b3, company
  pairs with relevance >= secondary; article tone = mean over its pairs; session i = first 15:50
  decision >= t_use (`config/variants/media_tone.yaml`). **Measure**: session mean article tone
  minus the mean of the previous 20 sessions (>= 15 with a tone); sessions with < 10 articles
  dropped. **Target**: SPY total return close[i] -> close[i+1]. **Statistic**: partial rank
  correlation across sessions given SPY returns of sessions i, i-1, .., i-4 (Tetlock's lagged
  returns; r_i ends at close[i], 10 min after the decision, which daily bars cannot resolve --
  it removes "news reports today's move" and leaks nothing about the target), circular block
  bootstrap over sessions (block 2), 10,000 reps, two-sided p. **Primary**: partial corr > 0
  with p < 0.05. Sample: ~405 sessions 2024-11 .. 2026-06, targets ending before 2026-07-01;
  holdout sessions never enter the statistics or the saved table. Secondary (reported, not
  tested): (a) reversal close[i+1] -> close[i+5] (expected negative) and close[i] -> close[i+5];
  (b) tradable controls only (r_{i-1..i-5} + today's gap); (c) raw (not demeaned) tone,
  unmasked scores; (d) LM negative-word share (Tetlock's measure; expected negative) and LM
  tone over all filtered news founders; (e) the same on all 8-K founders (unmasked, 2019-2026,
  ~1,760 sessions) and earnings 8-Ks (raw tone; only 475 sessions with >= 10 releases); (f)
  pessimism and |tone| vs log next-day SPY volume / its 20-day mean, given the return controls
  + today's volume ratio. Expectation: null is the base case -- Tetlock's effect was ~ -8 bp per
  sd of pessimism (corr ~0.08), power ~35% at ~405 sessions; the feed is company-tagged Motley
  Fool / wires / Benzinga, not a market column; Haiku may recall the period's market (positive =
  upper bound); no holdout path (news is not collected live). Pre-holdout counts: news masked
  29,309 articles / 427 sessions (median 64), LM 41,843 / 428, 8-K 50,570 / 1,880.
- 2026-11-22 RESULT test 14 (run 17cc3c, 10,000 reps; 411 primary sessions 2024-11-04 ..
  2026-06-29): primary FAILS -- masked news tone (demeaned) vs next-day SPY, partial corr
  -0.035 (CI [-0.135, +0.068], p 0.49; raw -0.038): wrong sign, n.s. News secondaries all n.s.:
  reversal days 2-5 +0.063, tradable controls -0.046, raw tone -0.025, unmasked -0.050; LM
  negative share +0.085 (p 0.070 -- more negative words, *higher* next day: Tetlock's sign
  reversed, as LM tone keeps leaning the wrong way here), LM tone -0.061. Volume: pessimism vs
  next-day volume -0.134 (p 0.008; raw -0.022, i.e. only given today's volume ratio): upbeat news
  days precede *higher* volume, the opposite of Tetlock; |tone| +0.025 n.s. **8-K secondary
  (e)**: daily tone of all 8-K founders (1,703 sessions 2019-2026) vs next-day SPY +0.085
  (CI [+0.037, +0.133], p 0.001; raw +0.080; days 2-5 +0.046, n.s. -- no reversal); earnings
  8-Ks only (raw tone, 475 sessions) +0.102 (p 0.026). Not pre-registered as a primary, one of 13
  secondary cells (p 0.001 < 0.05/13). Unlike test 12 (monthly earnings tone vs next month,
  negative): at the daily horizon, upbeat filing days precede better SPY days. Caveats: unmasked
  and pre-holdout (Haiku may recall the period, and the filing dates are visible); session
  composition (earnings-heavy days have higher tone) is not controlled; r0 ends at close[i].
  A candidate for a live/holdout test (8-Ks are collected live), not a finding.
- 2026-11-22 PRE-SPECIFIED (EXPLORATORY, before running; user-approved) test 14 follow-up on the
  8-K secondary, `scripts/media_tone_explore.py`, same construction / target / bootstrap as test
  14 (8-K founders, unmasked, session tone demeaned over 20 sessions, next-day SPY, block 2,
  10,000 reps): (1) controls r0..r4 + the session's earnings share (share of its 8-K documents
  with an earnings pair) + log document count; (2) non-earnings 8-Ks only; (3) halves
  2019-2022 / 2023-2026; (4) earnings 8-Ks raw tone, masked scores (leakage check A rescore)
  vs unmasked on identical sessions. Descriptive; decides how a holdout hypothesis H4 is
  defined, not a finding.
- 2026-11-22 RESULT test 14 follow-up (exploratory, run 2a20d0, 10,000 reps; daily 8-K tone vs
  next-day SPY, partial corr given r0..r4): reproduces (e) +0.085 (p 0.0006). (1) Not
  composition: + earnings share + log document count +0.085 (p 0.0002); the earnings share alone
  +0.021 (n.s.). (2) Non-earnings 8-Ks alone +0.068 (p 0.010; +0.067 with composition). (3)
  Both halves: 2019-2022 +0.097 (p 0.003, 916 sessions), 2023-2026 +0.073 (p 0.047, 787). (4)
  Earnings 8-Ks raw tone on identical sessions: unmasked +0.096, masked +0.092 (p 0.036 /
  0.049): masking names does not lower it (dates stay visible, so recall through dates is not
  excluded). Reading: a broad daily effect across filing types, stable over time, not driven by
  earnings-heavy days -- the candidate for a holdout hypothesis H4 (pre-holdout estimate likely
  inflated: picked from 13 secondaries).
- 2026-11-22 PRE-REGISTERED **H4** (user decisions: holdout hypothesis from test 14 (e); own α
  family), written before any holdout return was computed for it; holdout still unseen. Daily
  market-wide tone of S&P 500 members' 8-Ks predicts SPY's next-day return. **Documents:** 8-K
  story founders (`edgar`, all event types, 8-K and 8-K/A as stored), unmasked Haiku 5.5 prompt
  6108c555090fa4b3 (if retired: re-planned, not switched), company pairs with relevance >=
  secondary whose filer is an S&P 500 member on the decision date (PIT membership, member
  tickers via the date-aware fan-out; the S&P 1000 / Nasdaq extras never count; config
  `config/variants/media_tone.yaml`, no extras); document tone = mean sentiment over its member
  pairs; t_use = tradable_at (backfill rule) or max(tradable_at, scored_at) (live); session i =
  first 15:50 decision >= t_use. **Measure:** session mean document tone minus the mean of the
  previous 20 sessions (>= 15 with a tone; may reach back before 2026-07-01, tone only);
  sessions with < 10 documents dropped. **Target:** SPY total return close[i] -> close[i+1].
  **Statistic:** partial rank correlation given SPY returns of sessions i, i-1, .., i-4 (r0..r4,
  as test 14), circular block bootstrap over sessions (block 2), >= 10,000 reps. **Sample:**
  sessions from 2026-07-01 whose target ends before the look date. **Look:** ONE, on/after
  **2027-08-31** (with H1 / H2), `newsfeed media-tone-h4 --use-holdout --config
  config/variants/media_tone.yaml` (refuses earlier dates, other model / prompt, < 10,000 reps,
  extras; records the look in `experiments`, kind `media_tone_h4`). **Pass:** partial corr > 0
  with one-sided p < **0.025** (two-sided < 0.05). **α:** H4 is its own family (as H3); H1, H2
  and H3 keep their thresholds. The member filter is the one change from test 14 (e) (the
  S&P 1000 is now collected live): pre-holdout replication run 0707b9 (10,000 reps): +0.088
  (CI [+0.040, +0.136], p 0.0004, 1,687 sessions) vs +0.085 under the test-14 definition.
  Planning (assumed): ~290 holdout sessions by the look → power ~30% if the true value were
  0.085, much less after the winner's curse (picked from 13 secondaries; Haiku may recall the
  pre-holdout period). Live-era caveats: collector gaps shift documents to when we first saw
  them (no earlier); live scoring outages delay t_use (11-09..11-12).
- 2026-11-26 DRIVE MOVE: projects moved to D:\projects (new internal SSD; repo D:\projects\sentiq);
  the Seagate external drive is now F:. D:\sentiq-archive and D:\sentiq-data were copied from
  it (identical), so the config's D:/ paths are unchanged; scheduled tasks re-pointed to D:. Live
  gap 2026-11-26 01:46 -> 03:20 UTC (94 min, after the close; > 60 min, so it stays a gap).
- 2026-11-27 (user decision) NIGHTLY MIRROR to the Seagate: task `\Sentiq\Mirror` (S4U, low
  priority; admin-only installer `scripts/install_mirror_task.ps1`) runs
  `scripts/mirror_to_external.ps1` daily at 02:00 and 1 min after the drive is connected
  (Partition/Diagnostic event 1006, serial NT36K7T3); at most one copy per night (due = no
  success since the latest 02:00), so a night without the drive is copied on the next
  connection. Robocopy, new/changed files only, never deletes on the Seagate (files removed on
  D: stay there): `data\` -> `<Seagate>\sentiq-mirror\data`, D:\sentiq-data and D:\sentiq-archive
  -> same names. Drive found by label "Seagate Portable Drive", not letter; skips *.tmp /
  *.part / *.lock. Exit >= 8 = failure (last_success not advanced, retried next trigger).
  Status `data/state/mirror-status.json`, log `data/mirror.log`. First full copy 3.3 h (266k
  files, 11.9 GB); nightly incremental ~50 min, mostly scanning.
- 2026-11-28 (user decision; found via kronolex's snapshot export) PRICE CACHE + DUPLICATE
  EVENTS. (a) `CachedPrices` refetched only the requested window and overwrote the cache, so
  two routes sharing a fetch symbol (ABC's history under COR, FB/META, MMC/MRSH, BK/BNY, …)
  evicted each other: every eval re-downloaded them, offline readers lost them. A refetch now
  covers cached ∪ requested window (one request, one split vintage) and drops the symbol's
  window-derived dividends/splits (d4dbdf8). Overrides `FB: tiingo:META`, `ANTM: tiingo:ELV`
  added (Tradier's META starts 2023-02, ELV 2022-06; Tiingo files the old history under the
  new ticker; FB 2019-01-02 close 135.68 checked, no splice at the renames): FB/ANTM
  pre-rename events are now priced. (b) Event studies counted some events twice. `fan_out`
  kept one row per CIK, and co-registrant 8-Ks after holding-company reorganisations (Apache
  6769 / APA 1841666, Exxon 34088 / 2115436, BlackRock, Xerox) link to both CIKs of one
  ticker → 34 earnings 8-Ks doubled in the recall check (all `_llm_events` / `fan_out` event
  studies affected alike). Now `drop_cik_duplicates` keeps one row per ticker (the member CIK
  on that date, else the smallest). (c) `_llm_events` took every canonical score of a
  document: 36 masked 8-Ks also carry a pilot-lexicon score (mask 674acb…, 2026-10-10) next
  to the current one, and 12 unmasked documents a launch-day duplicate (null mask_id) → now
  `event_scores` keeps the latest scorer version per (item, ticker). Features
  (`features/aggregate.py`) still join every score on text_hash: masked feature sets may
  double-count those 36 documents (not changed; would need a FEATURE_VERSION decision).
  Effect on recall check c4fc80 (n 11,622 included the 34 doubles): kronolex's reproduction
  on today's lake, one row per event (n 11,614; lake drifted since 10-24, linker v4 relink):
  IC Haiku +0.026, student +0.013, diff −0.013 [−0.028, +0.002], p 0.075, corr 0.776. The
  difference CI now covers 0, which bears on the AMBIGUOUS reading above; a rerun of
  `recall-check` on the fixed code is needed before restating that result (not done).
- 2026-11-28 (user decision) FEATURE_VERSION 3 + RESULT recall check rerun (run f8d2ab).
  (a) Features had both duplicate kinds of the entry above: `load_events` kept one row per
  linked CIK (co-registrant items counted twice in volumes, LLM counts and sums, masked and
  unmasked alike), and the score join took every score per text_hash (superseded pilot-lexicon
  masked scores, launch-day duplicates). Now one row per (item, ticker), smallest CIK, and the
  latest scorer version per (item, ticker, text_hash); FEATURE_VERSION 2 → 3, so every
  feature_set_id changes. Stored sets keep their old ids and contents; results pinned to them
  stand as recorded, new evals need rebuilt sets. (b) `recall-check` on the fixed code
  (10,000 reps; report `data/reports/recall-check-20261129T015129Z-f8d2ab.md`), today's lake:
  earnings 11,711 Haiku events in the window, 11,710 with a student score. Primary
  close/2/market (n 11,617): IC Haiku +0.026 (p 0.034), student +0.011 (p 0.35), diff −0.015
  [−0.029, −0.001], p 0.038; corr 0.776. By the pre-registered reading: still AMBIGUOUS
  (student keeps < half, difference CI excludes 0), as in c4fc80. The entry above ("CI now
  covers 0") rested on kronolex's reproduction, which uses its own targets and bootstrap
  (block h+1, seed 7) and gets p 0.075: the difference sits at the 5% edge and which side it
  lands on depends on the bootstrap, so read the AMBIGUOUS result as marginal. Other earnings
  cells: close/1/market +0.017 vs +0.005 (diff p 0.093), close/1/sector +0.022 vs +0.012
  (0.143), close/2/sector +0.030 vs +0.014 (0.022). Guidance (n 953): +0.078 vs +0.048, diff
  −0.030 [−0.080, +0.020]. H1/H2 unchanged.
- 2026-11-29 CORRECTION of the entry above: the AMBIGUOUS reading is not bootstrap-dependent.
  kronolex's p 0.075 came from a bug in its own targets, not from its bootstrap: Tradier bars
  without an open (NaN) on 2025-03-06 and 2026-03-19 (116 symbols) passed kronolex's null
  checks, and the NaN carried through its cumulative sums into every later target of those
  symbols (604 earnings events lost). With NaN prices treated as missing (kronolex
  `events.gridded`), the reproduction gives n 11,611, IC Haiku +0.025, student +0.010, diff
  −0.015 [−0.029, −0.001], p 0.035, corr 0.776, in line with f8d2ab. The AMBIGUOUS reading
  stands as recorded in c4fc80 and f8d2ab; drop "marginal". Not checked: whether sentiq's own
  target or feature code is affected by those NaN opens (its results match the fixed
  reproduction, which suggests not).
- 2026-11-29 DATA ISSUE (found by kronolex Phase 3, not fixed): four price splices in the
  priced S&P 500 panel, as exported in kronolex snapshot
  `sentiq_events-20261129T014541Z-43dccd24`. Each is a one-session level jump with no split or
  dividend recorded. It looks like another instrument's history, or an unadjusted series,
  stitched onto the route:
  F 2022-10-17 (close 350.1 → 11.83), LNT 2019-02-22 (228.15 → 45.68), STZ 2024-12-16
  (4,793.2 → 232.92), TT 2022-01-10 (37.85 → 190.14). Volumes jump with the level, which
  points to the route mapping, not a missed split adjustment. Not yet checked which vendor or
  route serves each segment.
  Effect: any return window spanning the jump (a log move of −3.4 for F) and every trailing
  20/60-session control containing it (volatility, returns, dollar volume). Checked against
  the 8-K events: no earnings target window up to h = 20 spans a splice. Two edge cases:
  LNT's earnings 8-K is decided on the splice day (2019-02-22). Its targets start after the
  jump, but its open gap is −80%. F's guidance 8-K of 2022-09-20 has an h = 20 window that
  spans it. The trailing controls of later events contain the jump for up to 60 sessions.
  kronolex's Phase 3 primary test is unchanged without these
  tickers. SIVB 2023-03-28 (106.04 → 0.40, after four zero-volume stale bars) is the real
  collapse, not a splice.
  A repair (route overrides or a splice check in `CachedPrices`) needs a user decision.
- 2026-12-23 (user decision) SPLICE CHECK, repairs the entry above. `build_panel` now compares
  every Tradier series that has a one-session |log total return| > 0.6 (`JUMP_LOG`) with
  Tiingo's: a jump Tiingo does not show (same session, within 0.2) is a splice, and Tiingo's
  series is used if it is complete and has no unconfirmed jump of its own; a jump both show is
  kept as real. Without a usable second source the series is kept with a warning. The prices CSV
  has `jumps_confirmed` / `jumps_unverified`: read the latter before any holdout look. No
  config changed (applies to every variant, frozen ones included). F, LNT, STZ, TT now route to
  Tiingo (checked 2019 -> 2026-06, no jumps left); all four splices were in Tradier's own
  series. BG, CB, D, DGX, IP, L, RSG have bad Tradier segments too, but start late or are
  gappy, so the older rules should already send them to Tiingo. Past evals not re-run. Smaller
  splices (< 0.6) are not detected. NaN opens (~120 symbols, 2025-03-06 / 2026-03-19): closes are
  fine, so close-entry targets (H1-H3) are safe and pooled ICs drop the NaN next_open rows; the
  model cells' gap control was not checked.
- 2026-12-23 DATA ISSUE (found while checking the splices, NOT fixed, needs a user decision):
  Tradier's close on the session BEFORE an ex-date already has that dividend subtracted, in the
  API response itself (our parser only casts). Evidence, prices before 2026-07 only: vs Tiingo
  on 35 symbols with both caches, 420 of 529 pre-ex closes are low by the dividend (82 of 84
  where the yield is > 1%), e.g. F 2023-02-09 12.69 vs 13.49, dividend 0.80; without Tiingo, the
  close is below that day's low on 25.4% of 12,321 pre-ex days vs 0.008% of other days, and
  adding the dividend back puts 98.5% of those inside the day's range. SPY has it too (11 of 32
  below the low, all 32 inside once restored). Effect: `forward_returns` adds the dividend on
  top, so a close entry on the pre-ex day is overstated by the dividend yield and an exit on it
  understated; windows that only span it are right. Per payer and quarter one entry and one
  exit session per horizon are off by ~0.2-1% (more for special dividends), and the same dates
  for every name through SPY. Touches the close-entry targets of all tests incl. H1-H4 (likely
  noise, not measured), plus trailing return / volatility controls. Not every pre-ex day is
  affected (small dividends: 338 of 445), so a fix needs a per-day test, not a blanket add-back.
  ARI (S&P 1000) 2026-10-29 (-64%, $4.10 dividend ex 10-30) looks like the same error; the splice
  check should route it to Tiingo.
- 2026-12-23 RESULT transcripts-latency, Q3-2026 season (1,374 live calls; no prices used).
  In hand by the next 09:30 open after the call date (= the backfill rule's tradable_at): Oct
  13-31 67% (n 656; includes the 10-20 download failures), from Nov 1 82% (n 717; 83% by that
  day's 15:50 decision). The rest mostly arrive a session later. This replaces the 10-20 first
  look (28 of 29): the backfill rule is optimistic for ~1 call in 6, so test 5's IC is probably
  somewhat overstated (delay sensitivity: about half is gone at +1 session). Live rows use
  first_seen and are right; H1-H4 use 8-Ks only. Versus the release: median 21.7 h later, 22% in
  hand by the first 15:50 decision after it. Test 5 not re-run.
- 2026-12-23 (user decision) MIRROR no longer copies `data/ref/defeatbeta` (a new 2.3 GB file most
  days, never deleted on the Seagate: 19 old copies, 41 GB, now removed). It is re-downloadable;
  the calls are in the lake and the test-5 pin is in `D:\sentiq-archive`.
- 2026-12-24 (user decision) DIVIDEND REPAIR (`eval/prediv.py`, used by every Tradier reader through
  `prices.tradier_panel`; the cache keeps the vendor's values), fixes the pre-ex entry above. (a)
  The pre-ex close error follows the *listing exchange*: NYSE / Arca closes (incl. SPY and the
  sector ETFs) have the dividend subtracted, Nasdaq ones don't, and names that moved (WMT, KMB, HON,
  AEP, ...) flip then. A day is proven lowered (close below the low, inside the range with the
  dividend added) or intact (close + dividend above the high); other days take the state of the
  evidence around them; unsettled days are left alone. (b) Second error found: bars adjusted for
  a spin-off or an unlisted split (T, GE, MMM, IBM, DD, HON, CTVA, ...; XLK/XLE/XLB/XLU/XLY 2:1 in
  2025-12, so their earlier dividends were doubled) come with unadjusted dividends. Detected by
  opens off the whole-cent grid; amounts then come from Tiingo, scaled by the opens' ratio. Against
  Tiingo closes, 479 of 531 pre-ex closes are right (105 before); the misses are nearly all other
  bad Tradier segments; ~2% of restorations are wrong. In the evals: 8,589 closes restored, 2,398
  intact, 629 unsettled, 706 dividends rescaled, 1 unchecked (DWDP). The prices CSV has
  `prediv_*` counts per ticker.
- 2026-12-24 RESULT re-runs with the repair, each also run without it on the same data and stored
  feature sets (pre-holdout; IC without -> with): **test 1** (run 126438) close/market h1 +0.0189 ->
  +0.0191 (p 0.092), h2 +0.0319 -> +0.0319 (p 0.020); **test 5** masked (ef79e6) h1 +0.0303 ->
  +0.0306 (p 0.026), h2 +0.0353 -> +0.0356 (p 0.026); no BH discovery in either (1,000 reps cannot
  reach the first threshold). **H4** pre-holdout check (28a98c, 10,000 reps) +0.088 -> +0.083
  (CI [+0.036, +0.131], p 0.0006). No conclusion changes; the error was noise, as expected. Other
  tests not re-run. Runs 6cbdd6, a1a59c and d8a724 are the *unrepaired* comparisons (made with a
  scratch script; nothing in their reports says so) and are not new variants. H1-H4 definitions
  unchanged; their looks use the repaired prices. Still flagged, not checked: PARA on Tiingo has
  level jumps at 2024-09-20 / 09-24 (`jumps_unverified`), probably a bad Tiingo segment.
- 2026-12-24 (user decision) WRONG-INSTRUMENT PRICES (from checking the PARA jumps above). Three
  priced series were another security: **PARA** entirely (2022-02 -> 2025-09; Tiingo gives the
  ticker to Parabolic Technologies, an ex-SPAC with 1:50 and 1:10 reverse splits), **V** on Tradier
  before 2023-01-05 (152.62 vs Visa's 212.61, ~1% of the volume; a 38% jump, below `JUMP_LOG`) and
  **ABC** via Tradier's COR before 2019-03-11 (49 vs 76). 32 of ~15.7k test-1 earnings days; all
  before the holdout. Fix, in every config incl. the frozen variants: `price_overrides` ABC ->
  tiingo:COR, PARA -> tiingo:PARAA (class A: thin, ~$1.1M a day, not the class B member; ends
  2025-08-07, then cash). V needs no override: `_jumps` now also checks moves > 0.25 log that come
  with a >= 10x lasting volume break (`SPLICE_LOG`, `VOLUME_BREAK`), and Tiingo replaces it. A
  non-override series trading < $1M in its median session logs "wrong instrument?" (prices CSV:
  `dollar_volume`). Also checked: volume breaks and dollar volume over the S&P 500 panel, Tiingo's
  company names for the 12 `delisted` S&P 500 routes still trading at their window end and the 15
  S&P 1000 Tiingo names: no other case. A wrong series with normal-looking volume could still pass.
  VIAC (2019-12..2022-02) stays unpriced; PARAA's history would cover it (not decided).
- 2026-12-24 RESULT re-runs with those prices (pre-holdout; previous run of the same day -> now):
  **test 1** (run cb3a8a) close/market h1 +0.0191 -> +0.0193 (p 0.092), h2 +0.0319 -> +0.0319
  (p 0.020); **test 5** masked (265034) h1 +0.0306 -> +0.0298 (p 0.028), h2 +0.0356 -> +0.0354
  (p 0.026); no univariate IC moved by more than 0.0014 in either, model lifts by up to 0.010; no
  BH discovery. **Test 8** (d58c5a): still no BH discovery in 45 tests. 3.01 (delisting notices)
  at 5d went from -118 bp (p 0.054) to -153 bp (p 0.004; first BH threshold 0.0022), all of it from
  one of 88 events: PARA's notice of 2025-08-07 (Skydance closing) had been given Parabolic's ~+30%
  next-day jump. Fragile, noted only, not a finding. Run 07237d is the *old-price* comparison
  for test 8 (scratch script, nothing in its report says so), not a new variant. No conclusion
  changes; H1-H4 definitions unchanged.
- 2026-12-24 (user decision) VIAC PRICED: `price_overrides` VIAC -> tiingo:PARAA in every config
  (ViacomCBS class A, same caveat as PARA: thin, ~$2.8M a day).
  Complete 2019-12-05 -> 2022-04-01, no unconfirmed jumps; earlier evals had these rows
  unpriced (~9 test-1 earnings days added). No eval re-run with it yet, so the next run of any
  pre-holdout test has slightly more rows than those logged above. Holdout unaffected.
- 2026-12-24 RESULT test 1 re-run with VIAC priced (run 876807, pre-holdout, 1,000 reps; previous
  run cb3a8a -> now): 9 earnings days added (n 15,752 -> 15,761), VIAC the only change in the
  prices CSV. close/market h1 +0.0193 -> +0.0194 (p 0.088), h2 +0.0319 -> +0.0318 (p 0.020); no
  univariate IC moved by more than 0.0007, model lifts by up to 0.005; no BH discovery. No
  conclusion changes.
- 2026-12-24 RESULT test 5 (masked) re-run with VIAC priced (run 8d7c32, pre-holdout, 1,000 reps):
  identical to run 265034 in every cell (h1 +0.0298, p 0.028; h2 +0.0354, p 0.026; n 11,321),
  because no ViacomCBS / Paramount call was ever stored, so the new prices touch no row.
- 2026-12-24 DATA ISSUE (found while checking why, NOT fixed, needs a user decision): **test 5
  misses most calls from mid-Feb 2025 to June 2026.** `TranscriptsAdapter._rows` selects calls by
  `transcripts_id`, and the source leaves that id empty for many rows that do have the text; they
  are dropped without a warning or counter. In the pin (860d42a), calls filed under a member's
  ticker, id empty / all: 2019-2024 49 / 11,170 in total, 2025 1,627 / 1,976, 2026 to June
  925 / 986. Scored call-days in feature set 09557d983019: 1,737-1,893 a year for 2019-2024, 336
  in 2025, 68 in 2026. So test 5, its Q&A / prepared split, test 5b and the transcript delay
  sensitivity are in effect 2019 -> Feb 2025 results; their logged "2019-2026" sample is wrong
  for the last ~16 months. Calls from 2026-06 on have ids (live collection is not affected). H1-H4
  use 8-Ks only: unaffected. A repair needs an id for these rows (e.g. symbol + fiscal period),
  a duplicate check, a backfill, paid scoring and a pre-registered re-run. Separate, documented
  limit: calls of companies no longer in SEC's current ticker map (PARA, HES, WBA, DFS, ...) are
  also absent, though the pin has text for several of them.
- 2026-12-24 (user decision) MISSING CALLS STORED, repairs the entry above; nothing scored yet. Rows
  without a `transcripts_id` are now identified as `defeatbeta:<symbol>:<call date>`, and count only
  under one of the company's own tickers and only if the company has no other row that day (3,549
  such rows inside test 5's windows are copies, mostly preferred shares: BAC-PB, ALL-PH, ...).
  `scripts/backfill_transcript_gaps.py` stored 2,589 calls from the test-5 pin (run
  20261225T023409Z-51a479; 72 of 2019-2024, 1,610 of 2025, 907 of 2026 to May), backfill rule. Their
  dates look as good as the others' (81% on the earnings 8-K's date, 19% the next day; 82 / 18 for
  calls with an id). One known bad row: DLTR 2025-06-04 repeats the March call's text (stale, not
  look-ahead). No earlier item changed story. Two bugs found on the way, both fixed: (a) the story
  rebuild after an old item is added loaded every later body at once and overflowed a 2 GB Arrow
  buffer (`dedupe._load_texts`, now batched and cut to `max_chars`); (b) `mask_id` was random per
  process (47984665e27e2313 or bbf0811e1737755e for the S&P 500 configs): the CIK order of
  `as_universe` decided whether Exxon's names went to CIK 34088 or 2115436. On the wrong id every
  masked score looked missing, i.e. would have been paid for again. The order is now fixed and gives
  47984665e27e2313 (test 5's id). Masked scores stored under bbf0811e1737755e (27,564) stay valid
  but would be re-scored by a new masked run over the same documents: check the dry run first.
- 2026-12-24 DATA ISSUE in the frozen H3 list (NOT fixed, needs a user decision):
  `config/universe/sp1000_20260701.csv` gives FA (First Advantage) CIK 1649749, which is FB
  Financial's (FBK); SEC's map has FA = 1210677. The Wikipedia revision had the error. So First
  Advantage's own 8-Ks are not collected, and FB Financial's reach FA's rows as well. 1 of 1,000
  companies; no H3 outcome has been looked at.
- 2026-12-25 PRE-REGISTERED test 15 (user-approved; written before these calls were scored or any
  return was computed for them): earnings calls test 5 never saw. **Calls:** the 2,589 transcripts stored on
  2026-12-24 (no `transcripts_id` in the pin). **Scoring:** masked, Haiku 5.5, prompt
  6108c555090fa4b3, mask id 47984665e27e2313, batch, estimated $2.22-2.46 (2,607 requests incl. 18
  older calls without a masked score). **Features / events:** `config/variants/
  transcripts_masked.yaml`, feature set rebuilt, FEATURE_VERSION 3. **Primary:** test 5's statistic
  on the new calls only: ticker-days whose 1d window holds one of the new calls;
  `1d_llm_sent_cwmean`, pooled rank IC > 0, close entry, h in {1, 2}, market-adjusted, circular block
  bootstrap over sessions, 10,000 reps; labels end before 2026-07-01. Pass = two-sided p < 0.025 in
  at least one of the two cells (Bonferroni). **Secondary (reported, not tested):** the same cells
  sector-adjusted and at h 5 / 10 / 20; the full repaired sample 2019 -> June 2026 (replaces test 5's
  estimate; not independent of it); the difference between old and new calls. **Reading:** a pass
  is an out-of-sample replication of test 5 on later calls; a fail with a CI covering test 5's +0.03
  is inconclusive, not a refutation. **Power:** low, ~10% per cell at p < 0.025 (~15% for
  either) if the true IC is 0.03: n ~2,500 gives a standard error of ~0.03, from test 5's CIs. **Caveats:** Haiku may recall part of this period; live arrival was a session
  later than the backfill rule assumes for ~1 call in 6; H1-H4 are unaffected.
- 2026-12-25 (user decision) H3 LIST AMENDED before any H3 outcome was looked at: four companies had
  another firm's CIK in `config/universe/sp1000_20260701.csv` (errors in the Wikipedia revision),
  now corrected: FA 1649749 (FB Financial) -> 1210677, NE 72207 (Noble Energy) -> 1895262, WEN
  105668 (pre-2008 Wendy's) -> 30697, VNOM 1602065 (pre-2025 Viper) -> 2074176. Every other CIK
  was checked against SEC's ticker map and filing lists; OZK and PFBC have no 8-Ks because they file
  with the FDIC. The four companies' 35 8-Ks since April are stored under the backfill rule (run
  20261225T045519Z-327e88), live from now on; their calls were not backfilled. FB Financial's 11
  filings carried both tickers and no longer count for FA (`scripts/fix_fa_tags.py`: a new row per
  item, timing verbatim); they were re-scored under FBK, with the new filings (29 requests, $0.02).
  Full relink run 20261225T040117Z-c4a6cf, no story changed. H3 feature set d70fcff284ea predates
  this; the looks rebuild features anyway.
- 2026-12-25 RESULT test 15 (run b9b1e3, 10,000 reps; feature set 07695b56fc1e; scoring batch
  msgbatch_01DjCm5ggpJzAhj6rWYwfySp, 2,602 ok, 5 max_tokens, $2.23): primary FAILS. New calls
  (n 2,567), close/market IC h1 -0.016 (CI [-0.064, +0.032], p 0.51), h2 +0.023 (CI [-0.029,
  +0.072], p 0.36); sector -0.002 / +0.037, h5-20 +0.010..+0.055, all n.s. By the pre-registered
  reading inconclusive, not a refutation (both CIs still cover +0.03, h1 only just); no replication
  of test 5 either. **Full repaired sample, 2019 -> June 2026 (n 13,887), replaces test 5's
  estimate:** h1 +0.021 (p 0.090), h2 +0.032 (CI [+0.007, +0.059], p 0.013; x2 cells = 0.026); sector
  +0.018 / +0.031. So h1 is no longer nominally significant and h2 is about unchanged. On test 5's
  own calls: +0.030 / +0.036, as before; the small difference from run 8d7c32 is 19 IR rows dropped
  (Trane's calls, shared-ticker fix) and 18 older calls scored for the first time; no other
  value changed.
- 2026-12-25 PRE-SPECIFIED (before the sections were scored) Q&A vs prepared remarks, repeated with the
  calls stored on 2026-12-24. Same construction as 2026-10-14: section views from the test-5 pin
  (`scripts/backfill_transcript_gaps.py --sections`; 2,486 of 2,589 calls split, 103 without a Q&A
  boundary skipped), masked scores, prompt 6108c555090fa4b3, `config/variants/
  transcripts_{qa,prep}_masked.yaml`. Readout: `1d_llm_sent_cwmean` IC of each section and the
  paired difference Q&A - prepared on identical rows at close/1 and close/2 market, 10,000 reps, on
  (a) the full repaired sample 2019 -> June 2026 and (b) the new calls alone; other horizons, sector
  and section vs full call reported. Reading as before: the Q&A carries the signal only if its IC
  >= the full call's and the difference CI excludes 0; otherwise no evidence that either section
  dominates. Descriptive, no BH family; (b) has little power (n ~2,450).
- 2026-12-25 RESULT Q&A vs prepared remarks, repeated (run a1c85d, 10,000 reps; feature sets Q&A
  b53c14711fb1 / prepared c0796472d673 / full call 07695b56fc1e; scoring 2 x 2,486 requests, 4
  max_tokens, $2.29). Same answer as 2026-10-15: no evidence that either section dominates.
  Close/market h1 / h2, identical rows: **full sample** (n 13,229) prepared +0.021 / +0.028, Q&A
  +0.014 / +0.025, difference Q&A - prepared -0.007 (CI [-0.022, +0.007], p 0.36) / -0.003 (CI
  [-0.019, +0.013], p 0.68); **new calls** (n 2,459) prepared -0.005 / +0.025, Q&A -0.004 / +0.016,
  difference +0.001 (p 0.94) / -0.009 (p 0.66). Q&A vs the full call -0.005 / -0.006, n.s. October's
  calls alone reproduce the old figures (+0.027 / +0.031 vs +0.019 / +0.029, n 10,770). The Q&A's
  apparent edge at 5-20d in October does not repeat: on the new calls it is reversed at 20d (-0.023
  market, p 0.24; -0.031 sector, p 0.058). No difference CI in any of the 90 cells excludes 0.
  Mask ids: October's prepared scores sit under bbf0811e1737755e, so a plain `score` run would have
  paid for those 10,872 again; the new calls were scored alone (id 47984665e27e2313) and features
  take the latest score per text whatever its id. The two ids differ only in which CIK a
  re-registered company's names belong to.
