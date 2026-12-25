"""Test 15 (pre-registered 2026-12-25): test 5's statistic on the earnings calls it never saw,
the ones stored on 2026-12-24 because their source row has no ``transcripts_id``.

Primary: pooled rank IC of ``1d_llm_sent_cwmean`` on ticker-days whose first decision after
tradable_at belongs to such a call; close entry, h 1 and 2, market-adjusted, pre-holdout; pass =
IC > 0 with two-sided p < 0.025 in at least one cell. Also reported: the other close cells, the
whole repaired sample and the calls test 5 had.

    nf.py scripts/transcript_gaps_test.py <feature_set_id>

With the feature sets of the Q&A and prepared-remarks views it instead repeats the 2026-10-14
section comparison (paired, identical rows; descriptive) on the whole sample and the new calls:

    nf.py scripts/transcript_gaps_test.py <feature_set_id> <qa_set_id> <prep_set_id>
"""

from __future__ import annotations

import json
import sys
from dataclasses import replace
from pathlib import Path

import polars as pl

from newsfeed.cli import Context, _eval_inputs, _run, _write_report
from newsfeed.config import AppConfig, load_config
from newsfeed.eval.clusters import decision_times
from newsfeed.eval.report import add_derived, paired_ic_comparison, univariate_cells
from newsfeed.timeutil import utcnow

CONFIG = Path("config/variants/transcripts_masked.yaml")
FEATURE = "1d_llm_sent_cwmean"
NO_ID = r"^defeatbeta:.+:\d{4}-\d{2}-\d{2}$"
CELLS = [("close", h, a) for h in (1, 2, 5, 10, 20) for a in ("market", "sector")]


def load_cfg() -> AppConfig:
    cfg = load_config(CONFIG)
    return cfg.model_copy(update={"eval": cfg.eval.model_copy(update={"bootstrap_reps": 10_000})})


def load_features(ctx: Context, set_id: str) -> pl.DataFrame:
    f = ctx.store.features(set_id)
    return add_derived(f.drop("feature_set_id", "build_run_id", "built_at", strict=False))


def new_call_rows(ctx: Context, cfg: AppConfig, feats: pl.DataFrame) -> pl.DataFrame:
    """(ticker, as_of) of the first decision after each call stored on 2026-12-24."""
    calls = ctx.store.items_as_of(
        utcnow(), source="transcripts", columns="item_id, native_id, tradable_at, meta"
    ).filter(pl.col("native_id").str.contains(NO_ID) & (pl.col("tradable_at") < _holdout(cfg)))
    grid = sorted(feats["as_of"].unique().to_list())
    ev = calls.select(
        "item_id",
        pl.col("meta").str.json_path_match("$.cik").cast(pl.Int64).alias("cik"),
        pl.Series(
            "as_of",
            decision_times(calls["tradable_at"].to_list(), grid),
            dtype=pl.Datetime("us", "UTC"),
        ),
    ).drop_nulls("as_of")
    ev = ev.with_columns(
        pl.col("as_of").dt.convert_time_zone("America/New_York").dt.date().alias("date")
    )
    return ctx.fan_out(ev).select("ticker", "as_of").unique()


def main(set_id: str) -> None:
    cfg = load_cfg()

    def body(ctx: Context, run_id: str, stats: dict) -> None:
        feats = load_features(ctx, set_id)
        new = new_call_rows(ctx, cfg, feats)
        inp, _ = _eval_inputs(ctx, cfg, feats)
        keys = ["ticker", "as_of"]
        samples = {
            "new": inp.features.join(new, on=keys, how="semi"),
            "all": inp.features,
            "test5": inp.features.join(new, on=keys, how="anti"),
        }
        rows = []
        for name, f in samples.items():
            for r in univariate_cells(replace(inp, features=f), cfg, FEATURE, CELLS):
                rows.append({"sample": name, **r})
        res = pl.DataFrame(rows, infer_schema_length=None)
        p = res.filter(
            (pl.col("sample") == "new")
            & pl.col("horizon").is_in([1, 2])
            & (pl.col("adjustment") == "market")
        )
        passed = p.filter((pl.col("ic") > 0) & (pl.col("p") < 0.025)).height > 0
        lines = [
            f"# Test 15 {run_id}",
            "",
            f"- feature set `{set_id}`, `{FEATURE}`, masked, pre-holdout, 10,000 reps",
            f"- primary (new calls, close/1 and close/2 market): {'PASS' if passed else 'FAIL'}",
            "",
            "| sample | cell | n | IC | 95% CI | p |",
            "|---|---|---|---|---|---|",
        ]
        for r in res.iter_rows(named=True):
            lines.append(
                f"| {r['sample']} | {r['entry']}/{r['horizon']}/{r['adjustment']} | {r['n']} | "
                f"{r['ic']:+.4f} | [{r['ci_lo']:+.3f}, {r['ci_hi']:+.3f}] | {r['p']:.4f} |"
            )
        path = _write_report(cfg, f"transcript-gaps-{run_id}", "\n".join(lines) + "\n", res)
        with ctx.store.ops() as con:
            con.execute(
                "INSERT OR IGNORE INTO experiments VALUES ('transcript_gaps', ?, ?, ?, ?)",
                [run_id, utcnow(), run_id, json.dumps({"feature_set": set_id, "holdout": False})],
            )
        stats["report"], stats["passed"] = str(path), passed

    _run("transcript-gaps-test", cfg, {"feature_set": set_id}, body)


def sections(set_id: str, qa_id: str, prep_id: str) -> None:
    cfg = load_cfg()
    cfg = cfg.model_copy(update={"eval": cfg.eval.model_copy(update={"entries": ["close"]})})
    keys = ["ticker", "as_of"]

    def body(ctx: Context, run_id: str, stats: dict) -> None:
        feats = load_features(ctx, set_id)
        for name, sid in (("qa", qa_id), ("prep", prep_id)):
            f = ctx.store.features(sid).select(*keys, pl.col(FEATURE).alias(name))
            feats = feats.join(f, on=keys, how="left")
        new = new_call_rows(ctx, cfg, feats)
        inp, _ = _eval_inputs(ctx, cfg, feats)
        frames = []
        for sample, f in (
            ("all", inp.features),
            ("new", inp.features.join(new, on=keys, how="semi")),
            ("october", inp.features.join(new, on=keys, how="anti")),
        ):
            for a, b in (("prep", "qa"), (FEATURE, "qa"), (FEATURE, "prep")):
                r = paired_ic_comparison(replace(inp, features=f), cfg, a, b)
                pair = f"{b} - {'full call' if a == FEATURE else a}"
                frames.append(r.select(pl.lit(sample).alias("sample"), pl.lit(pair).alias("pair"),
                                       pl.all()))  # fmt: skip
        res = pl.concat(frames)
        lines = [
            f"# Q&A vs prepared remarks {run_id}",
            "",
            f"- feature sets: full call `{set_id}`, Q&A `{qa_id}`, prepared `{prep_id}`; masked,",
            "  pre-holdout, identical rows per pair, 10,000 reps; descriptive",
            "",
            "| sample | pair (b - a) | cell | n | corr | IC a | IC b | diff | 95% CI | p |",
            "|---|---|---|---|---|---|---|---|---|---|",
        ]
        for r in res.iter_rows(named=True):
            lines.append(
                f"| {r['sample']} | {r['pair']} | {r['entry']}/{r['horizon']}/{r['adjustment']} | "
                f"{r['n']} | {r['corr_ab']:.2f} | {r['ic_a']:+.4f} | {r['ic_b']:+.4f} | "
                f"{r['diff']:+.4f} | [{r['ci_lo']:+.3f}, {r['ci_hi']:+.3f}] | {r['p']:.3f} |"
            )
        path = _write_report(cfg, f"transcript-sections-{run_id}", "\n".join(lines) + "\n", res)
        details = json.dumps({"sets": [set_id, qa_id, prep_id], "holdout": False})
        with ctx.store.ops() as con:
            con.execute(
                "INSERT OR IGNORE INTO experiments VALUES ('transcript_sections', ?, ?, ?, ?)",
                [run_id, utcnow(), run_id, details],
            )
        stats["report"] = str(path)

    _run("transcript-sections", cfg, {"sets": [set_id, qa_id, prep_id]}, body)


def _holdout(cfg: AppConfig) -> pl.Expr:
    return pl.lit(str(cfg.eval.holdout_start)).str.to_date().cast(pl.Datetime("us", "UTC"))


if __name__ == "__main__":
    (sections if len(sys.argv) > 2 else main)(*sys.argv[1:])
