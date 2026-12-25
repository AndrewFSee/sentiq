"""Test 15 (pre-registered 2026-12-25): test 5's statistic on the earnings calls it never saw,
the ones stored on 2026-12-24 because their source row has no ``transcripts_id``.

Primary: pooled rank IC of ``1d_llm_sent_cwmean`` on ticker-days whose first decision after
tradable_at belongs to such a call; close entry, h 1 and 2, market-adjusted, pre-holdout; pass =
IC > 0 with two-sided p < 0.025 in at least one cell. Also reported: the other close cells, the
whole repaired sample and the calls test 5 had.

    nf.py scripts/transcript_gaps_test.py <feature_set_id>
"""

from __future__ import annotations

import json
import sys
from dataclasses import replace
from pathlib import Path

import polars as pl

from newsfeed.cli import Context, _eval_inputs, _run, _write_report
from newsfeed.config import load_config
from newsfeed.eval.clusters import decision_times
from newsfeed.eval.report import add_derived, univariate_cells
from newsfeed.timeutil import utcnow

CONFIG = Path("config/variants/transcripts_masked.yaml")
FEATURE = "1d_llm_sent_cwmean"
NO_ID = r"^defeatbeta:.+:\d{4}-\d{2}-\d{2}$"
CELLS = [("close", h, a) for h in (1, 2, 5, 10, 20) for a in ("market", "sector")]


def main(set_id: str) -> None:
    cfg = load_config(CONFIG)
    cfg = cfg.model_copy(update={"eval": cfg.eval.model_copy(update={"bootstrap_reps": 10_000})})

    def body(ctx: Context, run_id: str, stats: dict) -> None:
        feats = add_derived(
            ctx.store.features(set_id).drop(
                "feature_set_id", "build_run_id", "built_at", strict=False
            )
        )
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
        new = ctx.fan_out(ev).select("ticker", "as_of").unique()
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


def _holdout(cfg) -> pl.Expr:
    return pl.lit(str(cfg.eval.holdout_start)).str.to_date().cast(pl.Datetime("us", "UTC"))


if __name__ == "__main__":
    main(sys.argv[1])
