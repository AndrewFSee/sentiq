"""One-time repair (2026-12-25): the frozen H3 list gave First Advantage (FA) the CIK of FB
Financial (1649749), so FB Financial's 8-Ks were stored with both tickers. Appends a row per
filing with FA removed and everything else, timing included, copied verbatim (as a re-parse
does), then relinks those filings. Idempotent."""

from __future__ import annotations

import json

from newsfeed.cli import Context, _run
from newsfeed.config import load_config
from newsfeed.timeutil import utcnow

FBK_CIK = 1649749


def main() -> None:
    cfg = load_config(None)

    def body(ctx: Context, run_id: str, stats: dict) -> None:
        rel = ctx.store.items_relation(["edgar"])
        ids = ctx.store.query(f"SELECT item_id FROM {rel} WHERE list_contains(tickers, 'FA')")
        rows = []
        for r in ctx.store.items_by_id(ids["item_id"].to_list(), sources=["edgar"]).to_dicts():
            if int(json.loads(r["meta"])["cik"]) != FBK_CIK:
                continue
            tickers = [t for t in r["tickers"] if t != "FA"]
            version = r["parser_version"] + "+tags"  # the items view prefers the newer version
            rows.append(
                {
                    **r,
                    "tickers": tickers,
                    "parser_version": version,
                    "run_id": run_id,
                    "ingested_at": utcnow(),
                }
            )
        stats["retagged"] = ctx.store.write_reparsed_items(rows, run_id)
        stats["derive"] = ctx.derive_fn(run_id)()

    _run("fix-fa-tags", cfg, {"cik": FBK_CIK}, body)


if __name__ == "__main__":
    main()
