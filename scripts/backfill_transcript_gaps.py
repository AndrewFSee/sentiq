"""One-time repair (2026-12-24): store the earnings calls of test 5's universe that were dropped
because the source row has no ``transcripts_id`` (most calls of 2025-02 .. 2026-06).

Reads the pinned dataset version of test 5 (not the newer live file) and uses the membership
windows of ``config/variants/transcripts_masked.yaml``; everything else is the default config, so
nothing is relinked. Backfill timing rule, idempotent, no model calls. ``--dry-run`` only counts;
``--sections`` stores the Q&A and prepared-remarks views of the same calls instead.
"""

from __future__ import annotations

import sys
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path

from newsfeed.cli import Context, _run
from newsfeed.config import load_config
from newsfeed.ingest.runner import ingest

PIN = Path("D:/sentiq-archive/defeatbeta_pin/860d42ac253f.parquet")
START, END = datetime(2019, 1, 1, tzinfo=UTC), datetime(2026, 7, 1, tzinfo=UTC)


def main() -> None:
    dry = "--dry-run" in sys.argv
    cfg = load_config(None)
    test5 = load_config(Path("config/variants/transcripts_masked.yaml"))
    sources = (
        ["transcripts_qa", "transcripts_prep"] if "--sections" in sys.argv else ["transcripts"]
    )

    def body(ctx: Context, run_id: str, stats: dict) -> None:
        windows = Context(test5, ctx.store, ctx.stack, None).cik_windows(START, END, None)
        stats["adapter"] = {}
        for source in sources:
            adapter = ctx.adapter(source)
            adapter.cfg = adapter.cfg.model_copy(update={"path": PIN, "auto_refresh": False})
            adapter.cik_windows = windows
            items = (
                it
                for it in adapter.backfill(START, END, skip=ctx.store.has_item)
                if it.meta["symbol"] + ":" in it.native_id  # rows without a transcripts_id
            )
            if dry:
                n = Counter(it.published_at.year for it in items)
                print(source, sum(n.values()), sorted(n.items()), adapter.stats)
                continue
            ingest(
                items,
                store=ctx.store,
                cfg=cfg,
                calendar=ctx.calendar,
                run_id=run_id,
                flush_every=adapter.cfg.flush_every,
                stats=stats,
            )
            stats["adapter"][source] = dict(adapter.stats)
        if dry:
            return
        stats["derive"] = ctx.derive_fn(run_id)()

    params = {"source": sources, "repair": "no transcripts_id", "pin": PIN.name, "dry": dry}
    _run("backfill", cfg, params, body)


if __name__ == "__main__":
    main()
