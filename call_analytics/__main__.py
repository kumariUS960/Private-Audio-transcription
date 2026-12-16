"""Command line entry point.

    python -m call_analytics ingest --source ./data/incoming
    python -m call_analytics status

Every command reads config/call_analytics.yaml (or --config) and is safe to rerun.
"""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from .config import ConfigError, load_config
from .ingest import ingest, ingest_fixtures, make_source
from .manifest import Manifest

log = logging.getLogger("call_analytics")


def cmd_ingest(args, cfg) -> int:
    if args.from_fixtures:
        with Manifest(cfg.path("manifest_db")) as m:
            summary = ingest_fixtures(cfg, m, args.source)
        print(f"Ingest fixtures (synthetic): {summary.line()}")
        return 1 if summary.failed else 0
    source = make_source(cfg, args.source)
    with Manifest(cfg.path("manifest_db")) as m:
        summary = ingest(source, m, cfg.path("data_dir") / "downloads", limit=args.limit)
    print(f"Ingest: {summary.line()}")
    return 1 if summary.failed else 0


def cmd_status(args, cfg) -> int:
    db = cfg.path("manifest_db")
    if not db.exists():
        print(f"No manifest yet ({db}). Run: python -m call_analytics ingest")
        return 0
    with Manifest(db) as m:
        counts = m.counts()
        print(f"Manifest: {db}")
        for status, n in counts.items():
            print(f"  {status:<12} {n}")
        print(f"  {'total':<12} {sum(counts.values())}")
        synthetic = sum(1 for r in m.rows() if r["synthetic"])
        if synthetic:
            print(f"  of which synthetic (fixtures): {synthetic}")
        for stage, n in sorted(m.failed_by_stage().items()):
            print(f"  failed in {stage}: {n}")
        dups = m.duplicates()
        if dups:
            print(f"  duplicate files skipped: {len(dups)}")
        errors = m.ingest_errors()
        if errors:
            print(f"  unreadable files (retried on next ingest): {len(errors)}")
            for e in errors[:10]:
                print(f"    {e['source_ref']}: {e['error']}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    # common options work before or after the command name
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--config", type=Path, default=argparse.SUPPRESS,
                        help="Settings file (default config/call_analytics.yaml)")
    common.add_argument("-v", "--verbose", action="store_true", default=argparse.SUPPRESS,
                        help="Show every file processed")
    p = argparse.ArgumentParser(prog="python -m call_analytics", parents=[common],
                                description="Call analytics batch jobs (all local).")
    sub = p.add_subparsers(dest="command", required=True)

    pi = sub.add_parser("ingest", parents=[common],
                        help="Register recordings from a folder in the manifest")
    pi.add_argument("--source", type=Path, default=None,
                    help="Folder to read (default paths.incoming, or paths.fixtures with --from-fixtures)")
    pi.add_argument("--from-fixtures", action="store_true",
                    help="Load the synthetic transcripts in fixtures/transcripts/ as already transcribed, "
                         "so later stages can run without audio or a GPU")
    pi.add_argument("--limit", type=int, default=None, help="Add at most N new recordings")
    pi.set_defaults(func=cmd_ingest)

    ps = sub.add_parser("status", parents=[common], help="Show how many recordings are at each stage")
    ps.set_defaults(func=cmd_status, quiet_channels=True)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(level=logging.INFO if getattr(args, "verbose", False) else logging.WARNING,
                        format="%(levelname)s %(message)s", stream=sys.stderr)
    try:
        cfg = load_config(getattr(args, "config", None))
        if not getattr(args, "quiet_channels", False):
            cfg.warn_unconfirmed()
        for path in cfg.unignored_data_paths():
            log.warning("%s is inside the repo but not git-ignored. Call data must never be "
                        "committed: add it to .gitignore.", path)
        return args.func(args, cfg)
    except (ConfigError, FileNotFoundError, NotImplementedError) as e:
        print(f"Error: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
