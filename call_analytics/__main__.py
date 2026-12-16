"""Command line entry point.

    python -m call_analytics ingest --source ./data/incoming
    python -m call_analytics transcribe
    python -m call_analytics redact
    python -m call_analytics analyse [--reanalyse]
    python -m call_analytics classify
    python -m call_analytics analysis-report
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


def cmd_transcribe(args, cfg) -> int:
    from .llm import LLMError
    from .transcribe_calls import run_transcription
    try:
        with Manifest(cfg.path("manifest_db")) as m:
            summary = run_transcription(cfg, m, limit=args.limit)
    except LLMError as e:
        print(f"Error: {e}", file=sys.stderr)
        return 2
    print(f"Transcribe ({cfg.get('asr.transcription_mode', 'per_channel')}): {summary.line()}")
    return 1 if summary.failed else 0


def cmd_redact(args, cfg) -> int:
    from .redact import run_redaction
    with Manifest(cfg.path("manifest_db")) as m:
        summary = run_redaction(cfg, m, limit=args.limit)
    print(f"Redact: {summary.line()}")
    return 1 if summary.failed else 0


def cmd_redaction_report(args, cfg) -> int:
    from .redaction_eval import evaluate, evaluate_keep
    from .redact import Redactor
    redactor = Redactor(cfg, nlp_model=args.model)
    report = evaluate(redactor, cfg.path("fixtures"))
    keep = evaluate_keep(redactor, cfg.path("fixtures"))
    print(f"Redaction on the synthetic fixtures ({redactor.label})\n")
    print("## Recall: personal details removed\n")
    print(report.markdown())
    print("\n## Over-redaction: details the analysis needs, kept\n")
    print(keep.markdown())
    return 0


def cmd_analyse(args, cfg) -> int:
    from .analyse import run_analysis
    from .llm import LLMError
    try:
        with Manifest(cfg.path("manifest_db")) as m:
            summary = run_analysis(cfg, m, limit=args.limit, reanalyse=args.reanalyse)
    except LLMError as e:
        print(f"Error: {e}", file=sys.stderr)
        return 2
    print(f"Analyse: {summary.line()}")
    return 1 if summary.failed else 0


def cmd_classify(args, cfg) -> int:
    from .classify import run_classify
    from .llm import LLMError
    try:
        summary = run_classify(cfg, limit=args.limit)
    except LLMError as e:
        print(f"Error: {e}", file=sys.stderr)
        return 2
    print(f"Classify: {summary.line()}")
    return 1 if summary.failed else 0


def cmd_discover(args, cfg) -> int:
    from .discover import NotReady, discover_scenarios
    real = 0
    if cfg.path("manifest_db").exists():
        with Manifest(cfg.path("manifest_db")) as m:
            real = sum(1 for r in m.rows() if not r["synthetic"] and r["status"] == "analysed")
    try:
        discover_scenarios(real)
    except NotReady as e:
        print(str(e))
        return 0
    return 0


def cmd_analysis_report(args, cfg) -> int:
    from .analyse import load_rubric
    from .analysis_eval import evaluate_analysis
    folder = args.analysis_dir or cfg.path("analysis")
    from .classify import load_scenarios
    levels = [lvl["name"] for lvl in load_rubric(cfg)["levels"]]
    report = evaluate_analysis(folder, levels, load_scenarios(cfg))
    print(f"Analysis compared with the expected labels of the synthetic calls ({folder})\n")
    print(report.markdown())
    if not report.rows:
        print("\nNothing to score. Run: ingest --from-fixtures, redact, analyse")
    return 0


def cmd_check_gateway(args, cfg) -> int:
    from .gateway_check import check_gateway
    from .llm import LLMError
    try:
        result = check_gateway(cfg)
    except LLMError as e:
        print(f"FAIL  {e}")
        return 1
    print("\n".join(result.lines))
    return 0 if result.ok else 1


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
        labels = {"synthetic_text": "synthetic transcripts (fixtures)",
                  "synthetic_audio": "synthetic audio (built from demo clips)"}
        for origin, n in sorted(m.origins().items()):
            if origin in labels:
                print(f"  of which {labels[origin]}: {n}")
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

    pt = sub.add_parser("transcribe", parents=[common],
                        help="Transcribe registered recordings through the gateway (stereo, per channel)")
    pt.add_argument("--limit", type=int, default=None, help="Transcribe at most N recordings")
    pt.set_defaults(func=cmd_transcribe)

    pr = sub.add_parser("redact", parents=[common],
                        help="Remove personal details from transcribed calls (Presidio)")
    pr.add_argument("--limit", type=int, default=None, help="Redact at most N calls")
    pr.set_defaults(func=cmd_redact)

    pe = sub.add_parser("redaction-report", parents=[common],
                        help="Check redaction against the details planted in the synthetic fixtures")
    pe.add_argument("--model", default=None, help="spaCy model (default redaction.nlp_model)")
    pe.set_defaults(func=cmd_redaction_report, quiet_channels=True)

    pa = sub.add_parser("analyse", parents=[common],
                        help="Analyse redacted calls with the LLM through the gateway")
    pa.add_argument("--limit", type=int, default=None, help="Analyse at most N calls")
    pa.add_argument("--reanalyse", action="store_true",
                    help="Analyse already analysed calls again (for example after a prompt change)")
    pa.set_defaults(func=cmd_analyse)

    pc = sub.add_parser("classify", parents=[common],
                        help="Reclassify analysed calls into scenarios (after editing config/scenarios.yaml)")
    pc.add_argument("--limit", type=int, default=None, help="Classify at most N calls")
    pc.set_defaults(func=cmd_classify)

    pd = sub.add_parser("discover-scenarios", parents=[common],
                        help="Propose a scenario list from real calls (not built yet; needs 200+ calls)")
    pd.set_defaults(func=cmd_discover, quiet_channels=True)

    pv = sub.add_parser("analysis-report", parents=[common],
                        help="Compare analyses with the expected labels of the synthetic calls")
    pv.add_argument("--analysis-dir", type=Path, default=None, help="Folder of analysis files (default paths.analysis)")
    pv.set_defaults(func=cmd_analysis_report, quiet_channels=True)

    pg = sub.add_parser("check-gateway", parents=[common],
                        help="Check the gateway sees the batch key, and refuses an invalid key")
    pg.set_defaults(func=cmd_check_gateway, quiet_channels=True)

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
