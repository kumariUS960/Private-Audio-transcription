"""Command line entry point.

    python -m call_analytics ingest --source ./data/incoming
    python -m call_analytics transcribe
    python -m call_analytics redact
    python -m call_analytics analyse [--reanalyse]
    python -m call_analytics classify
    python -m call_analytics analysis-report
    python -m call_analytics load-db
    python -m call_analytics aggregates [--origin real] [--json] [--scenario NAME]
    python -m call_analytics status

Every command reads config/call_analytics.yaml (or --config) and is safe to rerun.
"""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from .config import ConfigError, load_config
from .safe import safe_error, setup_logging
from .ingest import ingest, ingest_fixtures, make_source
from .manifest import Manifest

log = logging.getLogger("call_analytics")


def cmd_ingest(args, cfg) -> int:
    if args.from_fixtures:
        with Manifest(cfg.path("manifest_db")) as m:
            summary = ingest_fixtures(cfg, m, args.source)
            failed = summary.failed
            print(f"Ingest fixtures (synthetic): {summary.line()}")
            bulk = cfg.path("fixtures") / "bulk"
            if args.source is None and bulk.is_dir():        # the generated calls
                more = ingest_fixtures(cfg, m, bulk)
                failed += more.failed
                print(f"Ingest generated fixtures (synthetic): {more.line()}")
        return 1 if failed else 0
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


def cmd_load_db(args, cfg) -> int:
    from .db import load_db
    db = cfg.path("manifest_db")
    if db.exists():
        with Manifest(db) as m:
            summary = load_db(cfg, m)
    else:
        summary = load_db(cfg)
    print(f"Load DB ({cfg.path('analytics_db')}): {summary.line()}")
    return 0


def _ids(ids: list[str], limit: int = 6) -> str:
    return ", ".join(ids[:limit]) + (f", +{len(ids) - limit} more" if len(ids) > limit else "")


def _warn_mixed_origins(args, origins: set[str]) -> None:
    if args.origin or len(origins) < 2:
        return
    print(f"WARNING: origins are mixed in these numbers ({', '.join(sorted(origins))}). Use --origin to see one.",
          file=sys.stderr if args.json else sys.stdout)       # keep --json output valid


def cmd_aggregates(args, cfg) -> int:
    import json as _json
    from .aggregates import Filters, all_aggregates, drill_down
    from .db import connect
    path = cfg.path("analytics_db")
    if not path.exists():
        print(f"No analytics database yet ({path}). Run: python -m call_analytics load-db")
        return 0
    f = Filters(origins=args.origin, backends=args.backend, asr_backends=args.asr_backend,
                scenario=args.scenario, min_group_size=int(cfg.get("aggregates.min_group_size", 5)))
    conn = connect(path)
    try:
        if args.scenario or args.severity or args.outcome:
            rows = drill_down(conn, f, args.severity, args.outcome)
            _warn_mixed_origins(args, {r["origin"] for r in rows})
            if args.json:
                print(_json.dumps(rows, indent=2))
            else:
                print(f"{len(rows)} calls")
                for r in rows:
                    print(f"  {r['call_id']}  [{r['origin']}, {r['backend']}] {r['scenario']} | "
                          f"{r['worst_severity']} | {r['outcome']} | {r['call_reason']}")
            return 0
        agg = all_aggregates(conn, f)
    finally:
        conn.close()
    _warn_mixed_origins(args, {o for o, n in agg["summary"]["by_origin"].items() if n})
    if args.json:
        print(_json.dumps(agg, indent=2))
        return 0
    s = agg["summary"]
    print(f"Origins: {', '.join(agg['origins'])}  (calls: " +
          ", ".join(f"{k} {v}" for k, v in s["by_origin"].items()) + ")")
    print(f"Analysis backends: {', '.join(agg['backends']) or 'none'}")
    print(f"Transcription backends: {', '.join(agg['asr_backends']) or 'none'}")
    print(f"Groups under {agg['min_group_size']} calls show counts only.\n")

    def pct(card: dict) -> str:
        if card["value"] is None:
            return f"{card['count']} of {card['n']} (too few for a percentage)"
        return f"{card['value']:.0%} ({card['count']} of {card['n']})"

    def avg(value, n: int, unit: str = "") -> str:
        return f"not shown (n={n})" if value is None else f"{value}{unit} (n={n})"

    print(f"Calls analysed: {s['calls_analysed']['value']}")
    print(f"Resolved on the call: {pct(s['share_resolved_on_call'])}")
    c = s["avg_sentiment_change"]
    print(f"Average sentiment change: {avg(c['value'], c['n'])}; "
          f"{len(c['excluded_call_ids'])} calls without sentiment left out")
    print(f"Share with a Critical problem: {pct(s['share_critical'])}")
    h = s["avg_hold_time_s"]
    print(f"Average hold time: {avg(h['value'], h['n'], ' s')}\n")
    print("| Scenario | Calls | Resolved | Avg sentiment start / end / change | Avg hold (s) | Call ids |")
    print("|---|---|---|---|---|---|")
    res = {r["scenario"]: r for r in agg["resolution_rate"]}
    sen = {r["scenario"]: r for r in agg["sentiment_change"]}
    hold = {r["scenario"]: r for r in agg["hold_time"]["by_scenario"]}
    for r in agg["calls_by_scenario"]:
        sc = r["scenario"]
        x, se, ho = res[sc], sen[sc], hold[sc]
        rate = f"{x['resolved']} of {x['n']}" + ("" if x["rate"] is None else f" ({x['rate']:.0%})")
        mood = f"n={se['n']}" if se["small_group"] else (
            f"{se['avg_start']} / {se['avg_end']} / {se['avg_change']} (n={se['n']})")
        hold_txt = f"n={ho['n']}" if ho["small_group"] else f"{ho['avg_hold_time_s']} (n={ho['n']})"
        print(f"| {sc} | {r['calls']} | {rate} | {mood} | {hold_txt} | {_ids(r['call_ids'])} |")
    print("\n| Scenario | Worst severity | Calls | Call ids |\n|---|---|---|---|")
    for r in agg["severity_mix"]:
        print(f"| {r['scenario']} | {r['severity']} | {r['calls']} | {_ids(r['call_ids'])} |")
    print("\n" + agg["resolution_definition"])
    return 0


def cmd_chat(args, cfg) -> int:
    """Ask the chat one question and print the answer, the function and arguments it chose, and the call ids."""
    import json as _json
    from .aggregates import DEFAULT_MIN_GROUP_SIZE
    from .chat import ask, make_llm
    from .chat_tools import ChatTools, product_names
    from .db import NoDatabase
    from .llm import LLMError
    origin = args.origin or cfg.get("dashboard.default_origin", "synthetic_text")
    try:
        tools = ChatTools(cfg.path("analytics_db"), origin, int(cfg.get("aggregates.min_group_size", DEFAULT_MIN_GROUP_SIZE)),
                          products=product_names(cfg))
    except NoDatabase:
        print("No analytics database yet. Run: python -m call_analytics load-db")
        return 1
    try:
        with tools.conn:
            if not tools.conn.execute("SELECT 1 FROM calls WHERE origin=?", (origin,)).fetchone():
                present = [r[0] for r in tools.conn.execute("SELECT DISTINCT origin FROM calls ORDER BY 1")]
                print(f"There are no calls with origin {origin}. Present: {', '.join(present) or 'none'}. Use --origin.")
                return 1
        try:
            llm = make_llm(cfg)
        except LLMError as e:
            print(f"Error: {e}")
            return 1
        answer = ask(args.question, tools, llm)
    finally:
        tools.close()
    print(answer.text)
    if answer.footer(ids=False):
        print("\n" + answer.footer(ids=False))
    print(f"\nStatus: {answer.status}")
    if answer.function:
        print(f"Function: {answer.function}")
        print(f"Arguments: {_json.dumps(answer.arguments)}")
    if answer.call_ids:
        print(f"Call ids ({len(answer.call_ids)}): " + ", ".join(answer.call_ids))
    for c in answer.cites[:10]:
        print(f"Evidence: {c['call_id']} segment {c['segment_id']} ({c['start']:.0f} s to {c['end']:.0f} s)")
    return 1 if answer.status == "error" else 0


def cmd_chat_eval(args, cfg) -> int:
    """Run the 20 evaluation questions through the chat's route step and print the score per category."""
    from .aggregates import DEFAULT_MIN_GROUP_SIZE
    from .chat import make_llm
    from .chat_eval import evaluate, format_report, load_questions
    from .chat_tools import ChatTools, product_names
    from .db import NoDatabase
    from .llm import LLMError
    origin = args.origin or cfg.get("dashboard.default_origin", "synthetic_text")
    try:
        tools = ChatTools(cfg.path("analytics_db"), origin, int(cfg.get("aggregates.min_group_size", DEFAULT_MIN_GROUP_SIZE)),
                          products=product_names(cfg))
    except NoDatabase:
        print("No analytics database yet. Run: python -m call_analytics load-db")
        return 1
    try:
        key = "chat.heldout_questions_file" if args.set == "heldout" else "chat.questions_file"
        report = evaluate(load_questions(cfg.resolve(cfg.require(key))), tools, make_llm(cfg))
    except LLMError as e:
        print(f"Error: {e}")
        return 1
    finally:
        tools.close()
    print(format_report(report))
    return 0


def cmd_build_knowledge(args, cfg) -> int:
    """Build draft training material per scenario from the analysed calls (batch key, call-analytics-llm)."""
    from .db import NoDatabase
    from .knowledge import KnowledgeError, build_knowledge
    from .llm import LLMError
    try:
        summary = build_knowledge(cfg, args.scenario, args.origin)
    except NoDatabase:
        print("No analytics database yet. Run: python -m call_analytics load-db")
        return 1
    except (KnowledgeError, LLMError) as e:
        print(f"Error: {e}")
        return 1
    for r in summary.results:
        print(r.line())
    print(f"Knowledge: {summary.done} scenarios built, {summary.skipped} not enough calls yet, {summary.failed} failed. "
          "New items are drafts: review them on the dashboard Knowledge page.")
    return 1 if summary.failed else 0


def cmd_export_knowledge(args, cfg) -> int:
    """Write one markdown file per scenario with the items of one status (default approved)."""
    from .knowledge import KnowledgeError, NoKnowledge, export_markdown
    try:
        files = export_markdown(cfg, args.status, args.scenario, args.origin, args.out)
    except NoKnowledge:
        print("No knowledge base yet. Run: python -m call_analytics build-knowledge")
        return 1
    except KnowledgeError as e:
        print(f"Error: {e}")
        return 1
    for f in files:
        print(f"Wrote {f}")
    print(f"Exported {len(files)} scenario file(s), status {args.status}." if files else f"No {args.status} items to export.")
    return 0


def cmd_check_gateway(args, cfg) -> int:
    import os
    from dotenv import load_dotenv
    from .gateway_check import check_chat_gateway, check_gateway
    from .llm import LLMError
    try:
        result = check_gateway(cfg)
    except LLMError as e:
        print(f"FAIL  {e}")
        return 1
    print("\n".join(result.lines))
    ok = result.ok
    load_dotenv()
    if os.getenv(cfg.get("gateway.chat_api_key_env", "CALL_ANALYTICS_CHAT_API_KEY")):
        try:
            chat = check_chat_gateway(cfg)
        except LLMError as e:
            print(f"FAIL  {e}")
            return 1
        print("\n".join(chat.lines))
        ok &= chat.ok
    else:
        print("      chat key not set (CALL_ANALYTICS_CHAT_API_KEY): chat checks skipped")
    return 0 if ok else 1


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
        failed = m.failed_rows()
        if failed:
            print("  failed recordings (call id, stage, attempts, error):")
            for r in failed[:20]:
                error = (r["error"] or "")
                error = error if len(error) <= 110 else error[:107] + "..."
                print(f"    {r['file_id']}  {r['failed_stage']}  attempts={r['attempts']}  {error}")
            if len(failed) > 20:
                print(f"    ... and {len(failed) - 20} more")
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
                    help="Load the synthetic transcripts in fixtures/transcripts/ (and bulk/) as already transcribed, "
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

    pl = sub.add_parser("load-db", parents=[common],
                        help="Load analysed calls into the analytics database (replaces each call's rows)")
    pl.set_defaults(func=cmd_load_db, quiet_channels=True)

    pq = sub.add_parser("aggregates", parents=[common],
                        help="Dashboard numbers from the analytics database, each with its call ids")
    pq.add_argument("--origin", action="append", choices=["real", "synthetic_text", "synthetic_audio"],
                    help="Only calls of this origin (repeat for several; default all)")
    pq.add_argument("--backend", action="append",
                    help="Only calls analysed by this backend, e.g. mock-llm (repeat for several)")
    pq.add_argument("--asr-backend", action="append",
                    help="Only calls transcribed by this backend, e.g. mock-vibevoice (repeat for several)")
    pq.add_argument("--json", action="store_true", help="Print JSON with every call id")
    pq.add_argument("--scenario", help="Drill down: list the calls of this scenario")
    pq.add_argument("--severity", help="Drill down: calls whose worst problem has this severity")
    pq.add_argument("--outcome", help="Drill down: calls with this outcome")
    pq.set_defaults(func=cmd_aggregates, quiet_channels=True)

    pc = sub.add_parser("chat", parents=[common],
                        help="Ask the chat a question about the call analytics (answers from fixed query functions)")
    pc.add_argument("question", help="The question, in quotes")
    pc.add_argument("--origin", choices=["real", "synthetic_text", "synthetic_audio"],
                    help="Which calls to ask about (default dashboard.default_origin); origins are never mixed")
    pc.set_defaults(func=cmd_chat, quiet_channels=True)

    pe = sub.add_parser("chat-eval", parents=[common],
                        help="Score the chat's router on the evaluation questions (chat.questions_file; needs the chat key)")
    pe.add_argument("--origin", choices=["real", "synthetic_text", "synthetic_audio"])
    pe.add_argument("--set", choices=["main", "heldout"], default="main",
                    help="Which question set: main (20, the router was built with these) or heldout (10, not tuned for)")
    pe.set_defaults(func=cmd_chat_eval, quiet_channels=True)

    pk = sub.add_parser("build-knowledge", parents=[common],
                        help="Build draft training material per scenario from the analysed calls (batch key)")
    pk.add_argument("--scenario", action="append", help="Only this scenario (repeat for several)")
    pk.add_argument("--origin", choices=["real", "synthetic_text", "synthetic_audio"],
                    help="Which calls to learn from (default dashboard.default_origin); origins are never mixed")
    pk.set_defaults(func=cmd_build_knowledge)

    px = sub.add_parser("export-knowledge", parents=[common], help="Export knowledge items as markdown, one file per scenario")
    px.add_argument("--status", choices=["approved", "draft", "all"], default="approved")
    px.add_argument("--format", choices=["md"], default="md", help="Markdown only for now")
    px.add_argument("--scenario", action="append")
    px.add_argument("--origin", choices=["real", "synthetic_text", "synthetic_audio"])
    px.add_argument("--out", help="Folder (default paths.knowledge_export, data/knowledge)")
    px.set_defaults(func=cmd_export_knowledge)

    pg = sub.add_parser("check-gateway", parents=[common],
                        help="Check the gateway sees the batch key, and refuses an invalid key")
    pg.set_defaults(func=cmd_check_gateway, quiet_channels=True)

    ps = sub.add_parser("status", parents=[common], help="Show how many recordings are at each stage")
    ps.set_defaults(func=cmd_status, quiet_channels=True)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    setup_logging(getattr(args, "verbose", False))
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
    except Exception as e:      # last resort: the error goes through the same sanitiser as every other
        log.error("Command failed: %s", e, exc_info=bool(getattr(args, "verbose", False)))
        print(f"Error: {safe_error(e)}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
