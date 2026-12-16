"""Create a LiteLLM virtual key that enforces the case-study limits (30 RPM, 30k TPM),
or, for an alias listed in gateway/key_limits.yaml, that alias's limits and models.

Needs the gateway running with a database (DATABASE_URL set, see gateway/README section
in docs/runbook.md). Uses only the standard library.

Usage:
    python gateway/create_key.py --alias board-meetings
    python gateway/create_key.py --alias test --rpm 3        # small limit to see a 429 quickly
    python gateway/create_key.py --alias call-analytics-batch   # the batch key; limits from key_limits.yaml
Prints the new key (sk-...). Give it to the demo client as TRANSCRIBE_API_KEY, or for the
batch key to call_analytics as CALL_ANALYTICS_API_KEY.
"""
import argparse
import json
import os
import sys
import urllib.error
import urllib.request
from pathlib import Path

import yaml
from dotenv import load_dotenv

load_dotenv()


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--gateway", default=os.getenv("GATEWAY_URL", "http://localhost:4000"))
    p.add_argument("--master-key", default=os.getenv("LITELLM_MASTER_KEY"))
    p.add_argument("--alias", required=True, help="who or what the key is for")
    p.add_argument("--model", "--models", dest="models", nargs="+", default=None,
                   help="models the key may use (default vibevoice-asr, or the alias's list in key_limits.yaml)")
    p.add_argument("--rpm", type=int, default=None)
    p.add_argument("--tpm", type=int, default=None)
    args = p.parse_args()
    listed = {}
    limits_file = Path(__file__).with_name("key_limits.yaml")
    if limits_file.exists():
        listed = (yaml.safe_load(limits_file.read_text()) or {}).get(args.alias) or {}
    args.models = args.models or listed.get("models") or ["vibevoice-asr"]
    args.rpm = args.rpm or listed.get("rpm") or 30
    args.tpm = args.tpm or listed.get("tpm") or 30000
    if not args.master_key:
        sys.exit("Set LITELLM_MASTER_KEY (in .env) or pass --master-key")

    body = {"key_alias": args.alias, "models": args.models,
            "rpm_limit": args.rpm, "tpm_limit": args.tpm}
    req = urllib.request.Request(
        f"{args.gateway.rstrip('/')}/key/generate", data=json.dumps(body).encode(),
        headers={"Authorization": f"Bearer {args.master_key}", "Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=30) as r:
            out = json.load(r)
    except urllib.error.HTTPError as e:
        sys.exit(f"Gateway refused ({e.code}): {e.read().decode()[:300]}\n"
                 "Is DATABASE_URL set for the gateway? Virtual keys need the database.")
    print(out["key"])
    print(f"alias={args.alias} models={','.join(args.models)} rpm_limit={args.rpm} tpm_limit={args.tpm}", file=sys.stderr)


if __name__ == "__main__":
    main()
