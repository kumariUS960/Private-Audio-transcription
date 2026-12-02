"""Create a LiteLLM virtual key that enforces the case-study limits (30 RPM, 30k TPM).

Needs the gateway running with a database (DATABASE_URL set, see gateway/README section
in docs/runbook.md). Uses only the standard library.

Usage:
    python gateway/create_key.py --alias board-meetings
    python gateway/create_key.py --alias test --rpm 3        # small limit to see a 429 quickly
Prints the new key (sk-...). Give it to the client as TRANSCRIBE_API_KEY.
"""
import argparse
import json
import os
import sys
import urllib.error
import urllib.request

from dotenv import load_dotenv

load_dotenv()


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--gateway", default=os.getenv("GATEWAY_URL", "http://localhost:4000"))
    p.add_argument("--master-key", default=os.getenv("LITELLM_MASTER_KEY"))
    p.add_argument("--alias", required=True, help="who or what the key is for")
    p.add_argument("--model", default="vibevoice-asr")
    p.add_argument("--rpm", type=int, default=30)
    p.add_argument("--tpm", type=int, default=30000)
    args = p.parse_args()
    if not args.master_key:
        sys.exit("Set LITELLM_MASTER_KEY (in .env) or pass --master-key")

    body = {"key_alias": args.alias, "models": [args.model],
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
    print(f"alias={args.alias} model={args.model} rpm_limit={args.rpm} tpm_limit={args.tpm}", file=sys.stderr)


if __name__ == "__main__":
    main()
