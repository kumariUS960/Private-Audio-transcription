"""Send one audio file straight to vLLM (bypassing the gateway) and time it.

Usage:
    python serving/test_request.py samples/short.wav --hotwords "Acme,DGX Spark"
"""
import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "client"))
from transcribe import transcribe  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("audio")
    p.add_argument("--base-url", default="http://localhost:8000/v1")
    p.add_argument("--model", default="vibevoice-asr")
    p.add_argument("--hotwords", default="")
    args = p.parse_args()

    hotwords = [h.strip() for h in args.hotwords.split(",") if h.strip()]
    t0 = time.time()
    first = None
    count = 0
    for seg in transcribe(args.audio, hotwords=hotwords, base_url=args.base_url,
                          api_key="not-needed", model=args.model):
        if first is None:
            first = time.time() - t0
        count += 1
        print(f"[{seg['start']:7.2f}-{seg['end']:7.2f}] {seg['speaker']}: {seg['text']}")
    total = time.time() - t0
    print(f"\n{count} segments | first segment after {first or 0:.1f}s | total {total:.1f}s")


if __name__ == "__main__":
    main()
