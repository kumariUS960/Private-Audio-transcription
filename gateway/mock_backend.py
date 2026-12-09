"""Fake model server that behaves like the real VibeVoice-ASR vLLM plugin, so the
gateway and app can be built and tested without a GPU.

What it copies from the real thing (github.com/microsoft/VibeVoice, vllm_plugin):
  * audio must arrive as an `audio_url` content part with a base64 data URI
  * hotwords are read from the prompt's "with extra info: ..." phrase
  * the answer is ONE JSON array with VibeVoice's keys and 0-based speaker IDs:
      [{"Start time": 0.0, "End time": 4.2, "Speaker ID": 0, "Content": "..."}, ...]
  * streamed in small, uneven pieces that cut through keys and words, like tokens
  * the stream ends with a finish_reason "stop" chunk, then [DONE]
    (LiteLLM raises "Stream ended before a finish_reason was received" without it)

Run:  python gateway/mock_backend.py      (listens on http://localhost:8001)
      MOCK_LOOP=1 python gateway/mock_backend.py
          the first answer gets stuck repeating a phrase (like the real model sometimes
          does on long audio) at temperature 0; retries (temperature > 0 or an assistant
          prefix) finish normally.
          Use it to demo the client's loop recovery.
"""
import os
import json
import random
import re
import time
import uuid

import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, StreamingResponse

# Accept both names: "vibevoice" is what Microsoft's launcher serves,
# "vibevoice-asr" is what clients use when they skip the gateway.
MODEL_NAMES = ["vibevoice", "vibevoice-asr"]
app = FastAPI(title="Mock VibeVoice-ASR")

SCRIPT = [
    (0, "Good morning everyone, let's get started with the review."),
    (1, "Thanks. First item is the rollout of {hw0} to the London team."),
    (0, "How is the latency looking after the last change?"),
    (2, "Roughly real time now, and the {hw1} numbers are stable."),
    (1, "Great, let's capture that as an action for next week."),
]


def fake_segments(hotwords: list[str], duration: float | None) -> list[dict]:
    # each slot has its own fallback, so one hotword never gives "the the new platform"
    hw = [hotwords[0] if len(hotwords) > 0 else "the new platform",
          hotwords[1] if len(hotwords) > 1 else "pipeline"]
    segs, t = [], 0.0
    for speaker, text in SCRIPT:
        text = text.format(hw0=hw[0], hw1=hw[1])
        dur = round(len(text.split()) * 0.4, 2)
        segs.append({"Start time": round(t, 2), "End time": round(t + dur, 2),
                     "Speaker ID": speaker, "Content": text})
        t += dur + 0.3
    if duration:  # stretch the fake timeline to the real audio length
        scale = duration / max(segs[-1]["End time"], 0.01)
        for s in segs:
            s["Start time"] = round(s["Start time"] * scale, 2)
            s["End time"] = round(s["End time"] * scale, 2)
    return segs


def user_text(messages: list[dict]) -> str:
    for msg in messages:
        content = msg.get("content")
        if isinstance(content, list):
            for part in content:
                if part.get("type") == "text":
                    return part.get("text", "")
    return ""


def extract_hotwords(prompt: str) -> list[str]:
    m = re.search(r"with extra info: (.+?)\n", prompt)
    return [h.strip() for h in m.group(1).split(",") if h.strip()] if m else []


def extract_duration(prompt: str) -> float | None:
    m = re.search(r"This is a ([\d.]+) seconds audio", prompt)
    return float(m.group(1)) if m else None


def audio_problem(messages: list[dict]) -> str | None:
    """Same rule as the real plugin: one audio_url part holding a base64 data URI."""
    parts = [p for m in messages if isinstance(m.get("content"), list) for p in m["content"]]
    if any(p.get("type") == "input_audio" for p in parts):
        return "Got an 'input_audio' part. VibeVoice expects 'audio_url' with a base64 data URI."
    urls = [p.get("audio_url", {}).get("url", "") for p in parts if p.get("type") == "audio_url"]
    if not urls:
        return "No audio_url part in messages"
    if not urls[0].startswith("data:") or ";base64," not in urls[0]:
        return "audio_url must be a base64 data URI"
    return None


def pieces(text: str):
    """Cut text into uneven 1-8 character pieces, like streamed tokens."""
    i = 0
    while i < len(text):
        n = random.randint(1, 8)
        yield text[i:i + n]
        i += n


@app.get("/v1/models")
def models():
    return {"object": "list",
            "data": [{"id": n, "object": "model", "owned_by": "mock"} for n in MODEL_NAMES]}


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/v1/chat/completions")
async def chat(request: Request):
    body = await request.json()
    messages = body.get("messages", [])
    problem = audio_problem(messages)
    if problem:
        return JSONResponse({"error": {"message": problem}}, status_code=400)

    prompt = user_text(messages)
    segs = fake_segments(extract_hotwords(prompt), extract_duration(prompt))
    answer = json.dumps(segs, ensure_ascii=False)
    prefix = next((m["content"] for m in messages if m.get("role") == "assistant"), None)
    if prefix:  # continuation after a loop: carry on after the segments already given
        done = prefix.count('"Content"')
        answer = json.dumps(segs[done:], ensure_ascii=False)
    elif os.getenv("MOCK_LOOP") == "1" and not body.get("temperature"):  # retries sample, and escape
        stuck = dict(segs[3], Content="")
        answer = (answer[:-1].rsplit("}, {", 2)[0] + "}, " + json.dumps(stuck)[:-2]
                  + "and the numbers are " * 60)
    model = body.get("model", MODEL_NAMES[0])
    cid = f"chatcmpl-{uuid.uuid4().hex[:12]}"
    created = int(time.time())

    if not body.get("stream"):
        return {
            "id": cid, "object": "chat.completion", "created": created, "model": model,
            "choices": [{"index": 0, "finish_reason": "stop",
                         "message": {"role": "assistant", "content": answer}}],
            "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
        }

    def gen():
        def chunk(delta, finish=None):
            return "data: " + json.dumps({
                "id": cid, "object": "chat.completion.chunk", "created": created, "model": model,
                "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
            }) + "\n\n"

        yield chunk({"role": "assistant", "content": ""})
        for piece in pieces(answer):
            time.sleep(0.02)  # pretend we're decoding (~1.5 s for the whole answer)
            yield chunk({"content": piece})
        yield chunk({}, "stop")
        yield "data: [DONE]\n\n"

    return StreamingResponse(gen(), media_type="text/event-stream")


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8001)
