"""Fake model server with the same API as vLLM, so the gateway and app can be
built and tested without a GPU.

It accepts an OpenAI-style chat request with audio and streams back fake
transcript segments (one JSON object per line), using any hotwords it finds
in the prompt so you can see them flow through.

Run:  python gateway/mock_backend.py      (listens on http://localhost:8001)
"""
import json
import re
import time
import uuid

import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, StreamingResponse

MODEL_NAME = "vibevoice-asr"
app = FastAPI(title="Mock VibeVoice-ASR")

SCRIPT = [
    ("S1", "Good morning everyone, let's get started with the review."),
    ("S2", "Thanks. First item is the rollout of {hw0} to the London team."),
    ("S1", "How is the latency looking after the last change?"),
    ("S3", "Roughly real time now, and the {hw1} numbers are stable."),
    ("S2", "Great, let's capture that as an action for next week."),
]


def fake_segments(hotwords: list[str]) -> list[dict]:
    hw = (hotwords + ["the new platform", "pipeline"])[:2]
    segs, t = [], 0.0
    for speaker, text in SCRIPT:
        text = text.format(hw0=hw[0], hw1=hw[1])
        dur = round(len(text.split()) * 0.4, 1)
        segs.append({"speaker": speaker, "start": round(t, 1), "end": round(t + dur, 1), "text": text})
        t += dur + 0.3
    return segs


def extract_hotwords(messages: list[dict]) -> list[str]:
    for msg in messages:
        content = msg.get("content")
        parts = content if isinstance(content, list) else [{"type": "text", "text": content or ""}]
        for part in parts:
            if part.get("type") == "text":
                m = re.search(r"spell them exactly like this: (.+?)\.?$", part["text"], re.M)
                if m:
                    return [h.strip() for h in m.group(1).split(",") if h.strip()]
    return []


def has_audio(messages: list[dict]) -> bool:
    return any(
        isinstance(m.get("content"), list)
        and any(p.get("type") in ("input_audio", "audio_url") for p in m["content"])
        for m in messages
    )


@app.get("/v1/models")
def models():
    return {"object": "list", "data": [{"id": MODEL_NAME, "object": "model", "owned_by": "mock"}]}


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/v1/chat/completions")
async def chat(request: Request):
    body = await request.json()
    messages = body.get("messages", [])
    if not has_audio(messages):
        return JSONResponse({"error": {"message": "No audio content part in request"}}, status_code=400)

    lines = [json.dumps(s) for s in fake_segments(extract_hotwords(messages))]
    cid = f"chatcmpl-{uuid.uuid4().hex[:12]}"
    created = int(time.time())

    if not body.get("stream"):
        return {
            "id": cid, "object": "chat.completion", "created": created, "model": MODEL_NAME,
            "choices": [{"index": 0, "finish_reason": "stop",
                         "message": {"role": "assistant", "content": "\n".join(lines)}}],
            "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
        }

    def gen():
        def chunk(delta, finish=None):
            return "data: " + json.dumps({
                "id": cid, "object": "chat.completion.chunk", "created": created, "model": MODEL_NAME,
                "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
            }) + "\n\n"

        yield chunk({"role": "assistant", "content": ""})
        for line in lines:
            time.sleep(0.4)  # pretend we're processing audio
            yield chunk({"content": line + "\n"})
        yield chunk({}, "stop")
        yield "data: [DONE]\n\n"

    return StreamingResponse(gen(), media_type="text/event-stream")


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8001)
