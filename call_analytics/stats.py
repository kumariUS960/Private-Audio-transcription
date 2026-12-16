"""Per-call numbers computed from the merged timeline: talk time per role and hold time.

Hold time (review decision 4):
  * `music_tags`: when the transcript has hold-music tags ([Music] by default), hold time is
    the time they cover, overlaps between channels counted once.
  * `both_silent`: otherwise, gaps between speech on either channel longer than
    hold.silence_threshold_s (10 s) are counted as hold. Only gaps between the first and the
    last speech of the call count: silence before the call starts and after it ends is not
    hold. Speech periods come from the audio when available (audio.speech_intervals on both
    channels, M2b), else from the transcript segments (fixtures). Non-speech tags such as
    [Noise] are not speech.
  * `none`: neither found.
The method used is stored in stats.hold_method.
"""
from __future__ import annotations


def merge_intervals(intervals: list[tuple[float, float]]) -> list[tuple[float, float]]:
    merged: list[list[float]] = []
    for start, end in sorted(intervals):
        if merged and start <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])
    return [(a, b) for a, b in merged]


def covered(intervals: list[tuple[float, float]]) -> float:
    return sum(b - a for a, b in merge_intervals(intervals))


def hold_time(segments: list[dict], music_tags: list[str], silence_threshold_s: float,
              speech: list[tuple[float, float]] | None = None) -> tuple[float, str]:
    """`speech`: speech periods measured from the audio of both channels; None uses the segments."""
    music = [(s["start"], s["end"]) for s in segments if s["speaker"] is None and s["text"] in music_tags]
    if music:
        return round(covered(music), 2), "music_tags"
    if speech is None:
        speech = [(s["start"], s["end"]) for s in segments if s["speaker"] is not None]
    speech = merge_intervals(speech)
    gaps = [b_start - a_end for (_, a_end), (b_start, _) in zip(speech, speech[1:])]
    long_gaps = [g for g in gaps if g > silence_threshold_s]
    if long_gaps:
        return round(sum(long_gaps), 2), "both_silent"
    return 0.0, "none"


def call_stats(segments: list[dict], speakers: list[dict], music_tags: list[str],
               silence_threshold_s: float, speech: list[tuple[float, float]] | None = None) -> dict:
    role_of = {s["id"]: s["role"] for s in speakers}
    talk = {"agent": [], "customer": []}
    for seg in segments:
        role = role_of.get(seg["speaker"])
        if role in talk:
            talk[role].append((seg["start"], seg["end"]))
    hold, method = hold_time(segments, music_tags, silence_threshold_s, speech)
    return {"hold_time_s": hold, "hold_method": method,
            "agent_talk_s": round(covered(talk["agent"]), 2),
            "customer_talk_s": round(covered(talk["customer"]), 2)}
