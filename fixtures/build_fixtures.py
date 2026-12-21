"""Turn the hand-written dialogues in fixtures/dialogues.yaml into transcript JSON files.

    python3 fixtures/build_fixtures.py            # writes fixtures/transcripts/syn_*.json
    python3 fixtures/build_fixtures.py --check    # fails if the JSON files are out of date
    python3 fixtures/build_fixtures.py --generate-bulk   # rewrite the generated calls, then build

The 12 hand-written calls go to fixtures/transcripts/, the generated ones to transcripts/bulk/.

The words are hand-written; only the timing is generated. Each turn lasts as long as its
words take to say at a normal phone pace (about 130 words a minute), with short gaps
between turns, overlaps for interruptions, and explicit hold music or silence. Random
variation is seeded by the call id, so the output is the same on every run.
Stats (talk time, hold time and method) come from call_analytics/stats.py, the same
code the real pipeline uses.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from call_analytics.config import load_config  # noqa: E402
from call_analytics.schemas import number_segments, transcript_errors  # noqa: E402
from call_analytics.stats import call_stats  # noqa: E402

DIALOGUES = ROOT / "fixtures" / "dialogues.yaml"
OUT_DIR = ROOT / "fixtures" / "transcripts"
PROCESSED_AT = "2026-12-16T00:00:00Z"     # fixed, so rebuilding does not change the files
WORDS_PER_S = {"agent": 2.3, "customer": 2.1}
RING_S = 1.2                              # silence before the agent answers
TAIL_S = 1.5                              # after the last word, before the line closes


def parse_line(raw: str) -> tuple[str, str | float, bool]:
    """'A: text' -> ('agent', text, False); 'C~: text' -> overlap; 'music: 45' -> ('music', 45.0, False)."""
    key, _, value = raw.partition(":")
    key, value = key.strip(), value.strip()
    if key in ("music", "noise", "silence"):
        return key, float(value), False
    overlap = key.endswith("~")
    who = {"A": "agent", "C": "customer"}.get(key.rstrip("~"))
    if who is None or not value:
        raise ValueError(f"Cannot read dialogue line: {raw!r}")
    return who, value, overlap


# ---- generated calls ------------------------------------------------------------------
# `--generate-bulk` writes BULK_COUNTS more calls into dialogues.yaml, below BULK_MARKER, so the
# dashboard has enough calls per scenario. They are put together from the phrases here with a
# fixed seed: less varied than the hand-written calls, and only for filling the dashboard.
# Severity, outcome and mood vary by construction; `expected` records what was intended.
BULK_MARKER = "# ---- generated calls (python3 fixtures/build_fixtures.py --generate-bulk); edit the script, not these ----\n"
BULK_SEED = 20261218
FIRST_BULK_ID = 13
BULK_COUNTS = {
    "Billing dispute": 11, "Payment or double charge": 9, "Delivery or order delay": 10, "Refund status": 8,
    "Account access or login": 8, "Plan or product change": 8, "Cancellation request": 8, "Technical fault": 12,
    "Information request": 7, "Complaint about previous service": 6, "Other": 3,
}
AGENTS = ["Priya", "Marcus", "Aisha", "Tom", "Helena", "Ravi", "Grace", "Owen"]
CUSTOMERS = ["Robert Hughes", "Emma Clarke", "Mohammed Khan", "Laura Bennett", "James Carter", "Olivia Turner",
             "William Foster", "Sophie Morgan", "Arjun Mehta", "Rachel Cooper", "Michael Evans", "Hannah Wright",
             "David Mitchell", "Charlotte Reed", "Anil Sharma", "Jessica Palmer"]

# Per scenario: openings (the customer's problem), question and answer pairs, what the agent does,
# and the severities that make sense for it.
BULK = {
    "Billing dispute": {
        "open": ["I'm looking at my bill and there's a charge on it that I don't recognise at all.",
                 "My latest bill is much higher than usual and I can't see why from the breakdown.",
                 "There's an item on this month's invoice that I never asked for."],
        "qa": [("Which line on the bill is it?", "It's the one near the bottom marked as a one off service fee."),
               ("Has anything changed at home recently?", "Not that I know of, it's the same as every month."),
               ("Do you have the bill in front of you?", "Yes, I've got it open on my laptop now.")],
        "fix": "I can see the fee was added by mistake, so I've adjusted the bill",
        "sev": ["Critical", "High", "Medium", "Medium"]},
    "Payment or double charge": {
        "open": ["I've been charged twice for the same month and I need it sorted.",
                 "My payment failed on the website but the bank shows it has gone through.",
                 "You've taken my money on the wrong date, before the direct debit was due."],
        "qa": [("What date does your bank show?", "It shows the third, and there are two entries side by side."),
               ("Which card did you use?", "The same debit card I always use for this."),
               ("Did you get a confirmation email?", "I got one, but only for the first attempt.")],
        "fix": "I've found the extra payment and reversed it",
        "sev": ["Critical"]},
    "Delivery or order delay": {
        "open": ["My order was meant to arrive on Monday and there's still no sign of it.",
                 "The parcel tracking has said dispatched for over a week now.",
                 "The courier never turned up with my delivery, and I stayed in all day."],
        "qa": [("Is the delivery address the one on your account?", "Yes, it's the same address as always."),
               ("Did the courier leave a card?", "No card, no text, nothing through the door."),
               ("Is anyone usually home in the daytime?", "Yes, I work from home most days.")],
        "fix": "I've booked a new delivery slot for your order",
        "sev": ["Critical", "High", "Medium", "Low"]},
    "Refund status": {
        "open": ["I'm calling to find out where my refund has got to.",
                 "I sent the item back two weeks ago and the refund still hasn't shown up.",
                 "I was told a refund was on its way and I haven't seen it."],
        "qa": [("When did you send the item back?", "On the second, and I kept the proof of postage."),
               ("Which way were you expecting it?", "Back to the card I used at checkout."),
               ("Do you have the return reference?", "I do, it's on the slip in front of me.")],
        "fix": "I've released the refund to your card",
        "sev": ["Critical"]},
    "Account access or login": {
        "open": ["I can't log in to my account, it says my password is wrong every time.",
                 "I'm locked out of the app and the reset email never arrives.",
                 "The sign in page just loops back to itself whenever I try."],
        "qa": [("Which email do you use to sign in?", "The one I gave you a moment ago."),
               ("Are you trying on a phone or a computer?", "I've tried both, it's the same on each."),
               ("Do you see an error message?", "It only says something went wrong.")],
        "fix": "I've reset the security lock and sent a new link",
        "sev": ["High", "Medium"]},
    "Plan or product change": {
        "open": ["I was wondering about upgrading to the faster package.",
                 "I'd like to change my plan to something cheaper from next month.",
                 "I want to switch to the family option and add the extra line."],
        "qa": [("How many people use the service at home?", "There are four of us, mostly in the evenings."),
               ("Is there anything you'd like to keep?", "I'd like to keep the same number if I can."),
               ("When should the change start?", "From the start of next month would suit me.")],
        "fix": "I've set the new plan to start on your next cycle",
        "sev": ["Low", "Low", "Medium"]},
    "Cancellation request": {
        "open": ["I'd like to cancel my subscription, please.",
                 "I want to end my contract, I've found a better deal elsewhere.",
                 "I'm thinking of leaving and I want to know how to cancel."],
        "qa": [("May I ask what has prompted this?", "The price went up and it doesn't feel worth it."),
               ("Are you still within the minimum term?", "I don't think so, it's been over two years."),
               ("Would a lower tariff make a difference?", "It might, depending on what it includes.")],
        "fix": "I've put the cancellation through as you asked",
        "sev": ["Critical"]},
    "Technical fault": {
        "open": ["My broadband keeps dropping out every evening.",
                 "The router has a red light and there's no internet at all.",
                 "The signal has been terrible since the weekend and calls cut off."],
        "qa": [("Have you restarted the router?", "Twice now, and it comes straight back to the same thing."),
               ("Are all your devices affected?", "Every one of them, phones and the laptop."),
               ("What colour are the lights?", "Mostly green, but one of them blinks orange.")],
        "fix": "I've refreshed the line from our side and it's stable now",
        "sev": ["High", "High", "Medium", "Critical"]},
    "Information request": {
        "open": ["I've just got a quick question about your opening hours over the holidays.",
                 "I was wondering whether the service works if I travel abroad.",
                 "I'm just calling to check on how long my current term runs."],
        "qa": [("Is this about a particular product?", "Just the one I already have with you."),
               ("Are you going away soon?", "In a few weeks, so I wanted to know beforehand."),
               ("Would an email summary help?", "That would be handy, yes.")],
        "fix": "I've sent the details over to you by email",
        "sev": ["Low"]},
    "Complaint about previous service": {
        "open": ["I want to make a complaint about how my last call was handled.",
                 "Last time I rang I was promised a letter and nobody ever called or wrote.",
                 "I'm making a complaint, because what I was promised last time hasn't happened."],
        "qa": [("Do you remember when you called?", "It was about two weeks ago, in the afternoon."),
               ("What were you told would happen?", "That someone would write to me within five days."),
               ("Did you get a ticket number?", "I did, I wrote it on the back of an envelope.")],
        "fix": "I've logged your feedback and sent the letter you were expecting",
        "sev": ["High", "Critical", "Medium"]},
    "Other": {
        "open": ["I've had a letter addressed to someone who doesn't live here.",
                 "I'd like to update how my name is spelled on your records.",
                 "A neighbour asked me to pass on that your van is blocking the lane."],
        "qa": [("Whose name is on it?", "Somebody I've never heard of."),
               ("Is it spelled wrong everywhere?", "Only on the letters, as far as I can tell."),
               ("Is it still there now?", "It was a few minutes ago.")],
        "fix": "I've updated our records to put that right",
        "sev": ["Low"]},
}
# What the customer adds to show how serious it is. Critical and High use words a rubric keys on.
IMPACT = {
    "Critical": ["It has cost me money and I'm thinking of going to other providers.",
                 "If this isn't put right I'll cancel and take it to the ombudsman.",
                 "That money matters to me, I have rent to cover."],
    "High": ["This is the third time I've had to ring about it.",
             "It keeps happening and I can't get any work done.",
             "I've had this again and again all week."],
    "Medium": ["I can work round it for now, but it's a nuisance.",
               "It still partly works, so it isn't urgent today.",
               "I've managed so far by using my phone instead."],
    "Low": ["It's nothing urgent, I was only wondering while I had a minute.",
            "No rush at all, just a question while I think of it.",
            "Nothing is wrong, I'm just calling to check."],
}
OPENING_MOOD = {"angry": "I'm really not happy, to be honest.", "frustrated": "I'm honestly fed up with this.",
                "anxious": "I'm a bit worried about it.", "calm": "I hope you can help me with it.",
                "positive": "You've been great before, so I thought I'd ring."}
REPLY = {"angry": "That's not really good enough, is it.", "frustrated": "Right. I've been through hoops already.",
         "anxious": "Okay, I just want to be sure.", "calm": "Yes, that makes sense.",
         "positive": "Lovely, I appreciate you checking."}
CLOSE_GOOD = {"angry": ["Well, that's better. Thank you for actually sorting it.", "Fine. Thanks, I appreciate that."],
              "frustrated": ["Great, thank you, that's a relief.", "Brilliant, thanks for your help."],
              "anxious": ["Oh, I'm so relieved, thank you.", "That's great, thank you very much."],
              "calm": ["Perfect, thank you.", "Lovely, thanks a lot."],
              "positive": ["Brilliant as always, thank you.", "Perfect, I'm thrilled. Thank you."]}
CLOSE_BAD = {"angry": ["Honestly, this is ridiculous. Goodbye.", "Unacceptable. I'm fed up."],
             "frustrated": ["I'm still frustrated, but fine.", "Honestly, I'd hoped for better. Goodbye."],
             "anxious": ["I'm still worried, to be honest.", "All right, but I am worried about it."],
             "calm": ["Okay. I'll wait to hear.", "All right, thanks for trying."],
             "positive": ["Okay, thanks for trying.", "All right, thank you anyway."]}
ENDINGS = {
    "resolved_on_call": ["{fix}. You should see that within a couple of days.",
                         "So to sum up, that's all sorted and confirmed on your account."],
    "escalated": ["I'm not able to finish this myself, so I've raised it with our specialist team.",
                  "They have your notes on {ticket} and they'll take it from here."],
    "callback_promised": ["I need to check one thing with a colleague, so I'll call you back tomorrow.",
                          "Expect that callback by five, and your reference is {ticket}."],
    "unresolved": ["I'm sorry, I can't change that from here today.",
                   "There's nothing more I can do on this call, though your reference is {ticket}."],
}
OUTCOME_WEIGHTS = {"resolved_on_call": 55, "escalated": 20, "callback_promised": 13, "unresolved": 12}
FILLER = [("Let me just open your account notes while we talk.", "Sure, take your time."),
          ("I'm reading through the history now.", "No problem, I'm here."),
          ("The system is a little slow this morning, bear with me.", "That's all right."),
          ("I'm checking the dates against what you've told me.", "Okay."),
          ("Just so I have it right, this started recently?", "Yes, within the last couple of weeks.")]
MONTHS = ["January", "February", "March", "April", "May", "June", "July", "August"]


def bulk_call(number: int, scenario: str, rng: random.Random) -> dict:
    kit = BULK[scenario]
    severity = rng.choice(kit["sev"])
    outcome = rng.choices(list(OUTCOME_WEIGHTS), list(OUTCOME_WEIGHTS.values()))[0]
    if scenario == "Information request":
        mood = rng.choice(["calm", "calm", "positive"])
    else:
        mood = rng.choices(["calm", "frustrated", "angry", "anxious", "positive"], [30, 30, 20, 15, 5])[0]
    agent, customer = rng.choice(AGENTS), rng.choice(CUSTOMERS)
    account = rng.randint(10_000_000, 99_999_999)
    ticket = f"TCK-{rng.randint(100_000, 999_999)}"
    opening = rng.choice(kit["open"])
    went_well = rng.random() < {"resolved_on_call": 0.95, "escalated": 0.45, "callback_promised": 0.55,
                                "unresolved": 0.1}[outcome]
    lines = [f"A: Thank you for calling customer care, you're speaking with {agent}. Who do I have on the line?",
             f"C: It's {customer}.",
             "A: Thank you. Can I take your account number?",
             f"C: It's {account}.",
             "A: And to confirm it's you, what month is your date of birth?",
             f"C: {rng.choice(MONTHS)}.",
             "A: That's confirmed, thank you. How can I help today?",
             f"C: {opening} {OPENING_MOOD[mood]}"]
    if severity in ("Critical", "High") or rng.random() < 0.7:
        lines += ["A: I'm sorry to hear that. How much is this affecting you?", f"C: {rng.choice(IMPACT[severity])}"]
    for question, answer in rng.sample(kit["qa"], rng.randint(2, 3)):
        lines += [f"A: {question}", f"C: {answer}"]
    for said, reply in rng.sample(FILLER, rng.randint(1, 4)):
        lines += [f"A: {said}", f"C: {reply}", f"silence: {rng.randint(3, 8)}"]

    hold = rng.choices(["none", "short", "medium", "long", "quiet"], [30, 25, 22, 13, 10])[0]
    if hold == "quiet":                       # a gap with no music
        lines += ["A: One moment while I look into that for you.", f"silence: {rng.randint(14, 30)}"]
    elif hold != "none":
        low, high = {"short": (25, 60), "medium": (75, 150), "long": (170, 260)}[hold]
        lines += ["A: I'm going to put you on hold for a moment while I look into it.",
                  f"music: {rng.randint(low, high)}", "A: Thank you for holding."]
    lines += ["A: I understand why you called, and here's where we are with it.", f"C: {REPLY[mood]}"]
    fix = kit["fix"]
    for i, text in enumerate(ENDINGS[outcome]):
        lines.append(f"A: {text.format(fix=fix, ticket=ticket)}")
        if i == 0:
            lines.append("C: Okay, and what happens now?")
    if rng.random() < 0.35:
        email = customer.lower().replace(" ", ".") + "@example.com"
        lines += ["A: Which email should the summary go to?", f"C: {email} is fine."]
    elif rng.random() < 0.3:
        lines += ["A: Is there a number we can reach you on?", f"C: 07700 900{rng.randint(0, 999):03d}."]
    lines += ["A: Is there anything else I can help with today?",
              f"C: {rng.choice((CLOSE_GOOD if went_well else CLOSE_BAD)[mood])}",
              "A: Thank you for calling, take care."]
    call_id = f"syn_{number:03d}"
    return {"call_id": call_id, "file_name": f"{call_id}.wav", "bulk": True,
            "expected": {"scenario": scenario, "outcome": outcome, "severity": severity, "customer_mood": mood},
            "lines": lines}


def generate_bulk() -> int:
    rng = random.Random(BULK_SEED)
    order = [name for name, n in BULK_COUNTS.items() for _ in range(n)]
    rng.shuffle(order)
    calls = [bulk_call(FIRST_BULK_ID + i, name, rng) for i, name in enumerate(order)]
    text = DIALOGUES.read_text(encoding="utf-8").split(BULK_MARKER)[0].rstrip() + "\n\n" + BULK_MARKER
    text += yaml.safe_dump(calls, sort_keys=False, allow_unicode=True, width=1000)
    DIALOGUES.write_text(text, encoding="utf-8")
    return len(calls)


def build_call(call: dict, cfg) -> dict:
    rng = random.Random(call["call_id"])
    agent_ch = cfg.agent_channel
    speakers = [
        {"id": 0, "role": "agent", "role_source": "channel", "channel": agent_ch},
        {"id": 1, "role": "customer", "role_source": "channel", "channel": 1 - agent_ch},
    ]
    speaker_id = {"agent": 0, "customer": 1}
    segments: list[dict] = []
    cursor = RING_S          # end of the latest sound
    last_speech_start = 0.0

    for raw in call["lines"]:
        kind, value, overlap = parse_line(raw)
        if kind == "silence":
            cursor += value
            continue
        if kind in ("music", "noise"):
            start = cursor + 0.6
            end = start + value
            segments.append({"start": start, "end": end, "speaker": None,
                             "text": "[Music]" if kind == "music" else "[Noise]"})
            cursor = end
            continue
        words = len(value.split())
        duration = max(1.0, words / WORDS_PER_S[kind] * rng.uniform(0.92, 1.08))
        if overlap:      # starts before the other person has finished
            start = max(last_speech_start + 0.5, cursor - rng.uniform(0.6, 1.2))
        else:
            start = cursor + rng.uniform(0.4, 1.4)
        end = start + duration
        segments.append({"start": start, "end": end, "speaker": speaker_id[kind], "text": value})
        last_speech_start = start
        cursor = max(cursor, end)

    for s in segments:
        s["start"], s["end"] = round(s["start"], 2), round(s["end"], 2)
    segments.sort(key=lambda s: s["start"])
    segments = number_segments(segments)
    stats = call_stats(segments, speakers, cfg.get("hold.music_tags", ["[Music]"]),
                       cfg.get("hold.silence_threshold_s", 10))
    return {
        "call_id": call["call_id"],
        "synthetic": True,
        "source": {"type": "fixture", "file_name": call["file_name"], "sha256": None},
        "audio": {"duration_s": round(cursor + TAIL_S, 2), "channels": 2, "sample_rate_hz": 8000},
        "processing": {"asr_model": "synthetic-fixture", "transcription_mode": "fixture",
                       "hotwords_version": None, "redaction": None, "processed_at": PROCESSED_AT},
        "speakers": speakers,
        "segments": segments,
        "stats": stats,
        "redactions": {},
    }


def render(doc: dict) -> str:
    return json.dumps(doc, indent=2, ensure_ascii=False) + "\n"


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--check", action="store_true", help="Only check the files are up to date")
    p.add_argument("--generate-bulk", action="store_true",
                   help="Rewrite the generated calls in dialogues.yaml first, then build")
    args = p.parse_args()
    if args.generate_bulk:
        print(f"generated {generate_bulk()} calls into {DIALOGUES.name}")
    cfg = load_config()
    calls = yaml.safe_load(DIALOGUES.read_text(encoding="utf-8"))
    (OUT_DIR / "bulk").mkdir(parents=True, exist_ok=True)
    stale = []
    for call in calls:
        doc = build_call(call, cfg)
        errors = transcript_errors(doc, cfg.get("non_speech_tags"))
        if errors:
            print(f"{call['call_id']}: " + "; ".join(errors), file=sys.stderr)
            return 1
        out = (OUT_DIR / "bulk" if call.get("bulk") else OUT_DIR) / f"{call['call_id']}.json"
        text = render(doc)
        if args.check:
            if not out.exists() or out.read_text(encoding="utf-8") != text:
                stale.append(out.name)
            continue
        out.write_text(text, encoding="utf-8")
        if call.get("bulk"):
            continue
        st = doc["stats"]
        print(f"{out.name}: {doc['audio']['duration_s'] / 60:4.1f} min, {len(doc['segments']):2d} segments, "
              f"hold {st['hold_time_s']:5.1f} s ({st['hold_method']})")
    if stale:
        print("Out of date, run python3 fixtures/build_fixtures.py: " + ", ".join(stale), file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
