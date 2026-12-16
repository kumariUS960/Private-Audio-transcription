from call_analytics.stats import call_stats, hold_time, merge_intervals

SPEAKERS = [{"id": 0, "role": "agent", "role_source": "channel", "channel": 0},
            {"id": 1, "role": "customer", "role_source": "channel", "channel": 1}]


def seg(start, end, speaker, text="hello"):
    return {"start": start, "end": end, "speaker": speaker, "text": text}


def test_merge_intervals():
    assert merge_intervals([(5, 7), (0, 2), (1, 3), (7, 8)]) == [(0, 3), (5, 8)]


def test_music_tags_win_and_overlap_counts_once():
    segs = [seg(0, 5, 0), seg(6, 40, None, "[Music]"), seg(10, 30, None, "[Music]"),  # both channels
            seg(41, 45, 0), seg(70, 75, 1)]                                         # long gap ignored
    assert hold_time(segs, ["[Music]"], 10) == (34.0, "music_tags")


def test_both_silent_fallback_threshold_and_edges():
    segs = [seg(20, 25, 0), seg(26, 30, 1), seg(40.0, 45, 0), seg(55.5, 60, 1), seg(61, 62, None, "[Noise]")]
    # gaps: 1 s, exactly 10 s (not more than 10: not hold), 10.5 s (hold); leading 20 s not counted
    assert hold_time(segs, ["[Music]"], 10) == (10.5, "both_silent")
    assert hold_time(segs, ["[Music]"], 12) == (0.0, "none")


def test_overlapping_speech_is_not_silence():
    segs = [seg(0, 30, 0), seg(5, 10, 1), seg(29, 31, 1), seg(35, 40, 0)]
    assert hold_time(segs, ["[Music]"], 3) == (4.0, "both_silent")


def test_noise_is_not_speech():
    segs = [seg(0, 5, 0), seg(6, 20, None, "[Noise]"), seg(21, 25, 1)]
    assert hold_time(segs, ["[Music]"], 10) == (16.0, "both_silent")


def test_talk_time_per_role():
    segs = [seg(0, 5, 0), seg(4, 9, 1), seg(10, 12, 0), seg(13, 20, None, "[Music]")]
    st = call_stats(segs, SPEAKERS, ["[Music]"], 10)
    assert st == {"hold_time_s": 7.0, "hold_method": "music_tags", "agent_talk_s": 7.0, "customer_talk_s": 5.0}


def test_leading_and_trailing_silence_is_not_hold():
    from call_analytics.stats import hold_time
    speech = [(30.0, 40.0), (55.0, 60.0)]          # 30 s silent before, 15 s gap, then silence to 120 s
    assert hold_time([], ["[Music]"], 10, speech) == (15.0, "both_silent")
    assert hold_time([], ["[Music]"], 10, [(30.0, 40.0)]) == (0.0, "none")
