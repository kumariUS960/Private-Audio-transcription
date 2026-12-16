"""Stereo audio helpers: read, split, mix, resample, silence and speech detection."""
import numpy as np
import pytest
import soundfile as sf

from call_analytics.audio import (AudioError, dbfs, is_silent, read_audio, require_stereo, resample,
                                  speech_intervals, to_wav_bytes)

SR = 16000


def tone(seconds, freq=440.0, amp=0.3, sr=SR):
    t = np.arange(int(seconds * sr)) / sr
    return (amp * np.sin(2 * np.pi * freq * t)).astype(np.float32)


def quiet(seconds, sr=SR):
    return np.zeros(int(seconds * sr), dtype=np.float32)


def test_read_stereo_and_split(tmp_path):
    left, right = tone(2, 300), quiet(2)
    path = tmp_path / "s.wav"
    sf.write(path, np.stack([left, right], axis=1), SR, subtype="PCM_16")
    a = read_audio(path)
    assert (a.channels, a.sample_rate, round(a.duration_s, 2)) == (2, SR, 2.0)
    assert dbfs(a.channel(0)) > -15 and is_silent(a.channel(1), -50)
    assert a.mono_mix().shape == (2 * SR,)
    require_stereo(a, "s.wav")


def test_mono_is_refused_for_per_channel(tmp_path):
    path = tmp_path / "m.wav"
    sf.write(path, tone(1), SR)
    with pytest.raises(AudioError, match="1 channel.*mono_mix"):
        require_stereo(read_audio(path), "m.wav")


def test_unreadable_and_empty(tmp_path):
    bad = tmp_path / "bad.wav"
    bad.write_bytes(b"not audio")
    with pytest.raises(AudioError):
        read_audio(bad)
    empty = tmp_path / "empty.wav"
    sf.write(empty, np.zeros((0, 2), dtype=np.float32), SR)
    with pytest.raises(AudioError, match="no audio"):
        read_audio(empty)


def test_resample_keeps_length_and_pitch():
    x = tone(1.0, 440)
    y, sr = resample(x, SR, 8000)
    assert sr == 8000 and len(y) == 8000
    peak = np.argmax(np.abs(np.fft.rfft(y))) * 8000 / len(y)
    assert abs(peak - 440) < 2
    assert resample(x, SR, None)[1] == SR


def test_wav_bytes_round_trip():
    import io
    data, sr = sf.read(io.BytesIO(to_wav_bytes(tone(0.5), SR)))
    assert sr == SR and len(data) == SR // 2


def test_speech_intervals_find_the_loud_parts():
    x = np.concatenate([tone(1), quiet(2), tone(0.5), quiet(0.2), tone(0.5)])
    iv = speech_intervals(x, SR, -45)
    assert len(iv) == 2                                      # the 0.2 s pause is bridged
    assert iv[0][0] == 0 and abs(iv[0][1] - 1.0) < 0.05
    assert abs(iv[1][0] - 3.0) < 0.05 and abs(iv[1][1] - 4.2) < 0.05
