"""Generate synthetic WAVs for the test suite — no large fixtures in git."""

from __future__ import annotations

import math
import wave
from pathlib import Path

import numpy as np
import pytest


@pytest.fixture(scope="session")
def click_track_wav(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A 10-second 120 BPM click track with a short tonal stab on every beat."""
    sr = 22050
    duration = 10.0
    bpm = 120.0
    beat_period = 60.0 / bpm

    n = int(sr * duration)
    audio = np.zeros(n, dtype=np.float32)
    t = np.arange(n) / sr

    # Clicks: 2-period sine at 1 kHz, decaying envelope.
    click_len = int(sr * 0.05)
    env = np.exp(-np.linspace(0, 6, click_len))
    click = np.sin(2 * math.pi * 1000 * np.arange(click_len) / sr) * env

    for k in range(int(duration * bpm / 60.0) + 1):
        idx = int(k * beat_period * sr)
        if idx + click_len < n:
            audio[idx : idx + click_len] += click

    # Add a low pad so librosa's chroma has something to grip on.
    audio += 0.05 * np.sin(2 * math.pi * 110 * t)
    audio = (audio / np.max(np.abs(audio))) * 0.7

    out = tmp_path_factory.mktemp("audio") / "click_120bpm.wav"
    with wave.open(str(out), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes((audio * 32767).astype(np.int16).tobytes())
    return out
