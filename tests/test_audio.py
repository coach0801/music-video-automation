from pathlib import Path

import pytest

from mvsuite.audio.analyzer import analyze


def test_bpm_within_tolerance(click_track_wav: Path) -> None:
    meta = analyze(click_track_wav)
    # librosa's beat tracker may report 60 or 240 (octave error) on a sparse
    # click track; accept any half/double of 120 within ±3 BPM.
    candidates = (60.0, 120.0, 240.0)
    assert any(abs(meta.bpm - c) < 3.0 for c in candidates), f"Got BPM={meta.bpm}"


def test_duration_and_sample_rate(click_track_wav: Path) -> None:
    meta = analyze(click_track_wav)
    assert meta.sample_rate == 22050
    assert 9.5 < meta.duration < 10.5


def test_beats_are_monotonic_and_in_bounds(click_track_wav: Path) -> None:
    meta = analyze(click_track_wav)
    assert len(meta.beats) > 5
    assert all(0 <= b <= meta.duration for b in meta.beats)
    assert meta.beats == sorted(meta.beats)


def test_sections_cover_whole_song(click_track_wav: Path) -> None:
    meta = analyze(click_track_wav)
    assert meta.sections, "Expected at least one section."
    assert meta.sections[0][0] == pytest.approx(0.0, abs=0.01)
    assert meta.sections[-1][1] == pytest.approx(meta.duration, abs=0.05)
    # Sections are contiguous.
    for (_, end), (next_start, _) in zip(
        [(s, e) for s, e, _ in meta.sections[:-1]],
        [(s, e) for s, e, _ in meta.sections[1:]],
    ):
        assert end == pytest.approx(next_start, abs=0.05)
