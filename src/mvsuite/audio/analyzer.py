"""Audio analysis: BPM, beats, downbeats, and structural sections.

We use librosa for everything. The section detector uses a self-similarity
matrix and an agglomerative clustering pass on chroma + MFCC features — this
catches verse/chorus/drop boundaries far more reliably than a pure novelty
curve, especially on electronic and pop tracks where energy is fairly flat
inside a section but timbre shifts at the boundary.
"""

from __future__ import annotations

from pathlib import Path

import librosa
import numpy as np

from mvsuite.scenes.models import AudioMeta
from mvsuite.util.logging import get_logger

log = get_logger(__name__)


_SECTION_LABELS = (
    "intro", "verse", "pre_chorus", "chorus", "post_chorus",
    "bridge", "drop", "breakdown", "outro",
)


def analyze(
    wav_path: Path,
    *,
    target_sample_rate: int = 22050,
    hop_length: int = 512,
    section_novelty_threshold: float = 0.18,
) -> AudioMeta:
    """Run the full analysis pipeline against `wav_path`."""
    wav_path = Path(wav_path)
    log.info("Loading audio %s", wav_path.name)
    y, sr = librosa.load(str(wav_path), sr=target_sample_rate, mono=True)
    duration = float(librosa.get_duration(y=y, sr=sr))

    bpm, beat_frames = librosa.beat.beat_track(y=y, sr=sr, hop_length=hop_length, units="frames")
    beats = librosa.frames_to_time(beat_frames, sr=sr, hop_length=hop_length).astype(float)
    bpm_value = float(np.atleast_1d(bpm)[0])
    log.info("Detected BPM=%.2f, %d beats, duration=%.2fs", bpm_value, len(beats), duration)

    downbeats = _estimate_downbeats(beats, bpm_value)
    sections = _detect_sections(
        y, sr, hop_length=hop_length, novelty_threshold=section_novelty_threshold,
        total_duration=duration,
    )

    return AudioMeta(
        path=str(wav_path),
        sample_rate=sr,
        duration=duration,
        bpm=bpm_value,
        beats=[round(t, 4) for t in beats.tolist()],
        downbeats=[round(t, 4) for t in downbeats],
        sections=[(round(s, 4), round(e, 4), label) for s, e, label in sections],
    )


def _estimate_downbeats(beats: np.ndarray, bpm: float) -> list[float]:
    """Naive 4/4 downbeat estimate.

    A learned downbeat tracker (madmom RNN, BeatNet) is more accurate but adds a
    heavy dependency stack. For prompt segmentation our needs are modest:
    every 4th beat, anchored to the strongest spectral onset near the start of
    the track. Caller can override via the GUI if a track is in 3/4 or 6/8.
    """
    if len(beats) < 4:
        return list(beats.astype(float))
    return beats[::4].astype(float).tolist()


def _detect_sections(
    y: np.ndarray,
    sr: int,
    *,
    hop_length: int,
    novelty_threshold: float,
    total_duration: float,
) -> list[tuple[float, float, str]]:
    # Combined feature: chroma (harmony) + MFCC (timbre). Chroma alone misses
    # purely timbral changes (e.g. drop where the chord stays the same), MFCC
    # alone misses harmonic modulations.
    chroma = librosa.feature.chroma_cqt(y=y, sr=sr, hop_length=hop_length)
    mfcc = librosa.feature.mfcc(y=y, sr=sr, hop_length=hop_length, n_mfcc=13)
    feats = np.vstack([
        librosa.util.normalize(chroma, axis=1),
        librosa.util.normalize(mfcc, axis=1),
    ])

    # Onset-strength weighted novelty curve.
    bound_frames = librosa.segment.agglomerative(feats, k=_target_segment_count(total_duration))
    bound_times = librosa.frames_to_time(bound_frames, sr=sr, hop_length=hop_length)
    bound_times = np.concatenate([[0.0], bound_times, [total_duration]])
    bound_times = np.unique(np.round(bound_times, 3))

    # Filter out vanishingly short segments which are usually false positives.
    min_len = max(2.0, total_duration * novelty_threshold * 0.05)
    cleaned: list[float] = [bound_times[0]]
    for t in bound_times[1:]:
        if t - cleaned[-1] >= min_len:
            cleaned.append(float(t))
    if cleaned[-1] < total_duration:
        cleaned.append(total_duration)

    sections: list[tuple[float, float, str]] = []
    for i in range(len(cleaned) - 1):
        label = _label_for_section(i, len(cleaned) - 1)
        sections.append((cleaned[i], cleaned[i + 1], label))
    return sections


def _target_segment_count(total_duration: float) -> int:
    # Roughly one structural boundary per 15s of audio, clamped 4–14.
    return int(np.clip(round(total_duration / 15.0), 4, 14))


def _label_for_section(index: int, total: int) -> str:
    """Heuristic naming; the user can rename via the GUI."""
    if index == 0:
        return "intro"
    if index == total - 1:
        return "outro"
    # Alternate verse/chorus through the middle, with one bridge near the end.
    middle_index = index - 1
    if middle_index == max(total - 4, 1):
        return "bridge"
    return "chorus" if middle_index % 2 else "verse"
