"""Turn audio analysis + lyrics into a list of Scenes with Frames.

Strategy:
  1. Take the structural sections from the analyzer as hard boundaries — we
     never split a chorus across two scenes, and we never merge a verse with
     a chorus.
  2. Inside each section, walk the beat grid and group beats into scenes
     until the running duration reaches ~`section_duration / target_per_section`.
     We round to the nearest downbeat where possible, so cuts land musically.
  3. Each scene gets `frames_per_scene` Frames spaced evenly within the scene.
"""

from __future__ import annotations

import math

from mvsuite.audio.transcribe import lyrics_in_window
from mvsuite.scenes.models import AudioMeta, Frame, Lyrics, Scene
from mvsuite.util.logging import get_logger

log = get_logger(__name__)


def segment_into_scenes(
    audio: AudioMeta,
    lyrics: Lyrics,
    *,
    target_scene_count: int = 65,
    min_scene_seconds: float = 2.0,
    max_scene_seconds: float = 8.0,
    frames_per_scene: int = 1,
    clip_seconds: float = 4.0,
) -> list[Scene]:
    if not audio.sections:
        sections = [(0.0, audio.duration, "song")]
    else:
        sections = list(audio.sections)

    total_duration = audio.duration
    section_durations = [(e - s) for s, e, _ in sections]
    total_section_dur = sum(section_durations) or total_duration

    # Allocate target scene counts proportional to section length.
    raw_alloc = [target_scene_count * d / total_section_dur for d in section_durations]
    per_section_targets = [max(1, round(x)) for x in raw_alloc]

    scenes: list[Scene] = []
    scene_index = 0
    for (s_start, s_end, label), n_target in zip(sections, per_section_targets):
        section_dur = s_end - s_start
        ideal_dur = section_dur / n_target
        ideal_dur = max(min_scene_seconds, min(max_scene_seconds, ideal_dur))

        # Beats inside this section act as snap points. Falling back to even
        # division if the analyzer couldn't find any.
        snap_points = [b for b in audio.beats if s_start < b < s_end]
        if len(snap_points) < 2:
            snap_points = list(_evenly_spaced(s_start, s_end, n_target + 1)[1:-1])

        cuts = _walk_snap_points(s_start, s_end, snap_points, ideal_dur, min_scene_seconds)
        for c_start, c_end in zip(cuts[:-1], cuts[1:]):
            scene = Scene(
                index=scene_index,
                label=f"{label}_{scene_index}",
                start_time=round(c_start, 3),
                end_time=round(c_end, 3),
                lyric_excerpt=lyrics_in_window(lyrics, c_start, c_end),
            )
            scene.frames = _build_frames(scene, frames_per_scene, clip_seconds)
            scenes.append(scene)
            scene_index += 1

    log.info(
        "Segmented %d scenes (target ~%d, %d sections)",
        len(scenes),
        target_scene_count,
        len(sections),
    )
    return scenes


def _walk_snap_points(
    section_start: float,
    section_end: float,
    snap_points: list[float],
    ideal_dur: float,
    min_dur: float,
) -> list[float]:
    """Greedy walk: jump along snap points, accumulating duration until we
    cross `ideal_dur`. Always honours `min_dur` (merges trailing tiny scenes
    backwards into the previous one).
    """
    cuts = [section_start]
    current = section_start
    for sp in snap_points:
        if sp - current >= ideal_dur:
            cuts.append(sp)
            current = sp
    if cuts[-1] != section_end:
        if section_end - cuts[-1] < min_dur and len(cuts) > 1:
            cuts[-1] = section_end
        else:
            cuts.append(section_end)
    return cuts


def _evenly_spaced(start: float, end: float, n: int) -> list[float]:
    if n <= 1:
        return [start, end]
    step = (end - start) / (n - 1)
    return [start + i * step for i in range(n)]


def _build_frames(scene: Scene, frames_per_scene: int, clip_seconds: float) -> list[Frame]:
    """Lay out `frames_per_scene` Frames inside `scene`.

    If `frames_per_scene * clip_seconds` > scene duration, we shrink each clip
    proportionally so the frames perfectly tile the scene with no overlap and
    no silent gaps. The audio still drives final timing during render.
    """
    n = max(1, int(frames_per_scene))
    nominal_total = n * clip_seconds
    if nominal_total > scene.duration:
        actual_clip = scene.duration / n
    else:
        actual_clip = clip_seconds

    # Centre the n clips inside the scene window.
    leftover = scene.duration - n * actual_clip
    cursor = scene.start_time + leftover / 2.0

    frames: list[Frame] = []
    for i in range(n):
        frames.append(
            Frame(
                index=i,
                start_time=round(cursor, 3),
                duration=round(actual_clip, 3),
            )
        )
        cursor += actual_clip
    return frames


def estimate_total_frames(scenes: list[Scene]) -> int:
    return sum(len(s.frames) for s in scenes)


def renumber_scenes(scenes: list[Scene]) -> None:
    """Rewrite `index` after merge/split/reorder GUI ops."""
    for i, scene in enumerate(scenes):
        scene.index = i
        for j, frame in enumerate(scene.frames):
            frame.index = j


def split_scene(scenes: list[Scene], scene_index: int, at_time: float) -> None:
    """Split the scene at `at_time` (absolute seconds). The split happens at
    the nearest frame boundary if the user hasn't customised that frame yet,
    otherwise it just splits between frames.
    """
    if not (0 <= scene_index < len(scenes)):
        raise IndexError(scene_index)
    s = scenes[scene_index]
    if not (s.start_time < at_time < s.end_time):
        raise ValueError(f"Cut time {at_time} outside scene [{s.start_time}, {s.end_time}]")

    left_frames = [f for f in s.frames if f.end_time <= at_time]
    right_frames = [f for f in s.frames if f.start_time >= at_time]
    # Frames that straddle the cut go to the left side and get truncated.
    for f in s.frames:
        if f.start_time < at_time < f.end_time:
            f.duration = round(at_time - f.start_time, 3)
            left_frames.append(f)

    left = Scene(
        index=s.index,
        label=s.label + "_a",
        start_time=s.start_time,
        end_time=at_time,
        lyric_excerpt=s.lyric_excerpt,
        style_tag=s.style_tag,
        frames=left_frames,
    )
    right = Scene(
        index=s.index + 1,
        label=s.label + "_b",
        start_time=at_time,
        end_time=s.end_time,
        lyric_excerpt=s.lyric_excerpt,
        style_tag=s.style_tag,
        frames=right_frames,
    )
    scenes[scene_index : scene_index + 1] = [left, right]
    renumber_scenes(scenes)


def merge_scenes(scenes: list[Scene], first_index: int) -> None:
    """Merge scene[first_index] with scene[first_index + 1]."""
    if not (0 <= first_index < len(scenes) - 1):
        raise IndexError(first_index)
    a, b = scenes[first_index], scenes[first_index + 1]
    if not math.isclose(a.end_time, b.start_time, abs_tol=1e-3):
        raise ValueError("Cannot merge non-adjacent scenes.")
    merged = Scene(
        index=a.index,
        label=f"{a.label}+{b.label}",
        start_time=a.start_time,
        end_time=b.end_time,
        lyric_excerpt=(a.lyric_excerpt + " " + b.lyric_excerpt).strip(),
        style_tag=a.style_tag or b.style_tag,
        frames=a.frames + b.frames,
    )
    scenes[first_index : first_index + 2] = [merged]
    renumber_scenes(scenes)
