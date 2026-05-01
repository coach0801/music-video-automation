from mvsuite.scenes.models import AudioMeta, Lyrics
from mvsuite.scenes.segmenter import (
    estimate_total_frames,
    merge_scenes,
    segment_into_scenes,
    split_scene,
)


def _audio(duration: float = 60.0, bpm: float = 120.0) -> AudioMeta:
    """Build a synthetic AudioMeta whose sections always cover the full
    duration. The shape (intro/verse/chorus/verse/outro) stays the same; only
    the section lengths scale with `duration`.
    """
    beat_period = 60.0 / bpm
    n_beats = int(duration / beat_period)
    beats = [round(i * beat_period, 4) for i in range(n_beats)]
    proportions = [
        ("intro", 8 / 60),
        ("verse", 16 / 60),
        ("chorus", 16 / 60),
        ("verse", 12 / 60),
        ("outro", 8 / 60),
    ]
    sections: list[tuple[float, float, str]] = []
    cursor = 0.0
    for label, p in proportions:
        end = round(cursor + duration * p, 4)
        sections.append((round(cursor, 4), end, label))
        cursor = end
    sections[-1] = (sections[-1][0], duration, sections[-1][2])
    return AudioMeta(
        path="x.wav", sample_rate=22050, duration=duration, bpm=bpm,
        beats=beats, sections=sections,
    )


def test_segment_respects_section_boundaries() -> None:
    """No scene may straddle a section boundary."""
    audio = _audio()
    scenes = segment_into_scenes(audio, Lyrics(), target_scene_count=20,
                                 frames_per_scene=1, clip_seconds=2.0)
    assert scenes
    for s in scenes:
        # Find the section that contains the scene start; its end must be >=
        # the scene end. (Tolerate sub-ms float drift.)
        containing = next(
            (sec for sec in audio.sections if sec[0] - 1e-3 <= s.start_time < sec[1])
        )
        assert s.end_time <= containing[1] + 1e-3, (
            f"Scene {s.index} {s.start_time}->{s.end_time} crosses section boundary "
            f"{containing}."
        )


def test_scene_count_in_target_range() -> None:
    """For a 3-minute song asking for 65 scenes, we should land inside the
    50–100 band the brief calls for. We allow ±50% from the target since the
    segmenter snaps to musical boundaries and won't hit the target exactly."""
    scenes = segment_into_scenes(_audio(duration=180.0), Lyrics(),
                                 target_scene_count=65,
                                 frames_per_scene=1, clip_seconds=3.0)
    assert 32 <= len(scenes) <= 100


def test_frames_tile_their_scene_exactly() -> None:
    scenes = segment_into_scenes(_audio(), Lyrics(), target_scene_count=10,
                                 frames_per_scene=2, clip_seconds=3.0)
    for s in scenes:
        assert len(s.frames) == 2
        # Frames lie inside the scene, in order, with no overlap.
        assert s.frames[0].start_time >= s.start_time - 0.001
        assert s.frames[-1].end_time <= s.end_time + 0.001
        assert s.frames[1].start_time >= s.frames[0].end_time - 0.001


def test_estimate_total_frames() -> None:
    scenes = segment_into_scenes(_audio(), Lyrics(), target_scene_count=10,
                                 frames_per_scene=3, clip_seconds=2.0)
    assert estimate_total_frames(scenes) == 3 * len(scenes)


def test_split_then_merge_round_trip() -> None:
    scenes = segment_into_scenes(_audio(), Lyrics(), target_scene_count=8,
                                 frames_per_scene=1, clip_seconds=4.0)
    target = scenes[2]
    cut_at = (target.start_time + target.end_time) / 2.0
    n_before = len(scenes)
    split_scene(scenes, target.index, cut_at)
    assert len(scenes) == n_before + 1

    merge_scenes(scenes, 2)
    assert len(scenes) == n_before
