from pathlib import Path

from mvsuite.project import Project
from mvsuite.scenes.models import AudioMeta, Frame, FrameStatus, Lyrics, Scene


def test_create_round_trip(tmp_path: Path) -> None:
    project = Project.create(tmp_path, "My Track")
    assert (project.root / "project.json").exists()
    assert project.audio_dir.exists()
    assert project.images_dir.exists()
    assert project.clips_dir.exists()
    assert project.output_dir.exists()


def test_save_and_reload_preserves_scenes(tmp_path: Path) -> None:
    project = Project.create(tmp_path, "Round Trip")
    project.set_audio_meta(AudioMeta(
        path=str(tmp_path / "audio.wav"),
        sample_rate=22050,
        duration=12.5,
        bpm=128.0,
        beats=[0.0, 0.5, 1.0],
        sections=[(0.0, 12.5, "song")],
    ))
    project.set_lyrics(Lyrics(text="hello world"))
    scene = Scene(index=0, label="intro", start_time=0.0, end_time=4.0)
    scene.frames = [
        Frame(index=0, start_time=0.0, duration=4.0,
              image_prompt="a city at dusk", motion_prompt="slow zoom in"),
    ]
    project.set_scenes([scene])
    project.save()

    reloaded = Project.load(project.root)
    assert reloaded.manifest.audio is not None
    assert reloaded.manifest.audio.bpm == 128.0
    assert reloaded.manifest.lyrics.text == "hello world"
    assert len(reloaded.manifest.scenes) == 1
    fr = reloaded.manifest.scenes[0].frames[0]
    assert fr.image_prompt == "a city at dusk"
    assert fr.status == FrameStatus.PENDING


def test_atomic_save_does_not_leave_tmp_files(tmp_path: Path) -> None:
    project = Project.create(tmp_path, "Atomic")
    project.save()
    project.save()
    leftovers = list(project.root.glob(".manifest-*.tmp"))
    assert leftovers == []


def test_image_and_clip_paths(tmp_path: Path) -> None:
    project = Project.create(tmp_path, "Paths")
    img = project.image_path(3, "abc123")
    clip = project.clip_path(3, "abc123")
    assert img.parent == project.images_dir / "003"
    assert clip.parent == project.clips_dir / "003"
    assert img.suffix == ".png"
    assert clip.suffix == ".mp4"
