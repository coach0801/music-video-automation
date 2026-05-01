"""End-to-end orchestration.

Public functions are designed to be called individually from the GUI (so
"Re-analyze audio" or "Regenerate this frame" hit the same code paths as the
batch CLI run).
"""

from __future__ import annotations

from pathlib import Path
from typing import Callable, Iterable

from mvsuite.audio.analyzer import analyze
from mvsuite.audio.transcribe import transcribe
from mvsuite.generators import (
    GenerationError,
    ImageGenerator,
    ImageRequest,
    VideoGenerator,
    VideoRequest,
    get_image_backend,
    get_video_backend,
)
from mvsuite.project import Project
from mvsuite.render.ffmpeg import assemble_final_video
from mvsuite.scenes.models import Frame, FrameStatus, Scene
from mvsuite.scenes.prompts import build_default_prompts
from mvsuite.scenes.segmenter import segment_into_scenes
from mvsuite.util.logging import get_logger

log = get_logger(__name__)


ProgressCallback = Callable[[str, float], None]
"""(message, fraction_complete in [0,1]) -> None. fraction may be -1 for unknown."""


# --------------------------------------------------------------------- analysis

def analyse_project(project: Project, *, config: dict) -> None:
    if project.manifest.audio is None or not project.manifest.audio.path:
        raise RuntimeError("No audio attached. Call project.attach_audio() first.")

    wav = Path(project.manifest.audio.path)
    log.info("Analysing audio: %s", wav)

    a_cfg = config["audio"]
    audio_meta = analyze(
        wav,
        target_sample_rate=a_cfg["target_sample_rate"],
        hop_length=a_cfg["hop_length"],
        section_novelty_threshold=a_cfg["section_novelty_threshold"],
    )
    project.set_audio_meta(audio_meta)
    project.save()


def transcribe_project(project: Project, *, config: dict) -> None:
    if project.manifest.audio is None:
        raise RuntimeError("Run analyse_project first.")

    t_cfg = config["transcription"]
    lyrics = transcribe(
        Path(project.manifest.audio.path),
        model_size=t_cfg["model_size"],
        language=t_cfg["language"],
        word_timestamps=t_cfg["word_timestamps"],
    )
    project.set_lyrics(lyrics)
    project.save()


# --------------------------------------------------------------------- segment

def segment_project(project: Project, *, config: dict, master_vision: str = "") -> None:
    if project.manifest.audio is None:
        raise RuntimeError("Run analyse_project first.")

    s_cfg = config["scenes"]
    p_cfg = config["prompts"]

    scenes = segment_into_scenes(
        project.manifest.audio,
        project.manifest.lyrics,
        target_scene_count=s_cfg["target_scene_count"],
        min_scene_seconds=s_cfg["min_scene_seconds"],
        max_scene_seconds=s_cfg["max_scene_seconds"],
        frames_per_scene=s_cfg["frames_per_scene"],
        clip_seconds=s_cfg["clip_seconds"],
    )
    for scene in scenes:
        build_default_prompts(
            scene,
            master_vision=master_vision,
            style_suffix=p_cfg["style_suffix"],
            negative=p_cfg["negative"],
            default_motion=p_cfg["default_motion"],
        )
    project.set_scenes(scenes)
    project.save()


# --------------------------------------------------------------------- generation

def _frames_to_process(
    project: Project,
    *,
    only_scene: int | None = None,
    only_frame_id: str | None = None,
    force: bool = False,
    require_video: bool,
) -> list[tuple[Scene, Frame]]:
    out: list[tuple[Scene, Frame]] = []
    for scene in project.manifest.scenes:
        if only_scene is not None and scene.index != only_scene:
            continue
        for frame in scene.frames:
            if only_frame_id is not None and frame.id != only_frame_id:
                continue
            if frame.status == FrameStatus.LOCKED and not force:
                continue
            if not force:
                if require_video and frame.status == FrameStatus.VIDEO_DONE:
                    continue
                if not require_video and frame.status in (
                    FrameStatus.IMAGE_DONE, FrameStatus.VIDEO_DONE
                ):
                    continue
            out.append((scene, frame))
    return out


def generate_images(
    project: Project,
    *,
    config: dict,
    only_scene: int | None = None,
    only_frame_id: str | None = None,
    force: bool = False,
    progress: ProgressCallback | None = None,
) -> None:
    g_cfg = config["generators"]
    backend_name = g_cfg["image_backend"]
    backend = get_image_backend(backend_name, g_cfg.get(backend_name, {}))

    work = _frames_to_process(
        project,
        only_scene=only_scene,
        only_frame_id=only_frame_id,
        force=force,
        require_video=False,
    )
    _run_image_jobs(project, backend, work, config, progress)


def _run_image_jobs(
    project: Project,
    backend: ImageGenerator,
    work: list[tuple[Scene, Frame]],
    config: dict,
    progress: ProgressCallback | None,
) -> None:
    img_cfg = config["generators"].get(config["generators"]["image_backend"], {})
    width = img_cfg.get("width", 1024)
    height = img_cfg.get("height", 1024)

    total = max(1, len(work))
    for i, (scene, frame) in enumerate(work):
        out = project.image_path(scene.index, frame.id)
        try:
            backend.generate(ImageRequest(
                prompt=frame.image_prompt,
                negative_prompt=frame.negative_prompt,
                width=width,
                height=height,
                seed=frame.seed,
                output_path=out,
            ))
            frame.image_path = str(out.relative_to(project.root)).replace("\\", "/")
            if frame.status == FrameStatus.PENDING:
                frame.status = FrameStatus.IMAGE_DONE
            frame.error = None
        except GenerationError as e:
            log.exception("Image gen failed for scene %d frame %s", scene.index, frame.id)
            frame.status = FrameStatus.FAILED
            frame.error = str(e)
        if progress is not None:
            progress(f"image {scene.index}.{frame.index}", (i + 1) / total)
        # Persist after every frame so a crash doesn't lose the last hour.
        project.save()


def generate_videos(
    project: Project,
    *,
    config: dict,
    only_scene: int | None = None,
    only_frame_id: str | None = None,
    force: bool = False,
    progress: ProgressCallback | None = None,
) -> None:
    g_cfg = config["generators"]
    backend_name = g_cfg["video_backend"]
    backend = get_video_backend(backend_name, g_cfg.get(backend_name, {}))

    work = _frames_to_process(
        project,
        only_scene=only_scene,
        only_frame_id=only_frame_id,
        force=force,
        require_video=True,
    )
    _run_video_jobs(project, backend, work, config, progress)


def _run_video_jobs(
    project: Project,
    backend: VideoGenerator,
    work: list[tuple[Scene, Frame]],
    config: dict,
    progress: ProgressCallback | None,
) -> None:
    g_cfg = config["generators"]
    vid_cfg = g_cfg.get(g_cfg["video_backend"], {})
    width = vid_cfg.get("width", 1280)
    height = vid_cfg.get("height", 720)

    total = max(1, len(work))
    for i, (scene, frame) in enumerate(work):
        out = project.clip_path(scene.index, frame.id)
        init_image = (
            (project.root / frame.image_path) if frame.image_path else None
        )
        try:
            backend.generate(VideoRequest(
                prompt=frame.image_prompt,
                motion_prompt=frame.motion_prompt,
                negative_prompt=frame.negative_prompt,
                init_image_path=init_image,
                width=width,
                height=height,
                duration_seconds=frame.duration,
                seed=frame.seed,
                output_path=out,
            ))
            frame.clip_path = str(out.relative_to(project.root)).replace("\\", "/")
            frame.status = FrameStatus.VIDEO_DONE
            frame.error = None
        except GenerationError as e:
            log.exception("Video gen failed for scene %d frame %s", scene.index, frame.id)
            frame.status = FrameStatus.FAILED
            frame.error = str(e)
        if progress is not None:
            progress(f"video {scene.index}.{frame.index}", (i + 1) / total)
        project.save()


# --------------------------------------------------------------------- regen

def regenerate_frame(
    project: Project,
    frame_id: str,
    *,
    config: dict,
    new_image_prompt: str | None = None,
    new_motion_prompt: str | None = None,
    new_seed: int | None = None,
) -> None:
    """Re-run image+video gen for a single Frame, then rebuild the final video.

    This is the hot path the GUI's "Remake this frame" button calls.
    """
    target = _find_frame(project.manifest.scenes, frame_id)
    if target is None:
        raise KeyError(f"No frame with id={frame_id}")
    scene, frame = target

    if new_image_prompt is not None:
        frame.image_prompt = new_image_prompt
    if new_motion_prompt is not None:
        frame.motion_prompt = new_motion_prompt
    if new_seed is not None:
        frame.seed = new_seed
    # Reset so the pipeline picks it up regardless of prior state.
    frame.status = FrameStatus.PENDING
    project.save()

    generate_images(project, config=config, only_frame_id=frame_id, force=True)
    generate_videos(project, config=config, only_frame_id=frame_id, force=True)
    assemble(project, config=config)


def _find_frame(scenes: Iterable[Scene], frame_id: str) -> tuple[Scene, Frame] | None:
    for s in scenes:
        for f in s.frames:
            if f.id == frame_id:
                return s, f
    return None


# --------------------------------------------------------------------- render

def assemble(project: Project, *, config: dict) -> Path:
    if project.manifest.audio is None:
        raise RuntimeError("No audio attached.")
    out_path = project.output_dir / "final.mp4"
    p_cfg = config["project"]
    r_cfg = config["render"]
    assemble_final_video(
        project.manifest.scenes,
        Path(project.manifest.audio.path),
        out_path,
        fps=p_cfg["fps"],
        resolution=tuple(p_cfg["resolution"]),
        crossfade_seconds=r_cfg["crossfade_seconds"],
        video_codec=p_cfg["video_codec"],
        audio_codec=p_cfg["audio_codec"],
        crf=p_cfg["video_crf"],
        ken_burns_fallback=r_cfg["ken_burns_fallback"],
    )
    project.set_final_video(out_path)
    project.save()
    return out_path


# --------------------------------------------------------------------- top-level

def run_full_pipeline(
    project: Project,
    *,
    config: dict,
    master_vision: str = "",
    skip_transcription: bool = False,
    progress: ProgressCallback | None = None,
) -> Path:
    def _step(name: str, fn):
        if progress:
            progress(name, -1)
        log.info("=== %s ===", name)
        fn()

    _step("analyse audio", lambda: analyse_project(project, config=config))
    if not skip_transcription:
        _step("transcribe", lambda: transcribe_project(project, config=config))
    _step("segment scenes",
          lambda: segment_project(project, config=config, master_vision=master_vision))
    _step("generate images",
          lambda: generate_images(project, config=config, progress=progress))
    _step("generate clips",
          lambda: generate_videos(project, config=config, progress=progress))
    out = assemble(project, config=config)
    if progress:
        progress("done", 1.0)
    return out
