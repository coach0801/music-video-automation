"""FFmpeg-based clip assembly.

The assembler:
  * trims each per-frame clip to its scheduled `duration` (drift-free sync),
  * normalises resolution/fps to project settings,
  * concatenates with optional small crossfades,
  * muxes the original WAV audio.

We deliberately re-encode (rather than stream-copy + concat demuxer) because
the per-frame clips often come out of the video model at a different fps and
container than the project target. A single re-encode pass with a high-quality
preset is the simplest route to a clean output that always plays.
"""

from __future__ import annotations

import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Iterable

from mvsuite.scenes.models import Frame, Scene
from mvsuite.util.logging import get_logger
from mvsuite.util.paths import ensure_dir

log = get_logger(__name__)


class FFmpegError(RuntimeError):
    pass


def ffmpeg_available() -> bool:
    return shutil.which("ffmpeg") is not None


def assemble_final_video(
    scenes: list[Scene],
    audio_path: Path,
    output_path: Path,
    *,
    fps: int = 24,
    resolution: tuple[int, int] = (1920, 1080),
    crossfade_seconds: float = 0.0,
    video_codec: str = "libx264",
    audio_codec: str = "aac",
    crf: int = 18,
    ken_burns_fallback: bool = True,
) -> Path:
    """Stitch every frame in `scenes` and mux `audio_path`.

    `crossfade_seconds` > 0 enables N-way xfade transitions between clips. We
    skip the xfade entirely if it would be larger than half of the shorter
    neighbour, because xfade on a 250ms clip just looks broken.
    """
    if not ffmpeg_available():
        raise FFmpegError("ffmpeg is not on PATH. Install it (conda install -c conda-forge ffmpeg).")

    flat_frames: list[tuple[Scene, Frame]] = [
        (s, f) for s in scenes for f in s.frames if f.clip_path or (ken_burns_fallback and f.image_path)
    ]
    if not flat_frames:
        raise FFmpegError("No clips or images to assemble — generation hasn't produced output yet.")

    width, height = resolution
    ensure_dir(output_path.parent)

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        # 1. Build per-frame normalised clips (correct fps, resolution, duration).
        normalised: list[Path] = []
        for scene, frame in flat_frames:
            target = tmp / f"{scene.index:03d}_{frame.index:03d}.mp4"
            _normalise_clip(
                frame=frame,
                scene=scene,
                output=target,
                width=width,
                height=height,
                fps=fps,
                video_codec=video_codec,
                crf=crf,
                ken_burns_fallback=ken_burns_fallback,
            )
            normalised.append(target)

        # 2. Concat (with optional xfade).
        concat_target = tmp / "concat.mp4"
        if crossfade_seconds > 0 and len(normalised) > 1:
            _concat_with_xfade(normalised, concat_target, fps=fps,
                               video_codec=video_codec, crf=crf,
                               crossfade=crossfade_seconds,
                               clip_durations=[f.duration for _, f in flat_frames])
        else:
            _concat_demuxer(normalised, concat_target)

        # 3. Mux original WAV audio. Trim or pad to video length.
        _mux_audio(concat_target, audio_path, output_path,
                   video_codec=video_codec, audio_codec=audio_codec, crf=crf)

    log.info("Final video written: %s", output_path)
    return output_path


# --------------------------------------------------------------- internal stages

def _normalise_clip(
    *,
    frame: Frame,
    scene: Scene,
    output: Path,
    width: int,
    height: int,
    fps: int,
    video_codec: str,
    crf: int,
    ken_burns_fallback: bool,
) -> None:
    if frame.clip_path:
        cmd = [
            "ffmpeg", "-y", "-loglevel", "error",
            "-i", frame.clip_path,
            "-t", f"{frame.duration:.3f}",
            "-vf",
            f"scale={width}:{height}:force_original_aspect_ratio=decrease,"
            f"pad={width}:{height}:(ow-iw)/2:(oh-ih)/2:black,fps={fps}",
            "-an",
            "-c:v", video_codec, "-crf", str(crf), "-preset", "medium",
            "-pix_fmt", "yuv420p",
            str(output),
        ]
    elif ken_burns_fallback and frame.image_path:
        # zoompan needs the *total frame count* in `d=`, otherwise it produces
        # one frame and ffmpeg duplicates it via the trailing fps filter (no
        # actual zoom motion). We also set fps inside zoompan so the trailing
        # `fps=` filter is a no-op and we don't double-resample.
        total_frames = max(1, int(round(frame.duration * fps)))
        zoom_in = (
            f"zoompan=z='min(zoom+{1.5 / total_frames:.6f},1.5)':"
            f"d={total_frames}:s={width}x{height}:fps={fps}"
        )
        cmd = [
            "ffmpeg", "-y", "-loglevel", "error",
            "-loop", "1", "-i", frame.image_path,
            "-t", f"{frame.duration:.3f}",
            "-vf",
            # Upsample the still 2× before zoompan so the zoom doesn't expose
            # interpolation artefacts when zoom factor approaches 1.5.
            f"scale={width * 2}:{height * 2}:force_original_aspect_ratio=increase,"
            f"crop={width * 2}:{height * 2},{zoom_in}",
            "-c:v", video_codec, "-crf", str(crf), "-preset", "medium",
            "-pix_fmt", "yuv420p",
            str(output),
        ]
    else:                                                          # pragma: no cover
        raise FFmpegError(
            f"Scene {scene.index} frame {frame.index}: no clip and no fallback image."
        )

    _run(cmd)


def _concat_demuxer(parts: list[Path], output: Path) -> None:
    list_file = output.with_suffix(".txt")
    list_file.write_text(
        "\n".join(f"file '{p.as_posix()}'" for p in parts) + "\n",
        encoding="utf-8",
    )
    _run([
        "ffmpeg", "-y", "-loglevel", "error",
        "-f", "concat", "-safe", "0",
        "-i", str(list_file),
        "-c", "copy",
        str(output),
    ])


def _concat_with_xfade(
    parts: list[Path],
    output: Path,
    *,
    fps: int,
    video_codec: str,
    crf: int,
    crossfade: float,
    clip_durations: list[float],
) -> None:
    """Build a filter_complex chain of xfade transitions."""
    safe_xf = [min(crossfade, max(0.05, d / 2.0)) for d in clip_durations]

    inputs: list[str] = []
    for p in parts:
        inputs += ["-i", str(p)]

    # Compute cumulative offsets so each xfade starts right before the previous
    # clip's tail.
    filter_lines: list[str] = []
    last_label = "0:v"
    cumulative = clip_durations[0]
    for i in range(1, len(parts)):
        xf = safe_xf[i]
        offset = cumulative - xf
        filter_lines.append(
            f"[{last_label}][{i}:v]xfade=transition=fade:duration={xf:.3f}:offset={offset:.3f}[v{i}]"
        )
        last_label = f"v{i}"
        cumulative += clip_durations[i] - xf

    filter_complex = ";".join(filter_lines) if filter_lines else f"[{last_label}]copy[v_out]"
    if filter_lines:
        out_label = f"[{last_label}]"
    else:                                                          # pragma: no cover
        out_label = "[v_out]"

    cmd = [
        "ffmpeg", "-y", "-loglevel", "error",
        *inputs,
        "-filter_complex", filter_complex,
        "-map", out_label,
        "-r", str(fps),
        "-c:v", video_codec, "-crf", str(crf), "-preset", "medium",
        "-pix_fmt", "yuv420p",
        str(output),
    ]
    _run(cmd)


def _mux_audio(
    video: Path,
    audio: Path,
    output: Path,
    *,
    video_codec: str,
    audio_codec: str,
    crf: int,
) -> None:
    cmd = [
        "ffmpeg", "-y", "-loglevel", "error",
        "-i", str(video),
        "-i", str(audio),
        "-map", "0:v:0", "-map", "1:a:0",
        "-c:v", video_codec, "-crf", str(crf), "-preset", "medium",
        "-pix_fmt", "yuv420p",
        "-c:a", audio_codec, "-b:a", "192k",
        # Stop at whichever stream ends first (always video — duration is
        # frame-driven, audio is the source WAV which may be slightly longer).
        "-shortest",
        str(output),
    ]
    _run(cmd)


def _run(cmd: Iterable[str]) -> None:
    cmd = list(cmd)
    log.debug("ffmpeg: %s", " ".join(cmd))
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise FFmpegError(
            f"ffmpeg failed (exit {proc.returncode}):\n{proc.stderr.strip()}"
        )
