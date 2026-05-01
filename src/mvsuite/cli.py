"""mvsuite CLI — Typer-powered.

Examples:
    mvsuite new "My Track" --audio path/to/song.wav
    mvsuite analyse  ./projects/my-track
    mvsuite segment  ./projects/my-track --vision "neon cyberpunk skyline"
    mvsuite generate ./projects/my-track
    mvsuite assemble ./projects/my-track
    mvsuite run      ./projects/my-track --vision "neon cyberpunk skyline"
    mvsuite regen    ./projects/my-track --frame <frame_id> --image-prompt "..."
    mvsuite batch    ./inbox --output-root ./projects --vision "..."
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Optional

import typer
from rich.console import Console
from rich.table import Table

from mvsuite import pipeline
from mvsuite.config import load_config
from mvsuite.project import Project
from mvsuite.util.logging import configure as configure_logging
from mvsuite.util.logging import env_log_level

app = typer.Typer(add_completion=False, help="AI Music Video Automation Suite")
console = Console()


def _load(project_dir: Path, user_config: Path | None) -> tuple[Project, dict]:
    project = Project.load(project_dir)
    cfg = load_config(
        user_config=user_config,
        project_config=project_dir / "config.yaml",
        overrides=project.manifest.config or None,
    )
    return project, cfg


@app.callback()
def _common(
    log_level: str = typer.Option(env_log_level(), help="Logging level."),
    log_file: Optional[Path] = typer.Option(None, help="Optional logfile path."),
) -> None:
    configure_logging(level=log_level, log_file=log_file)


# ------------------------------------------------------------------------- new
@app.command()
def new(
    name: str = typer.Argument(..., help="Project display name."),
    audio: Path = typer.Option(..., exists=True, dir_okay=False, help="Source .wav."),
    projects_root: Path = typer.Option(Path("projects"), help="Where to create the project dir."),
    config: Optional[Path] = typer.Option(None, exists=True, help="User YAML config."),
) -> None:
    """Create a new project and copy the source audio into it."""
    cfg = load_config(user_config=config)
    project = Project.create(projects_root, name, config={})
    project.attach_audio(audio)
    project.save()
    console.print(f"[green]Created[/] {project.root}")


# --------------------------------------------------------------- staged commands
@app.command()
def analyse(
    project_dir: Path = typer.Argument(..., exists=True, file_okay=False),
    config: Optional[Path] = typer.Option(None, exists=True),
) -> None:
    """Run BPM/beat/section analysis."""
    project, cfg = _load(project_dir, config)
    pipeline.analyse_project(project, config=cfg)
    a = project.manifest.audio
    if a:
        console.print(f"BPM=[bold]{a.bpm:.2f}[/], duration={a.duration:.2f}s, "
                      f"beats={len(a.beats)}, sections={len(a.sections)}")


@app.command()
def transcribe(
    project_dir: Path = typer.Argument(..., exists=True, file_okay=False),
    config: Optional[Path] = typer.Option(None, exists=True),
) -> None:
    """Run Whisper transcription."""
    project, cfg = _load(project_dir, config)
    pipeline.transcribe_project(project, config=cfg)
    console.print(f"Transcribed {len(project.manifest.lyrics.words)} words.")


@app.command()
def segment(
    project_dir: Path = typer.Argument(..., exists=True, file_okay=False),
    vision: str = typer.Option("", help="Master video-vision prompt."),
    config: Optional[Path] = typer.Option(None, exists=True),
) -> None:
    """Build the scene/frame timeline and seed prompts."""
    project, cfg = _load(project_dir, config)
    pipeline.segment_project(project, config=cfg, master_vision=vision)
    console.print(f"Built {len(project.manifest.scenes)} scenes.")


@app.command()
def generate(
    project_dir: Path = typer.Argument(..., exists=True, file_okay=False),
    images_only: bool = typer.Option(False, help="Only generate stills, skip video gen."),
    videos_only: bool = typer.Option(False, help="Only run video gen on already-generated stills."),
    scene: Optional[int] = typer.Option(None, help="Limit to a single scene index."),
    force: bool = typer.Option(False, help="Re-generate even if already complete."),
    config: Optional[Path] = typer.Option(None, exists=True),
) -> None:
    """Run image and/or video generation across all (or filtered) frames."""
    project, cfg = _load(project_dir, config)

    def _print(msg: str, frac: float) -> None:
        if frac < 0:
            console.print(f"[cyan]{msg}[/]")
        else:
            console.print(f"[cyan]{msg}[/] {frac * 100:5.1f}%")

    if not videos_only:
        pipeline.generate_images(project, config=cfg, only_scene=scene, force=force, progress=_print)
    if not images_only:
        pipeline.generate_videos(project, config=cfg, only_scene=scene, force=force, progress=_print)


@app.command()
def assemble(
    project_dir: Path = typer.Argument(..., exists=True, file_okay=False),
    config: Optional[Path] = typer.Option(None, exists=True),
) -> None:
    """Stitch the per-frame clips, mux audio, and write the final MP4."""
    project, cfg = _load(project_dir, config)
    out = pipeline.assemble(project, config=cfg)
    console.print(f"[green]Wrote[/] {out}")


@app.command()
def run(
    project_dir: Path = typer.Argument(..., exists=True, file_okay=False),
    vision: str = typer.Option("", help="Master video-vision prompt."),
    skip_transcription: bool = typer.Option(False, help="Skip Whisper (instrumental tracks)."),
    config: Optional[Path] = typer.Option(None, exists=True),
) -> None:
    """Run analyse → transcribe → segment → generate → assemble in one shot."""
    project, cfg = _load(project_dir, config)

    def _print(msg: str, frac: float) -> None:
        if frac < 0:
            console.print(f"[cyan]{msg}[/]")
        else:
            console.print(f"[cyan]{msg}[/] {frac * 100:5.1f}%")

    out = pipeline.run_full_pipeline(
        project, config=cfg, master_vision=vision,
        skip_transcription=skip_transcription, progress=_print,
    )
    console.print(f"[green]Final video:[/] {out}")


@app.command()
def regen(
    project_dir: Path = typer.Argument(..., exists=True, file_okay=False),
    frame: str = typer.Option(..., help="Frame ID to regenerate."),
    image_prompt: Optional[str] = typer.Option(None, help="Override image prompt."),
    motion_prompt: Optional[str] = typer.Option(None, help="Override motion prompt."),
    seed: Optional[int] = typer.Option(None, help="Override seed."),
    config: Optional[Path] = typer.Option(None, exists=True),
) -> None:
    """Re-run a single frame and rebuild the final video."""
    project, cfg = _load(project_dir, config)
    pipeline.regenerate_frame(
        project, frame, config=cfg,
        new_image_prompt=image_prompt,
        new_motion_prompt=motion_prompt,
        new_seed=seed,
    )
    console.print(f"[green]Regenerated frame {frame}[/]")


@app.command()
def show(
    project_dir: Path = typer.Argument(..., exists=True, file_okay=False),
) -> None:
    """Print a summary of the project state."""
    project = Project.load(project_dir)
    m = project.manifest
    console.print(f"[bold]{m.name}[/] (created {m.created_utc})")
    if m.audio:
        console.print(f"audio: {Path(m.audio.path).name} • "
                      f"{m.audio.duration:.2f}s • BPM {m.audio.bpm:.2f} • "
                      f"{len(m.audio.beats)} beats • {len(m.audio.sections)} sections")
    if m.lyrics.words:
        console.print(f"lyrics: {len(m.lyrics.words)} words ({m.lyrics.language})")

    if m.scenes:
        table = Table("idx", "label", "start", "end", "frames", "status")
        for s in m.scenes:
            statuses = {f.status.value for f in s.frames}
            table.add_row(
                str(s.index), s.label,
                f"{s.start_time:.2f}", f"{s.end_time:.2f}",
                str(len(s.frames)),
                ",".join(sorted(statuses)) or "-",
            )
        console.print(table)
    if m.final_video_path:
        console.print(f"final: {m.final_video_path}")


@app.command()
def batch(
    inbox: Path = typer.Argument(..., exists=True, file_okay=False, help="Folder of .wav files."),
    output_root: Path = typer.Option(Path("projects"), help="Where to create per-track projects."),
    vision: str = typer.Option("", help="Master video-vision prompt applied to every track."),
    skip_transcription: bool = typer.Option(False),
    config: Optional[Path] = typer.Option(None, exists=True),
) -> None:
    """Headless batch: turn every .wav under `inbox` into an MP4."""
    cfg = load_config(user_config=config)
    wavs = sorted(inbox.glob("*.wav"))
    if not wavs:
        console.print("[red]No .wav files found.[/]")
        sys.exit(2)

    for i, wav in enumerate(wavs, 1):
        console.rule(f"[{i}/{len(wavs)}] {wav.name}")
        project = Project.create(output_root, wav.stem, config={})
        project.attach_audio(wav)
        try:
            out = pipeline.run_full_pipeline(
                project, config=cfg, master_vision=vision,
                skip_transcription=skip_transcription,
            )
            console.print(f"[green]→ {out}[/]")
        except Exception as e:
            console.print(f"[red]FAILED: {e}[/]")
            continue


if __name__ == "__main__":
    app()
