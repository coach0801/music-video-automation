"""Project on-disk layout and persistence.

A project lives in its own directory:

    <projects_root>/<slug>/
        project.json          # ProjectManifest, the single source of truth
        audio/source.wav
        images/<scene_idx>/<frame_id>.png
        clips/<scene_idx>/<frame_id>.mp4
        output/final.mp4
        logs/

We avoid scattering loose state files: every mutation goes through
`Project.save()` which atomically rewrites `project.json`.
"""

from __future__ import annotations

import json
import os
import shutil
import tempfile
from datetime import datetime, timezone
from pathlib import Path

from mvsuite.scenes.models import AudioMeta, Lyrics, ProjectManifest, Scene
from mvsuite.util.paths import ensure_dir, slugify


class Project:
    MANIFEST_NAME = "project.json"

    def __init__(self, root: Path, manifest: ProjectManifest) -> None:
        self.root = Path(root)
        self.manifest = manifest

    # ------------------------------------------------------------------ paths
    @property
    def manifest_path(self) -> Path:
        return self.root / self.MANIFEST_NAME

    @property
    def audio_dir(self) -> Path:
        return self.root / "audio"

    @property
    def images_dir(self) -> Path:
        return self.root / "images"

    @property
    def clips_dir(self) -> Path:
        return self.root / "clips"

    @property
    def output_dir(self) -> Path:
        return self.root / "output"

    @property
    def logs_dir(self) -> Path:
        return self.root / "logs"

    def image_path(self, scene_index: int, frame_id: str) -> Path:
        return self.images_dir / f"{scene_index:03d}" / f"{frame_id}.png"

    def clip_path(self, scene_index: int, frame_id: str) -> Path:
        return self.clips_dir / f"{scene_index:03d}" / f"{frame_id}.mp4"

    # ------------------------------------------------------------- factories
    @classmethod
    def create(cls, projects_root: Path, name: str, *, config: dict | None = None) -> "Project":
        slug = slugify(name)
        root = ensure_dir(Path(projects_root) / slug)
        manifest = ProjectManifest(
            name=name,
            created_utc=datetime.now(timezone.utc).isoformat(timespec="seconds"),
            config=config or {},
        )
        proj = cls(root, manifest)
        for d in (proj.audio_dir, proj.images_dir, proj.clips_dir, proj.output_dir, proj.logs_dir):
            ensure_dir(d)
        proj.save()
        return proj

    @classmethod
    def load(cls, project_dir: Path) -> "Project":
        path = Path(project_dir) / cls.MANIFEST_NAME
        with path.open("r", encoding="utf-8") as f:
            data = json.load(f)
        manifest = ProjectManifest.model_validate(data)
        return cls(Path(project_dir), manifest)

    # --------------------------------------------------------------- mutators
    def attach_audio(self, source_wav: Path, *, copy: bool = True) -> Path:
        """Place the source audio under `audio/source.wav`.

        We copy by default so the project is self-contained. Pass `copy=False`
        to keep a reference to the original location (useful for batch jobs
        that already have a corpus on disk).
        """
        ensure_dir(self.audio_dir)
        dest = self.audio_dir / "source.wav"
        if copy:
            shutil.copy2(source_wav, dest)
            ref = dest
        else:
            ref = source_wav
        if self.manifest.audio is None:
            self.manifest.audio = AudioMeta(
                path=str(ref), sample_rate=0, duration=0.0, bpm=0.0
            )
        else:
            self.manifest.audio.path = str(ref)
        return ref

    def set_audio_meta(self, meta: AudioMeta) -> None:
        self.manifest.audio = meta

    def set_lyrics(self, lyrics: Lyrics) -> None:
        self.manifest.lyrics = lyrics

    def set_scenes(self, scenes: list[Scene]) -> None:
        self.manifest.scenes = scenes

    # ---------------------------------------------------------------- output
    def set_final_video(self, path: Path) -> None:
        self.manifest.final_video_path = str(path)

    # ----------------------------------------------------------------- I/O
    def save(self) -> None:
        ensure_dir(self.root)
        payload = self.manifest.model_dump(mode="json")
        # Write atomically: tmp file in the same dir, then os.replace.
        fd, tmp_name = tempfile.mkstemp(prefix=".manifest-", suffix=".tmp", dir=str(self.root))
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                json.dump(payload, f, indent=2, sort_keys=False)
            os.replace(tmp_name, self.manifest_path)
        except Exception:
            try:
                os.unlink(tmp_name)
            except OSError:
                pass
            raise
