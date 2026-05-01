"""End-to-end smoke test using the stub backends.

Validates that the pipeline plumbing is correct without touching FLUX or
Hunyuan-Video. Skipped automatically if ffmpeg isn't on PATH.
"""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest

from mvsuite import pipeline
from mvsuite.config import load_config
from mvsuite.project import Project


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not available")
def test_full_pipeline_with_stub_backends(tmp_path: Path, click_track_wav: Path) -> None:
    cfg = load_config(overrides={
        "generators": {"image_backend": "stub", "video_backend": "stub"},
        "scenes": {"target_scene_count": 6, "clip_seconds": 1.0, "frames_per_scene": 1},
        "project": {"resolution": [320, 240], "fps": 12, "video_crf": 28},
    })

    project = Project.create(tmp_path / "projects", "smoke")
    project.attach_audio(click_track_wav)

    pipeline.analyse_project(project, config=cfg)
    pipeline.segment_project(project, config=cfg, master_vision="abstract test pattern")
    pipeline.generate_images(project, config=cfg)
    pipeline.generate_videos(project, config=cfg)
    out = pipeline.assemble(project, config=cfg)

    assert out.exists()
    assert out.stat().st_size > 1024
