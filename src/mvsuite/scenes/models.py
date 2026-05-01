"""Scene + Frame domain model.

A Project is a tree:

    Project
      ├── audio (path + analysis)
      ├── lyrics (aligned word/segment list)
      └── scenes: list[Scene]
            └── frames: list[Frame]   # each Frame == one short generated clip

Frames are the atomic regeneration unit — when the user clicks "Remake this
frame", we re-run the image+video gen for that single Frame and reassemble.
"""

from __future__ import annotations

from enum import Enum
from typing import Annotated, Literal
from uuid import uuid4

from pydantic import BaseModel, Field, field_validator


def _new_id() -> str:
    return uuid4().hex[:12]


class FrameStatus(str, Enum):
    PENDING = "pending"
    IMAGE_DONE = "image_done"
    VIDEO_DONE = "video_done"
    FAILED = "failed"
    LOCKED = "locked"  # User has explicitly approved — skip during batch regen.


class Frame(BaseModel):
    """A single generated clip within a Scene.

    `image_prompt` is what gets sent to the image model (FLUX). `motion_prompt`
    feeds the video model on top of (or alongside) the still. `seed` lets the
    user reproduce a specific generation; if `None` the backend rolls one and
    writes it back so subsequent regens with the same seed are deterministic.
    """

    id: Annotated[str, Field(default_factory=_new_id)]
    index: int                         # Frame index within its parent scene.
    start_time: float                  # Absolute seconds in the song.
    duration: float                    # Seconds.
    image_prompt: str = ""
    motion_prompt: str = ""
    negative_prompt: str = ""
    seed: int | None = None
    status: FrameStatus = FrameStatus.PENDING
    image_path: str | None = None      # Relative to project root.
    clip_path: str | None = None
    error: str | None = None

    @field_validator("duration")
    @classmethod
    def _duration_positive(cls, v: float) -> float:
        if v <= 0:
            raise ValueError("Frame duration must be positive.")
        return v

    @property
    def end_time(self) -> float:
        return self.start_time + self.duration


class Scene(BaseModel):
    id: Annotated[str, Field(default_factory=_new_id)]
    index: int
    label: str = ""                    # e.g. "verse_1", "chorus_2", "drop".
    start_time: float
    end_time: float
    lyric_excerpt: str = ""
    style_tag: str = ""                # Optional per-scene style override.
    frames: list[Frame] = Field(default_factory=list)

    @property
    def duration(self) -> float:
        return self.end_time - self.start_time


class AudioMeta(BaseModel):
    path: str
    sample_rate: int
    duration: float
    bpm: float
    beats: list[float] = Field(default_factory=list)
    downbeats: list[float] = Field(default_factory=list)
    sections: list[tuple[float, float, str]] = Field(default_factory=list)


class LyricWord(BaseModel):
    word: str
    start: float
    end: float
    confidence: float = 1.0


class Lyrics(BaseModel):
    text: str = ""
    language: str | None = None
    words: list[LyricWord] = Field(default_factory=list)


class ProjectManifest(BaseModel):
    """Top-level project document persisted as `project.json`."""

    schema_version: Literal[1] = 1
    name: str
    created_utc: str
    audio: AudioMeta | None = None
    lyrics: Lyrics = Field(default_factory=Lyrics)
    scenes: list[Scene] = Field(default_factory=list)
    config: dict = Field(default_factory=dict)
    final_video_path: str | None = None
