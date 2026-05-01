"""Backend interface for image and video generators.

Two abstract bases plus a tiny registry. Concrete backends register themselves
on import. We resolve a backend by name (`"flux"`, `"hunyuan"`, `"stub"`) so
the user can hot-swap via config without touching code.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from mvsuite.util.logging import get_logger

log = get_logger(__name__)


class GenerationError(RuntimeError):
    """Raised when a backend fails to produce its output."""


@dataclass(frozen=True)
class ImageRequest:
    prompt: str
    negative_prompt: str = ""
    width: int = 1024
    height: int = 1024
    seed: int | None = None
    output_path: Path | None = None


@dataclass(frozen=True)
class VideoRequest:
    prompt: str
    motion_prompt: str = ""
    negative_prompt: str = ""
    init_image_path: Path | None = None    # Image-to-video conditioning.
    width: int = 1280
    height: int = 720
    duration_seconds: float = 4.0
    seed: int | None = None
    output_path: Path | None = None


class ImageGenerator(ABC):
    name: str

    @abstractmethod
    def generate(self, request: ImageRequest) -> Path:
        """Generate one image, write it to `request.output_path`, return that path."""

    def warmup(self) -> None:                 # Optional override.
        return None


class VideoGenerator(ABC):
    name: str

    @abstractmethod
    def generate(self, request: VideoRequest) -> Path:
        """Generate one short video clip, write it to `request.output_path`."""

    def warmup(self) -> None:
        return None


# --------------------------------------------------------------------- registry

_ImageFactory = Callable[[dict], ImageGenerator]
_VideoFactory = Callable[[dict], VideoGenerator]

_image_backends: dict[str, _ImageFactory] = {}
_video_backends: dict[str, _VideoFactory] = {}


def register_image_backend(name: str, factory: _ImageFactory) -> None:
    _image_backends[name] = factory


def register_video_backend(name: str, factory: _VideoFactory) -> None:
    _video_backends[name] = factory


def get_image_backend(name: str, config: dict) -> ImageGenerator:
    _ensure_imported()
    if name not in _image_backends:
        raise KeyError(f"Unknown image backend '{name}'. Available: {sorted(_image_backends)}")
    log.info("Initialising image backend: %s", name)
    return _image_backends[name](config)


def get_video_backend(name: str, config: dict) -> VideoGenerator:
    _ensure_imported()
    if name not in _video_backends:
        raise KeyError(f"Unknown video backend '{name}'. Available: {sorted(_video_backends)}")
    log.info("Initialising video backend: %s", name)
    return _video_backends[name](config)


_imported = False


def _ensure_imported() -> None:
    """Import concrete backend modules so they register themselves.

    We do this lazily to keep `import mvsuite.generators` cheap — the heavy
    diffusers/torch imports only happen when the user actually requests a
    real backend.
    """
    global _imported
    if _imported:
        return
    from mvsuite.generators import stub  # noqa: F401  — registers 'stub'
    try:
        from mvsuite.generators import flux  # noqa: F401
    except Exception as e:                                           # pragma: no cover
        log.debug("FLUX backend not loadable: %s", e)
    try:
        from mvsuite.generators import hunyuan_video  # noqa: F401
    except Exception as e:                                           # pragma: no cover
        log.debug("Hunyuan backend not loadable: %s", e)
    _imported = True
