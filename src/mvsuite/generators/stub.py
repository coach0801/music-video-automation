"""Headless stub backends.

These produce real PNG/MP4 files (a deterministic gradient image and a short
silent clip) so the *pipeline itself* can be exercised on machines without a
GPU — useful for CI, for the GUI on a developer laptop, and for the demo
sample script. Output has no artistic value; it exists purely to validate
plumbing end-to-end.
"""

from __future__ import annotations

import hashlib
import math
import subprocess
from pathlib import Path

import numpy as np
from PIL import Image

from mvsuite.generators.base import (
    GenerationError,
    ImageGenerator,
    ImageRequest,
    VideoGenerator,
    VideoRequest,
    register_image_backend,
    register_video_backend,
)
from mvsuite.util.logging import get_logger

log = get_logger(__name__)


def _seed_from(request_prompt: str, seed: int | None) -> int:
    if seed is not None:
        return seed % (2**32 - 1)
    digest = hashlib.sha256(request_prompt.encode("utf-8")).digest()[:4]
    return int.from_bytes(digest, "big")


class StubImage(ImageGenerator):
    name = "stub"

    def __init__(self, _config: dict) -> None:
        pass

    def generate(self, request: ImageRequest) -> Path:
        if request.output_path is None:
            raise GenerationError("output_path is required.")
        seed = _seed_from(request.prompt, request.seed)
        rng = np.random.default_rng(seed)

        h, w = request.height, request.width
        # Diagonal gradient in two complementary colours derived from the seed.
        c1 = rng.integers(40, 220, size=3)
        c2 = (255 - c1) % 256
        ramp = np.linspace(0, 1, w + h, dtype=np.float32)[:, None]
        gradient = np.zeros((h, w, 3), dtype=np.float32)
        for y in range(h):
            row = ramp[y : y + w].squeeze()
            gradient[y] = c1 * (1 - row[:, None]) + c2 * row[:, None]
        img = Image.fromarray(np.clip(gradient, 0, 255).astype(np.uint8), mode="RGB")
        request.output_path.parent.mkdir(parents=True, exist_ok=True)
        img.save(request.output_path, format="PNG", optimize=True)
        log.debug("stub-image: wrote %s (seed=%d)", request.output_path, seed)
        return request.output_path


class StubVideo(VideoGenerator):
    """Animates the stub still by panning + adding a brightness pulse."""

    name = "stub"

    def __init__(self, _config: dict) -> None:
        pass

    def generate(self, request: VideoRequest) -> Path:
        if request.output_path is None:
            raise GenerationError("output_path is required.")

        seed = _seed_from(request.prompt + request.motion_prompt, request.seed)
        if request.init_image_path is not None and request.init_image_path.exists():
            base = np.array(
                Image.open(request.init_image_path)
                .convert("RGB")
                .resize((request.width, request.height))
            )
        else:
            stub_img = StubImage({}).generate(
                ImageRequest(
                    prompt=request.prompt,
                    width=request.width,
                    height=request.height,
                    seed=seed,
                    output_path=request.output_path.with_suffix(".png"),
                )
            )
            base = np.array(Image.open(stub_img))

        fps = 24
        n_frames = max(1, int(request.duration_seconds * fps))
        request.output_path.parent.mkdir(parents=True, exist_ok=True)

        proc = subprocess.Popen(
            [
                "ffmpeg",
                "-y",
                "-loglevel", "error",
                "-f", "rawvideo",
                "-pix_fmt", "rgb24",
                "-s", f"{request.width}x{request.height}",
                "-r", str(fps),
                "-i", "-",
                "-c:v", "libx264",
                "-pix_fmt", "yuv420p",
                "-crf", "20",
                "-preset", "veryfast",
                str(request.output_path),
            ],
            stdin=subprocess.PIPE,
        )
        if proc.stdin is None:                                       # pragma: no cover
            raise GenerationError("Failed to open ffmpeg stdin.")

        for i in range(n_frames):
            t = i / max(1, n_frames - 1)
            shift = int(20 * math.sin(t * math.pi * 2))
            brightness = 0.85 + 0.15 * math.sin(t * math.pi)
            frame = np.roll(base, shift, axis=1)
            frame = np.clip(frame.astype(np.float32) * brightness, 0, 255).astype(np.uint8)
            proc.stdin.write(frame.tobytes())
        proc.stdin.close()
        if proc.wait() != 0:
            raise GenerationError(f"ffmpeg exited {proc.returncode}")

        log.debug("stub-video: wrote %s (%d frames)", request.output_path, n_frames)
        return request.output_path


register_image_backend("stub", lambda cfg: StubImage(cfg))
register_video_backend("stub", lambda cfg: StubVideo(cfg))
