"""Hunyuan-Video backend via 🤗 diffusers.

Two pipeline classes are involved:

  * `HunyuanVideoPipeline` — text-to-video. Always available.
  * `HunyuanVideoImageToVideoPipeline` — image-to-video. Available in
    `diffusers >= 0.32` and requires the matching `*-I2V` checkpoint
    (`tencent/HunyuanVideo-I2V`). When a frame already has a generated still
    *and* the i2v pipeline is importable *and* the user has set
    `image_to_video.model_id` in config, we use it. Otherwise we degrade
    cleanly to text-to-video and log the fact rather than silently passing
    `image=` to a pipeline that ignores the kwarg.

This means a freshly cloned repo runs end-to-end in t2v mode with the default
weights, and the user opts into i2v by adding two lines of config plus
downloading the I2V checkpoint.

GGUF support: both the t2v and i2v transformers can be loaded from a single
GGUF file via `gguf_transformer_path` (or `image_to_video.gguf_transformer_path`).
"""

from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Any

from mvsuite.generators.base import (
    GenerationError,
    VideoGenerator,
    VideoRequest,
    register_video_backend,
)
from mvsuite.util.logging import get_logger

log = get_logger(__name__)


class HunyuanVideo(VideoGenerator):
    name = "hunyuan"

    def __init__(self, config: dict) -> None:
        self.config = config or {}
        self._t2v_pipe: Any = None
        self._i2v_pipe: Any = None
        # Reported once per session so logs don't get spammy.
        self._i2v_unavailable_logged = False

    def warmup(self) -> None:
        self._ensure_t2v()

    # ------------------------------------------------------------ loaders

    def _ensure_t2v(self) -> None:
        if self._t2v_pipe is not None:
            return
        torch, HunyuanVideoPipeline, HunyuanVideoTransformer3DModel, gguf_cfg_cls = self._import_diffusers()

        model_id = self.config.get("model_id", "tencent/HunyuanVideo")
        torch_dtype = getattr(torch, self.config.get("dtype", "bfloat16"))

        transformer = self._maybe_load_gguf_transformer(
            HunyuanVideoTransformer3DModel,
            gguf_cfg_cls,
            self.config.get("gguf_transformer_path"),
            torch_dtype,
        )

        log.info("Loading Hunyuan-Video text-to-video pipeline %s", model_id)
        kwargs: dict = {"torch_dtype": torch_dtype}
        if transformer is not None:
            kwargs["transformer"] = transformer
        self._t2v_pipe = self._finalize(HunyuanVideoPipeline.from_pretrained(model_id, **kwargs))

    def _ensure_i2v(self) -> bool:
        """Returns True if the i2v pipeline is ready, False if unavailable."""
        if self._i2v_pipe is not None:
            return True

        i2v_cfg = self.config.get("image_to_video") or {}
        i2v_model_id = i2v_cfg.get("model_id")
        if not i2v_model_id:
            if not self._i2v_unavailable_logged:
                log.info(
                    "Hunyuan image-to-video not configured "
                    "(set generators.hunyuan.image_to_video.model_id). "
                    "Falling back to text-to-video.",
                )
                self._i2v_unavailable_logged = True
            return False

        torch, _, HunyuanVideoTransformer3DModel, gguf_cfg_cls = self._import_diffusers()
        try:
            from diffusers import HunyuanVideoImageToVideoPipeline  # type: ignore
        except ImportError:
            if not self._i2v_unavailable_logged:
                log.warning(
                    "diffusers does not export HunyuanVideoImageToVideoPipeline "
                    "(needs >= 0.32). Falling back to text-to-video.",
                )
                self._i2v_unavailable_logged = True
            return False

        torch_dtype = getattr(torch, i2v_cfg.get("dtype", self.config.get("dtype", "bfloat16")))
        transformer = self._maybe_load_gguf_transformer(
            HunyuanVideoTransformer3DModel,
            gguf_cfg_cls,
            i2v_cfg.get("gguf_transformer_path"),
            torch_dtype,
        )

        log.info("Loading Hunyuan-Video image-to-video pipeline %s", i2v_model_id)
        kwargs: dict = {"torch_dtype": torch_dtype}
        if transformer is not None:
            kwargs["transformer"] = transformer
        self._i2v_pipe = self._finalize(
            HunyuanVideoImageToVideoPipeline.from_pretrained(i2v_model_id, **kwargs)
        )
        return True

    def _import_diffusers(self):
        try:
            import torch
            from diffusers import (
                HunyuanVideoPipeline,
                HunyuanVideoTransformer3DModel,
            )
        except ImportError as e:
            raise GenerationError(
                "Install the 'gen' extras to use Hunyuan-Video "
                "(pip install 'mvsuite[gen]')."
            ) from e
        try:
            from diffusers import GGUFQuantizationConfig
        except ImportError:
            GGUFQuantizationConfig = None  # type: ignore[assignment]
        return torch, HunyuanVideoPipeline, HunyuanVideoTransformer3DModel, GGUFQuantizationConfig

    def _maybe_load_gguf_transformer(self, transformer_cls, gguf_cfg_cls, gguf_path, torch_dtype):
        if not gguf_path:
            return None
        if gguf_cfg_cls is None:
            raise GenerationError(
                "GGUF loading needs diffusers >= 0.31 with GGUFQuantizationConfig support."
            )
        log.info("Loading Hunyuan transformer from GGUF: %s", gguf_path)
        return transformer_cls.from_single_file(
            gguf_path,
            quantization_config=gguf_cfg_cls(compute_dtype=torch_dtype),
            torch_dtype=torch_dtype,
        )

    def _finalize(self, pipe):
        import torch
        if torch.cuda.is_available():
            try:
                pipe.enable_model_cpu_offload()
            except Exception:                                          # pragma: no cover
                pipe = pipe.to("cuda")
        try:
            pipe.vae.enable_tiling()
        except Exception:                                              # pragma: no cover
            pass
        return pipe

    # ------------------------------------------------------------ generate

    def generate(self, request: VideoRequest) -> Path:
        if request.output_path is None:
            raise GenerationError("output_path is required.")

        wants_image = (
            request.init_image_path is not None and request.init_image_path.exists()
        )
        use_i2v = wants_image and self._ensure_i2v()
        if not use_i2v:
            self._ensure_t2v()
        pipe = self._i2v_pipe if use_i2v else self._t2v_pipe

        import torch

        # Hunyuan emits at a fixed model fps; map duration → num_frames
        # (rounded to nearest 4n+1 because the model is happiest there).
        source_fps = self.config.get("source_fps", 16)
        target_frames = max(9, int(request.duration_seconds * source_fps))
        target_frames = ((target_frames - 1) // 4) * 4 + 1
        target_frames = min(target_frames, int(self.config.get("max_frames", 129)))

        prompt = request.prompt
        if request.motion_prompt:
            prompt = f"{prompt}. Camera: {request.motion_prompt}"

        gen_kwargs: dict = dict(
            prompt=prompt,
            num_frames=target_frames,
            height=request.height or self.config.get("height", 720),
            width=request.width or self.config.get("width", 1280),
            num_inference_steps=int(self.config.get("steps", 30)),
            guidance_scale=float(self.config.get("guidance", 6.0)),
        )

        if use_i2v:
            from PIL import Image
            gen_kwargs["image"] = Image.open(request.init_image_path).convert("RGB")

        seed = request.seed if request.seed is not None else self.config.get("seed")
        if seed is not None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
            gen_kwargs["generator"] = torch.Generator(device=device).manual_seed(int(seed))

        log.info("Hunyuan generating %d frames @%dx%d (mode=%s)",
                 target_frames, gen_kwargs["width"], gen_kwargs["height"],
                 "i2v" if use_i2v else "t2v")
        result = pipe(**gen_kwargs)
        frames = result.frames[0]                                      # list[PIL.Image]

        request.output_path.parent.mkdir(parents=True, exist_ok=True)
        _encode_with_ffmpeg(frames, request.output_path, fps=source_fps,
                            width=gen_kwargs["width"], height=gen_kwargs["height"])
        return request.output_path


def _encode_with_ffmpeg(frames, out_path: Path, *, fps: int, width: int, height: int) -> None:
    """Pipe PIL frames directly into ffmpeg → libx264 mp4."""
    proc = subprocess.Popen(
        [
            "ffmpeg",
            "-y",
            "-loglevel", "error",
            "-f", "rawvideo",
            "-pix_fmt", "rgb24",
            "-s", f"{width}x{height}",
            "-r", str(fps),
            "-i", "-",
            "-c:v", "libx264",
            "-pix_fmt", "yuv420p",
            "-crf", "18",
            "-preset", "medium",
            str(out_path),
        ],
        stdin=subprocess.PIPE,
    )
    if proc.stdin is None:                                             # pragma: no cover
        raise GenerationError("Failed to open ffmpeg stdin.")
    import numpy as np
    for frame in frames:
        arr = np.asarray(frame.convert("RGB").resize((width, height)))
        proc.stdin.write(arr.tobytes())
    proc.stdin.close()
    if proc.wait() != 0:                                               # pragma: no cover
        raise GenerationError(f"ffmpeg exited {proc.returncode}")


register_video_backend("hunyuan", lambda cfg: HunyuanVideo(cfg))
