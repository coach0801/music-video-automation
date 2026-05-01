"""FLUX image backend via 🤗 diffusers.

We use `FluxPipeline` because the dev/schnell weights load cleanly that way
and the API is stable. For GGUF-quantised FLUX weights, the user can point
`gguf_transformer_path` at a local file and we'll wire in
`GGUFQuantizationConfig` — that pathway lets the model fit in ~12 GB VRAM
which matters on consumer cards.
"""

from __future__ import annotations

from pathlib import Path

from mvsuite.generators.base import (
    GenerationError,
    ImageGenerator,
    ImageRequest,
    register_image_backend,
)
from mvsuite.util.logging import get_logger

log = get_logger(__name__)

_DTYPE_MAP = {
    "float16": "float16",
    "fp16": "float16",
    "bfloat16": "bfloat16",
    "bf16": "bfloat16",
    "float32": "float32",
    "fp32": "float32",
}


class FluxImage(ImageGenerator):
    name = "flux"

    def __init__(self, config: dict) -> None:
        self.config = config or {}
        self._pipe = None  # Lazy: don't pay the load cost until first generate().

    def warmup(self) -> None:
        self._ensure_pipe()

    def _ensure_pipe(self) -> None:
        if self._pipe is not None:
            return
        try:
            import torch
            from diffusers import FluxPipeline
        except ImportError as e:                                  # pragma: no cover
            raise GenerationError(
                "Install the 'gen' extras to use the FLUX backend "
                "(pip install 'mvsuite[gen]')."
            ) from e

        model_id = self.config.get("model_id", "black-forest-labs/FLUX.1-dev")
        dtype_name = _DTYPE_MAP.get(self.config.get("dtype", "bfloat16"), "bfloat16")
        torch_dtype = getattr(torch, dtype_name)

        gguf_path = self.config.get("gguf_transformer_path")
        if gguf_path:
            try:
                from diffusers import FluxTransformer2DModel, GGUFQuantizationConfig
            except ImportError as e:                              # pragma: no cover
                raise GenerationError(
                    "Loading GGUF FLUX requires diffusers >= 0.31 with GGUF support."
                ) from e
            log.info("Loading FLUX transformer from GGUF: %s", gguf_path)
            transformer = FluxTransformer2DModel.from_single_file(
                gguf_path,
                quantization_config=GGUFQuantizationConfig(compute_dtype=torch_dtype),
                torch_dtype=torch_dtype,
            )
            pipe = FluxPipeline.from_pretrained(
                model_id,
                transformer=transformer,
                torch_dtype=torch_dtype,
            )
        else:
            log.info("Loading FLUX pipeline %s (dtype=%s)", model_id, dtype_name)
            pipe = FluxPipeline.from_pretrained(model_id, torch_dtype=torch_dtype)

        # Memory-friendly defaults for consumer GPUs. Users can override.
        if torch.cuda.is_available():
            try:
                pipe.enable_model_cpu_offload()
            except Exception:                                     # pragma: no cover
                pipe = pipe.to("cuda")
        try:
            pipe.enable_vae_slicing()
            pipe.enable_vae_tiling()
        except Exception:                                         # pragma: no cover
            pass

        self._pipe = pipe

    def generate(self, request: ImageRequest) -> Path:
        if request.output_path is None:
            raise GenerationError("output_path is required.")
        self._ensure_pipe()
        import torch

        gen_kwargs = dict(
            prompt=request.prompt,
            width=request.width or self.config.get("width", 1024),
            height=request.height or self.config.get("height", 1024),
            num_inference_steps=int(self.config.get("steps", 28)),
            guidance_scale=float(self.config.get("guidance", 3.5)),
        )
        if request.negative_prompt:
            # FLUX doesn't accept a true negative prompt; we prepend an
            # avoidance clause to the positive prompt instead.
            gen_kwargs["prompt"] = f"{request.prompt}. Avoid: {request.negative_prompt}"

        seed = request.seed if request.seed is not None else self.config.get("seed")
        if seed is not None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
            gen_kwargs["generator"] = torch.Generator(device=device).manual_seed(int(seed))

        log.info("FLUX generating @%dx%d: %s", gen_kwargs["width"], gen_kwargs["height"],
                 request.prompt[:80])
        result = self._pipe(**gen_kwargs)                         # type: ignore[union-attr]
        image = result.images[0]
        request.output_path.parent.mkdir(parents=True, exist_ok=True)
        image.save(request.output_path)
        return request.output_path


register_image_backend("flux", lambda cfg: FluxImage(cfg))
