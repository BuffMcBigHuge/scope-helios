"""Helios Distilled autoregressive video generation pipeline for Daydream Scope.

Uses the HuggingFace diffusers ModularPipeline API to load and run the
Helios-Distilled model, which generates video autoregressively in 33-frame
chunks via pyramid multi-scale denoising with multi-term memory patchification.

The Scope integration calls the diffusers pipeline once per `__call__` invocation,
generating `num_frames` frames and returning them in THWC [0, 1] format.
"""

import gc
import logging
import time
from typing import TYPE_CHECKING

import torch

from scope.core.pipelines.interface import Pipeline

from .schema import HeliosConfig

if TYPE_CHECKING:
    from scope.core.pipelines.schema import BasePipelineConfig

logger = logging.getLogger(__name__)


class HeliosPipeline(Pipeline):
    """Helios Distilled video generation pipeline.

    Wraps the Helios-Distilled diffusers ModularPipeline for use within
    Daydream Scope. The model generates video autoregressively — each chunk
    produces 33 pixel frames (9 latent frames) using pyramid multi-scale
    denoising with only 2 steps per stage.

    Architecture:
        - Text encoder: UMT5-XXL
        - VAE: AutoencoderKLWan (temporal scale 4, spatial scale 8)
        - Transformer: HeliosTransformer3DModel (14B params, 40 layers)
        - Scheduler: HeliosDMDScheduler (distribution matching distillation)
        - Multi-term memory: long (4x compressed), mid (2x), short (1x)
    """

    @classmethod
    def get_config_class(cls) -> type["BasePipelineConfig"]:
        return HeliosConfig

    def __init__(
        self,
        height: int = 384,
        width: int = 640,
        num_frames: int = 240,
        pyramid_steps: int = 2,
        amplify_first_chunk: bool = True,
        offload_text_encoder: bool = True,
        device: torch.device | None = None,
        dtype: torch.dtype = torch.bfloat16,
        **kwargs,
    ):
        if device is None:
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        self.device = device
        self.dtype = dtype
        self.height = height
        self.width = width
        self.num_frames = num_frames
        self.pyramid_steps = pyramid_steps
        self.amplify_first_chunk = amplify_first_chunk
        self.offload_text_encoder = offload_text_encoder

        if kwargs:
            logger.debug(f"HeliosPipeline ignoring unknown kwargs: {list(kwargs.keys())}")

        start = time.time()
        logger.info("Loading Helios Distilled pipeline via diffusers ModularPipeline...")

        from diffusers import ClassifierFreeGuidance, ModularPipeline

        self._pipe = ModularPipeline.from_pretrained("BestWishYsh/Helios-Distilled")
        self._pipe.load_components(torch_dtype=self.dtype)

        # Helios-Distilled uses guidance_scale=1.0 (no CFG needed)
        guider = ClassifierFreeGuidance(guidance_scale=1.0)
        self._pipe.update_components(guider=guider)

        self._pipe.to(self.device)

        # Optionally offload text encoder to CPU after initial load
        if self.offload_text_encoder:
            self._offload_text_encoder()

        logger.info(f"Helios Distilled loaded in {time.time() - start:.2f}s")
        if torch.cuda.is_available():
            allocated = torch.cuda.memory_allocated() / 1024**3
            logger.info(f"GPU memory after load: {allocated:.2f} GB")

        self._cached_prompt_text: str | None = None

    def _offload_text_encoder(self) -> None:
        """Move text encoder to CPU to free VRAM."""
        try:
            if hasattr(self._pipe, "text_encoder") and self._pipe.text_encoder is not None:
                self._pipe.text_encoder.to("cpu")
                gc.collect()
                torch.cuda.empty_cache()
                logger.info("Text encoder offloaded to CPU")
        except Exception as e:
            logger.warning(f"Failed to offload text encoder: {e}")

    def _ensure_text_encoder_on_device(self) -> None:
        """Move text encoder back to GPU if it was offloaded."""
        if not self.offload_text_encoder:
            return
        try:
            if hasattr(self._pipe, "text_encoder") and self._pipe.text_encoder is not None:
                if next(self._pipe.text_encoder.parameters()).device.type == "cpu":
                    self._pipe.text_encoder.to(self.device)
                    if torch.cuda.is_available():
                        torch.cuda.synchronize()
                    logger.info("Text encoder moved back to GPU")
        except Exception as e:
            logger.warning(f"Failed to move text encoder to device: {e}")

    def __call__(self, **kwargs) -> dict:
        """Generate video from text prompt.

        Args:
            **kwargs: Generation parameters including:
                - prompts: List of prompt dicts with 'text' and 'weight' keys
                - base_seed: Random seed for generation
                - num_frames: Override frame count
                - height/width: Override resolution
                - pyramid_steps: Override denoising steps per stage
                - amplify_first_chunk: Override first chunk amplification

        Returns:
            Dictionary with "video" key containing [T, H, W, C] tensor in [0, 1] range.
        """
        return self._generate(**kwargs)

    @torch.inference_mode()
    def _generate(self, **kwargs) -> dict:
        prompts = kwargs.get("prompts", [{"text": "a beautiful landscape", "weight": 1.0}])
        seed = kwargs.get("base_seed", kwargs.get("seed", 42))
        num_frames = kwargs.get("num_frames", self.num_frames)
        height = kwargs.get("height", self.height)
        width = kwargs.get("width", self.width)
        pyramid_steps = kwargs.get("pyramid_steps", self.pyramid_steps)
        amplify_first_chunk = kwargs.get("amplify_first_chunk", self.amplify_first_chunk)

        prompt_text = prompts[0]["text"] if prompts else "a beautiful landscape"

        # Ensure text encoder is available for encoding
        prompt_changed = prompt_text != self._cached_prompt_text
        if prompt_changed:
            self._ensure_text_encoder_on_device()

        steps_list = [pyramid_steps] * 3

        logger.info(
            f"Generating {num_frames} frames at {height}x{width}, "
            f"pyramid_steps={steps_list}, seed={seed}"
        )

        gen_start = time.time()

        output = self._pipe(
            prompt=prompt_text,
            height=height,
            width=width,
            num_frames=num_frames,
            pyramid_num_inference_steps_list=steps_list,
            is_amplify_first_chunk=amplify_first_chunk,
            generator=torch.Generator(self.device).manual_seed(seed),
            output="videos",
        )

        gen_time = time.time() - gen_start
        logger.info(f"Generation completed in {gen_time:.2f}s")

        self._cached_prompt_text = prompt_text

        # Offload text encoder after generation to free VRAM
        if prompt_changed and self.offload_text_encoder:
            self._offload_text_encoder()

        # output is a list of video tensors; take the first
        video = output[0]

        # Convert to the format Scope expects: [T, H, W, C] float32 in [0, 1]
        if isinstance(video, list):
            video = torch.stack([
                frame if isinstance(frame, torch.Tensor) else torch.tensor(frame)
                for frame in video
            ])

        if not isinstance(video, torch.Tensor):
            import numpy as np
            video = torch.from_numpy(np.array(video))

        # Handle various output shapes from diffusers
        if video.ndim == 4:
            # Could be THWC or TCHW
            if video.shape[-1] in (1, 3, 4):
                pass  # Already THWC
            elif video.shape[1] in (1, 3, 4):
                video = video.permute(0, 2, 3, 1)  # TCHW -> THWC
        elif video.ndim == 5:
            # BTCHW or BTHWC — drop batch dim
            video = video.squeeze(0)
            if video.shape[1] in (1, 3, 4) and video.shape[-1] not in (1, 3, 4):
                video = video.permute(0, 2, 3, 1)  # TCHW -> THWC

        video = video.float()

        # Normalize to [0, 1] if needed
        if video.max() > 1.5:
            video = video / 255.0

        video = video.clamp(0.0, 1.0)

        logger.info(f"Output video shape: {video.shape}")

        return {"video": video}
