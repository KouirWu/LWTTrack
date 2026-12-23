"""Visual Fourier Prompt module for LWTTrack Fast-iTPN."""

from typing import Optional

import torch
from torch import nn


class FrequencyCuedPrompt(nn.Module):
    """Build per-layer learnable prompts with a Fourier prompt suffix.

    Args:
        depth: Number of main Transformer blocks that can receive prompts.
        embed_dim: Token embedding dimension.
        prompt_length: Number of prompt tokens inserted at a prompted layer.
        fourier_ratio: Fraction of prompt tokens computed through FFT.
        fourier_mode: Fourier prompt construction, either ``serial`` or
            ``parallel_gated``.
        cross_layer: Whether to add a transformed previous layer prompt.
        init_scale: Initial value for the learnable per-layer prompt scale.
        prompt_dropout: Dropout probability applied to the final prompt.

    The module only transforms prompt tokens. It never applies FFT to image
    tensors, feature maps, search tokens, or template tokens.
    """

    def __init__(
        self,
        depth: int,
        embed_dim: int,
        prompt_length: int = 10,
        fourier_ratio: float = 0.2,
        fourier_mode: str = "serial",
        cross_layer: bool = True,
        init_scale: float = 1e-3,
        prompt_dropout: float = 0.0,
    ):
        super().__init__()
        self._validate_init_args(depth, embed_dim, prompt_length, fourier_ratio, fourier_mode, prompt_dropout)

        self.depth = int(depth)
        self.embed_dim = int(embed_dim)
        self.prompt_length = int(prompt_length)
        self.fourier_ratio = float(fourier_ratio)
        self.fourier_mode = str(fourier_mode)
        self.cross_layer = bool(cross_layer)

        self.num_fourier_prompts = max(1, int(round(self.prompt_length * self.fourier_ratio)))
        if self.num_fourier_prompts > self.prompt_length:
            raise ValueError(
                "num_fourier must be <= prompt_length, got {} > {}".format(
                    self.num_fourier_prompts, self.prompt_length
                )
            )
        self.num_spatial_prompts = self.prompt_length - self.num_fourier_prompts

        self.prompt_bank = nn.Parameter(torch.empty(self.depth, 1, self.prompt_length, self.embed_dim))
        nn.init.trunc_normal_(self.prompt_bank, std=0.02)

        self.prompt_transforms = nn.ModuleList(
            [nn.Linear(self.embed_dim, self.embed_dim) for _ in range(self.depth)]
        )
        self.prompt_norms = nn.ModuleList([nn.LayerNorm(self.embed_dim) for _ in range(self.depth)])
        self.prompt_scale = nn.Parameter(torch.full((self.depth,), float(init_scale)))
        if self.fourier_mode == "parallel_gated":
            self.prompt_fourier_gate = nn.Parameter(torch.zeros(self.depth, 3))
        else:
            self.register_parameter("prompt_fourier_gate", None)
        self.prompt_dropout = nn.Dropout(float(prompt_dropout))

    @staticmethod
    def _validate_init_args(
        depth: int,
        embed_dim: int,
        prompt_length: int,
        fourier_ratio: float,
        fourier_mode: str,
        prompt_dropout: float,
    ) -> None:
        if not isinstance(depth, int) or depth <= 0:
            raise ValueError("depth must be a positive int, got {}".format(depth))
        if not isinstance(embed_dim, int) or embed_dim <= 0:
            raise ValueError("embed_dim must be a positive int, got {}".format(embed_dim))
        if not isinstance(prompt_length, int) or prompt_length < 2:
            raise ValueError("prompt_length must be an int >= 2, got {}".format(prompt_length))
        if not isinstance(fourier_ratio, (float, int)) or not (0 < float(fourier_ratio) <= 1):
            raise ValueError("fourier_ratio must be in (0, 1], got {}".format(fourier_ratio))
        if fourier_mode not in ("serial", "parallel_gated"):
            raise ValueError("fourier_mode must be 'serial' or 'parallel_gated', got {}".format(fourier_mode))
        if not isinstance(prompt_dropout, (float, int)) or not (0 <= float(prompt_dropout) < 1):
            raise ValueError("prompt_dropout must be in [0, 1), got {}".format(prompt_dropout))

    def _validate_forward_args(
        self,
        layer_index: int,
        batch_size: int,
        previous_prompt: Optional[torch.Tensor],
    ) -> None:
        if not isinstance(layer_index, int):
            raise TypeError("layer_index must be an int, got {}".format(type(layer_index).__name__))
        if layer_index < 0 or layer_index >= self.depth:
            raise IndexError("layer_index {} out of range [0, {})".format(layer_index, self.depth))
        if not isinstance(batch_size, int) or batch_size <= 0:
            raise ValueError("batch_size must be a positive int, got {}".format(batch_size))
        if previous_prompt is None:
            return
        if not isinstance(previous_prompt, torch.Tensor):
            raise TypeError("previous_prompt must be a torch.Tensor or None")
        expected = (batch_size, self.prompt_length, self.embed_dim)
        if tuple(previous_prompt.shape) != expected:
            raise ValueError(
                "previous_prompt shape must be {}, got {}".format(
                    expected, tuple(previous_prompt.shape)
                )
            )
        if not torch.is_floating_point(previous_prompt):
            raise TypeError("previous_prompt must be a floating point tensor")

    def _serial_fourier_prompt(self, fourier_seed: torch.Tensor) -> torch.Tensor:
        freq_prompt = torch.fft.fft(fourier_seed.float(), dim=-1, norm="ortho")
        freq_prompt = torch.fft.fft(freq_prompt, dim=-2, norm="ortho")
        return freq_prompt.real.to(fourier_seed.dtype)

    def _parallel_gated_fourier_prompt(self, layer_index: int, fourier_seed: torch.Tensor) -> torch.Tensor:
        channel_freq = torch.fft.fft(fourier_seed.float(), dim=-1, norm="ortho").real.to(fourier_seed.dtype)
        token_freq = torch.fft.fft(fourier_seed.float(), dim=-2, norm="ortho").real.to(fourier_seed.dtype)
        branches = torch.stack([fourier_seed, channel_freq, token_freq], dim=0)
        gate = torch.softmax(self.prompt_fourier_gate[layer_index], dim=0).to(fourier_seed.dtype)
        return (branches * gate.view(3, 1, 1, 1)).sum(dim=0)

    def _build_fourier_prompt(self, layer_index: int, fourier_seed: torch.Tensor) -> torch.Tensor:
        if self.fourier_mode == "serial":
            return self._serial_fourier_prompt(fourier_seed)
        if self.fourier_mode == "parallel_gated":
            return self._parallel_gated_fourier_prompt(layer_index, fourier_seed)
        raise RuntimeError("Unsupported fourier_mode: {}".format(self.fourier_mode))

    def forward(
        self,
        layer_index: int,
        batch_size: int,
        previous_prompt: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Return prompt tokens for one main Transformer layer.

        Args:
            layer_index: 0-based index within the main Fast-iTPN Transformer blocks.
            batch_size: Current batch size.
            previous_prompt: Prompt output from the most recent FCP layer, shaped
                ``[B, prompt_length, embed_dim]``. It is optional for the first
                prompted layer and for runs with ``cross_layer=False``.

        Returns:
            Tensor shaped ``[B, prompt_length, embed_dim]`` on the prompt bank's
            device and dtype.
        """
        self._validate_forward_args(layer_index, batch_size, previous_prompt)

        base_prompt = self.prompt_bank[layer_index].expand(batch_size, -1, -1)
        if previous_prompt is not None and self.cross_layer:
            if previous_prompt.device != base_prompt.device:
                raise ValueError(
                    "previous_prompt device {} does not match prompt device {}".format(
                        previous_prompt.device, base_prompt.device
                    )
                )
            base_prompt = base_prompt + self.prompt_transforms[layer_index](previous_prompt)

        spatial_prompt = base_prompt[:, : self.num_spatial_prompts, :]
        fourier_seed = base_prompt[:, self.num_spatial_prompts :, :]
        freq_prompt = self._build_fourier_prompt(layer_index, fourier_seed)

        prompt = torch.cat([spatial_prompt, freq_prompt], dim=1)
        scale = torch.tanh(self.prompt_scale[layer_index])
        prompt = scale * prompt
        prompt = self.prompt_norms[layer_index](prompt)
        prompt = self.prompt_dropout(prompt)
        return prompt
