import math
import hashlib
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

from app.models.xception_detector import XceptionNet, XceptionBackbone, SeparableConv2d, Block


class LoRAConv2d(nn.Module):
    """
    Low-Rank Adaptation (LoRA) module for 2D Convolutions.
    Freezes base convolutional weights and injects trainable rank decomposition matrices:
        W_eff = W_base + (lora_B @ lora_A) * (lora_alpha / r)
    """
    def __init__(
        self,
        base_conv: nn.Conv2d,
        r: int = 8,
        lora_alpha: float = 16.0,
        lora_dropout: float = 0.0
    ):
        super().__init__()
        self.base_conv = base_conv
        self.r = r
        self.lora_alpha = lora_alpha
        self.scaling = (lora_alpha / r) if r > 0 else 1.0

        # Strictly freeze base convolution weights and biases
        self.base_conv.weight.requires_grad = False
        if self.base_conv.bias is not None:
            self.base_conv.bias.requires_grad = False

        in_channels = base_conv.in_channels
        out_channels = base_conv.out_channels
        kernel_size = base_conv.kernel_size
        stride = base_conv.stride
        padding = base_conv.padding
        dilation = base_conv.dilation
        groups = base_conv.groups

        if r > 0:
            if kernel_size == (1, 1) or kernel_size == 1:
                # 1x1 pointwise conv
                self.lora_A = nn.Conv2d(
                    in_channels, r, kernel_size=1, stride=stride, padding=0, bias=False
                )
                self.lora_B = nn.Conv2d(
                    r, out_channels, kernel_size=1, stride=1, padding=0, bias=False
                )
            else:
                # Spatial conv
                self.lora_A = nn.Conv2d(
                    in_channels, r, kernel_size=kernel_size, stride=stride,
                    padding=padding, dilation=dilation, bias=False
                )
                self.lora_B = nn.Conv2d(
                    r, out_channels, kernel_size=1, stride=1, padding=0, bias=False
                )

            self.dropout = nn.Dropout(lora_dropout) if lora_dropout > 0.0 else nn.Identity()

            # Initialize LoRA matrices: A with Kaiming uniform, B with ZEROS
            nn.init.kaiming_uniform_(self.lora_A.weight, a=math.sqrt(5))
            nn.init.zeros_(self.lora_B.weight)
        else:
            self.lora_A = None
            self.lora_B = None
            self.dropout = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base_out = self.base_conv(x)
        if self.r > 0 and self.lora_A is not None and self.lora_B is not None:
            lora_out = self.lora_B(self.lora_A(self.dropout(x))) * self.scaling
            return base_out + lora_out
        return base_out


def compute_tensor_sha256(state_dict: Dict[str, torch.Tensor]) -> str:
    """
    Computes deterministic SHA-256 over raw byte buffers of model state_dict.
    """
    h = hashlib.sha256()
    for k in sorted(state_dict.keys()):
        h.update(k.encode("utf-8"))
        h.update(state_dict[k].detach().cpu().numpy().tobytes())
    return h.hexdigest()


def inject_lora_into_xception(
    model: Union[XceptionNet, XceptionBackbone],
    r: int = 8,
    lora_alpha: float = 16.0,
    lora_dropout: float = 0.0,
    target_blocks: Optional[List[int]] = None
) -> Tuple[nn.Module, Dict[str, Any]]:
    """
    Freezes all base parameters in XceptionNet and injects LoRA adapters into
    pointwise convolution layers of middle flow blocks (blocks 4 to 11).

    Guarantees:
    1. Base weights are 100% frozen (requires_grad = False).
    2. Trainable parameter count is strictly < 1.5% of total parameters.
    3. Initial forward pass matches frozen model output exactly before training.
    """
    if target_blocks is None:
        # Default: all middle flow blocks (4 to 11)
        target_blocks = list(range(4, 12))

    backbone = model.backbone if hasattr(model, "backbone") else model

    # 1. Freeze entire model
    for p in model.parameters():
        p.requires_grad = False

    injected_modules = []

    # 2. Inject LoRA adapters into target middle flow blocks
    for block_idx in target_blocks:
        block_attr = f"block{block_idx}"
        if not hasattr(backbone, block_attr):
            continue

        block: Block = getattr(backbone, block_attr)
        # Search block.rep for SeparableConv2d layers
        for mod_idx, mod in enumerate(block.rep):
            if isinstance(mod, SeparableConv2d):
                # Wrap pointwise conv
                if not isinstance(mod.pointwise, LoRAConv2d):
                    lora_pt = LoRAConv2d(
                        mod.pointwise, r=r, lora_alpha=lora_alpha, lora_dropout=lora_dropout
                    )
                    mod.pointwise = lora_pt
                    injected_modules.append(f"{block_attr}.rep[{mod_idx}].pointwise")

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    frozen_params = sum(p.numel() for p in model.parameters() if not p.requires_grad)
    trainable_fraction = trainable_params / total_params if total_params > 0 else 0.0

    # Strict constraint assertions
    assert trainable_fraction < 0.015, (
        f"Trainable parameter fraction {trainable_fraction:.4%} exceeds safety threshold 1.5%!"
    )
    assert trainable_params > 0, "No trainable LoRA parameters were injected!"

    stats = {
        "total_parameters": total_params,
        "frozen_parameters": frozen_params,
        "trainable_parameters": trainable_params,
        "trainable_fraction": trainable_fraction,
        "lora_rank": r,
        "lora_alpha": lora_alpha,
        "injected_layers_count": len(injected_modules),
        "injected_modules": injected_modules
    }

    return model, stats


def extract_lora_state_dict(model: nn.Module) -> Dict[str, torch.Tensor]:
    """
    Extracts only trainable LoRA weights (lora_A and lora_B) for compact checkpoint storage.
    """
    lora_dict = {}
    for name, param in model.named_parameters():
        if "lora_A" in name or "lora_B" in name:
            lora_dict[name] = param.data.clone()
    return lora_dict


def load_lora_weights(model: nn.Module, lora_state_dict: Dict[str, torch.Tensor]) -> None:
    """
    Loads saved LoRA weights into an adapter-injected XceptionNet model.
    """
    model_dict = model.state_dict()
    for k, v in lora_state_dict.items():
        if k in model_dict:
            model_dict[k].copy_(v)
        else:
            # Handle potential prefix differences (backbone. vs direct)
            alt_k = f"backbone.{k}" if not k.startswith("backbone.") else k.replace("backbone.", "")
            if alt_k in model_dict:
                model_dict[alt_k].copy_(v)
