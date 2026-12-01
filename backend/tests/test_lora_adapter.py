import math
import hashlib
from pathlib import Path
import pytest
import torch
import torch.nn as nn

from app.models.xception_detector import XceptionNet, XceptionBackbone
from app.training.lora_adapter import (
    LoRAConv2d,
    inject_lora_into_xception,
    extract_lora_state_dict,
    load_lora_weights,
    compute_tensor_sha256
)


@pytest.fixture
def base_xception():
    model = XceptionNet(num_classes=2)
    checkpoint_path = Path(__file__).resolve().parents[2] / "models" / "forensic" / "xception_ffpp_c23.pth"
    if checkpoint_path.exists():
        state = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        model.load_state_dict(state)
    model.eval()
    return model


def test_lora_conv2d_initial_zero_output():
    """LoRA B is initialized to zeros, so output before training is identical to base conv."""
    conv = nn.Conv2d(64, 128, kernel_size=1, bias=True)
    lora_conv = LoRAConv2d(conv, r=8, lora_alpha=16.0)
    
    x = torch.randn(2, 64, 16, 16)
    out_base = conv(x)
    out_lora = lora_conv(x)
    
    # Assert exact numerical match within floating point precision
    assert torch.allclose(out_base, out_lora, atol=1e-6)
    assert lora_conv.base_conv.weight.requires_grad is False
    assert lora_conv.lora_A.weight.requires_grad is True
    assert lora_conv.lora_B.weight.requires_grad is True


def test_lora_injection_trainable_fraction_and_frozen_base(base_xception):
    """Trainable parameters must be strictly < 1.5% of total, and base weights frozen."""
    # Capture base parameters state before injection
    base_state = {k: v.clone() for k, v in base_xception.state_dict().items()}
    base_sha_before = compute_tensor_sha256(base_state)
    
    # Inject LoRA adapters into middle flow blocks (4-11)
    model_lora, stats = inject_lora_into_xception(base_xception, r=8, lora_alpha=16.0)
    
    assert stats["trainable_fraction"] < 0.015, f"Trainable fraction {stats['trainable_fraction']:.4%} >= 1.5%"
    assert stats["trainable_parameters"] > 0
    assert stats["injected_layers_count"] == 24  # 8 blocks * 3 separable conv pointwise layers
    
    # Check that every base parameter has requires_grad = False
    for name, param in model_lora.named_parameters():
        if "lora_A" in name or "lora_B" in name:
            assert param.requires_grad is True, f"LoRA param {name} should be trainable"
        else:
            assert param.requires_grad is False, f"Base param {name} MUST be frozen"
            
    # Check that base weights SHA-256 remains intact
    # Note: wrapping in LoRAConv2d adds .base_conv. into key path, so we normalize keys for byte-level comparison
    current_state = {}
    for k, v in model_lora.state_dict().items():
        if "lora_A" not in k and "lora_B" not in k:
            norm_k = k.replace(".base_conv.", ".")
            current_state[norm_k] = v
    base_sha_after = compute_tensor_sha256(current_state)
    assert base_sha_before == base_sha_after, "Base model weights were corrupted during LoRA injection!"
    
    # Also directly verify tensor equality for every single base parameter
    for k, v in base_state.items():
        assert torch.equal(v, current_state[k]), f"Base parameter {k} changed during injection!"


def test_lora_forward_equivalence_before_training(base_xception):
    """Forward pass on XceptionNet with LoRA before training gives identical output to frozen model."""
    x = torch.randn(2, 3, 299, 299)
    
    with torch.no_grad():
        out_base = base_xception(x)
        
    model_lora, _ = inject_lora_into_xception(base_xception, r=8, lora_alpha=16.0)
    
    with torch.no_grad():
        out_lora = model_lora(x)
        
    # The outputs must match with high precision
    assert torch.allclose(out_base, out_lora, atol=1e-5), "LoRA injected model produced divergent output before training!"


def test_lora_backward_gradients_only_on_lora_parameters(base_xception):
    """Backprop updates only LoRA matrices while base convolutional kernels receive no gradients."""
    model_lora, _ = inject_lora_into_xception(base_xception, r=8, lora_alpha=16.0)
    model_lora.train()
    
    x = torch.randn(2, 3, 299, 299)
    target = torch.tensor([0, 1], dtype=torch.long)
    
    out = model_lora(x)
    loss = nn.CrossEntropyLoss()(out, target)
    loss.backward()
    
    for name, param in model_lora.named_parameters():
        if "lora_A" in name or "lora_B" in name:
            assert param.grad is not None, f"LoRA parameter {name} should have grad"
        else:
            assert param.grad is None, f"Base parameter {name} must NOT have grad"


def test_extract_and_reload_lora_state_dict(base_xception):
    """Saved LoRA state dict can be extracted and loaded into fresh model."""
    model_lora, _ = inject_lora_into_xception(base_xception, r=8, lora_alpha=16.0)
    
    # Simulate a weight change in LoRA
    with torch.no_grad():
        for p in model_lora.parameters():
            if p.requires_grad:
                p.add_(torch.randn_like(p) * 0.01)
                
    lora_sd = extract_lora_state_dict(model_lora)
    assert len(lora_sd) == 48  # 24 layers * 2 (A and B)
    
    # Create fresh model and inject
    fresh_model = XceptionNet(num_classes=2)
    fresh_lora, _ = inject_lora_into_xception(fresh_model, r=8, lora_alpha=16.0)
    load_lora_weights(fresh_lora, lora_sd)
    
    # Assert weights match
    for k, v in lora_sd.items():
        assert torch.allclose(fresh_lora.state_dict()[k], v)
