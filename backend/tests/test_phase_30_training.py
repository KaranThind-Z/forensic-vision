import pytest
import torch
import torch.nn as nn
from pathlib import Path

from app.models.xception_detector import XceptionNet
from app.training.lora_adapter import inject_lora_into_xception, extract_lora_state_dict


def test_lora_training_step_reduces_loss():
    """Verify that backprop through LoRA parameters strictly reduces loss on synthetic batch."""
    torch.manual_seed(42)
    model = XceptionNet(num_classes=2)
    model, stats = inject_lora_into_xception(model, r=8, lora_alpha=16.0)
    model.train()
    
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-3)
    criterion = nn.CrossEntropyLoss()
    
    # Fixed batch of data
    x = torch.randn(4, 3, 299, 299)
    y = torch.tensor([0, 1, 0, 1], dtype=torch.long)
    
    initial_loss = None
    final_loss = None
    
    # Train for 5 gradient steps on fixed batch
    for step in range(5):
        optimizer.zero_grad()
        out = model(x)
        loss = criterion(out, y)
        if step == 0:
            initial_loss = loss.item()
        loss.backward()
        optimizer.step()
        final_loss = loss.item()
        
    assert final_loss < initial_loss, f"Loss did not decrease: initial={initial_loss}, final={final_loss}"
    assert initial_loss - final_loss > 0.1, "Loss decrease was insignificant"


def test_lora_checkpoint_saving_and_weight_extraction():
    """Ensure extract_lora_state_dict only captures LoRA weights without touching base parameters."""
    model = XceptionNet(num_classes=2)
    model, _ = inject_lora_into_xception(model, r=8, lora_alpha=16.0)
    
    lora_sd = extract_lora_state_dict(model)
    assert len(lora_sd) > 0
    for k in lora_sd.keys():
        assert "lora_A" in k or "lora_B" in k
        assert "base_conv" not in k
