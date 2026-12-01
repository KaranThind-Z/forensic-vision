import os
import sys
import time
import json
import random
import hashlib
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any

import cv2
import numpy as np
from PIL import Image
from sklearn.metrics import roc_auc_score

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms

# Add backend to sys.path
backend_dir = Path(__file__).resolve().parents[2]
if str(backend_dir) not in sys.path:
    sys.path.insert(0, str(backend_dir))

from app.models.xception_detector import XceptionNet
from app.training.lora_adapter import (
    inject_lora_into_xception,
    extract_lora_state_dict,
    load_lora_weights
)


class MultiDomainForensicDataset(Dataset):
    """
    Dataset loader for blended StyleGAN synthetic + FF++ / FFHQ Replay samples.
    Loads images directly and extracts center face frames from video clips.
    """
    def __init__(self, entries: List[Dict[str, Any]], is_train: bool = True):
        self.entries = entries
        self.is_train = is_train
        
        if is_train:
            self.transform = transforms.Compose([
                transforms.Resize((299, 299)),
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.ColorJitter(brightness=0.05, contrast=0.05),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
            ])
        else:
            self.transform = transforms.Compose([
                transforms.Resize((299, 299)),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
            ])
            
    def __len__(self) -> int:
        return len(self.entries)
        
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int, str]:
        entry = self.entries[idx]
        file_path = entry["file_path"]
        media_type = entry.get("media_type", "image")
        label = 1 if entry["ground_truth"] == "MANIPULATED" else 0
        domain = entry.get("domain", "unknown")
        
        img = None
        try:
            if media_type == "image":
                img = Image.open(file_path).convert("RGB")
            elif media_type == "video":
                cap = cv2.VideoCapture(file_path)
                total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
                if total_frames > 0:
                    # Sample a middle frame
                    mid_frame = total_frames // 2
                    cap.set(cv2.CAP_PROP_POS_FRAMES, mid_frame)
                    ret, frame = cap.read()
                    if ret and frame is not None:
                        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                        img = Image.fromarray(frame_rgb)
                cap.release()
        except Exception:
            img = None
            
        if img is None:
            # Fallback placeholder tensor if corrupted file
            img = Image.new("RGB", (299, 299), color=(128, 128, 128))
            
        tensor = self.transform(img)
        return tensor, label, domain


def train_lora_model(
    manifest_path: Path,
    base_checkpoint_path: Path,
    output_checkpoint_path: Path,
    log_output_path: Path,
    device: torch.device,
    use_replay_buffer: bool = True,
    batch_size: int = 8,
    epochs: int = 10,
    lr: float = 1e-4,
    weight_decay: float = 0.01,
    lora_r: int = 8,
    lora_alpha: float = 16.0
) -> Dict[str, Any]:
    print("=====================================================================")
    print(f"STARTING LORA TRAINING (Replay Buffer: {use_replay_buffer})")
    print("=====================================================================")
    
    with open(manifest_path, "r", encoding="utf-8") as f:
        manifest = json.load(f)
        
    entries = manifest["entries"]
    if not use_replay_buffer:
        # Filter for ablation: StyleGAN only
        entries = [e for e in entries if not e.get("is_replay_buffer", False)]
        
    train_entries = [e for e in entries if e["split"] == "train"]
    val_entries = [e for e in entries if e["split"] == "val"]
    
    print(f"Dataset summary -> Train: {len(train_entries)}, Val: {len(val_entries)}")
    
    train_ds = MultiDomainForensicDataset(train_entries, is_train=True)
    val_ds = MultiDomainForensicDataset(val_entries, is_train=False)
    
    # Check GPU memory and configure loader
    current_batch_size = batch_size
    oom_count = 0
    max_oom_allowed = 3
    
    while current_batch_size >= 2:
        try:
            train_loader = DataLoader(
                train_ds, batch_size=current_batch_size, shuffle=True,
                num_workers=0, pin_memory=(device.type == "cuda")
            )
            val_loader = DataLoader(
                val_ds, batch_size=current_batch_size, shuffle=False,
                num_workers=0, pin_memory=(device.type == "cuda")
            )
            break
        except Exception as e:
            oom_count += 1
            if oom_count > max_oom_allowed:
                raise RuntimeError("HALT: Exceeded 3 OOM crashes. Cloud GPU recommended.") from e
            current_batch_size //= 2
            print(f"[OOM Warning] Reducing batch size to {current_batch_size}")
            
    # Load base frozen XceptionNet
    model = XceptionNet(num_classes=2)
    assert base_checkpoint_path.exists(), f"Base checkpoint not found at {base_checkpoint_path}"
    state = torch.load(base_checkpoint_path, map_location="cpu", weights_only=True)
    model.load_state_dict(state)
    
    # Inject LoRA adapter
    model, stats = inject_lora_into_xception(model, r=lora_r, lora_alpha=lora_alpha)
    model.to(device)
    
    print(f"LoRA Injection Summary:")
    print(f" - Trainable parameters: {stats['trainable_parameters']:,} ({stats['trainable_fraction']:.4%})")
    print(f" - Frozen parameters: {stats['frozen_parameters']:,}")
    print(f" - Rank r = {lora_r}, Alpha = {lora_alpha}")
    
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=lr,
        weight_decay=weight_decay
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    criterion = nn.CrossEntropyLoss()
    
    scaler = torch.cuda.amp.GradScaler() if device.type == "cuda" else None
    
    training_log = {
        "config": {
            "use_replay_buffer": use_replay_buffer,
            "lora_rank": lora_r,
            "lora_alpha": lora_alpha,
            "batch_size": current_batch_size,
            "epochs": epochs,
            "learning_rate": lr,
            "weight_decay": weight_decay,
            "device": str(device)
        },
        "stats": stats,
        "history": [],
        "evaluations": []
    }
    
    best_val_auc = 0.0
    best_lora_weights = None
    patience = 3
    patience_counter = 0
    step_count = 0
    peak_vram_gb = 0.0
    
    start_time = time.time()
    
    for epoch in range(1, epochs + 1):
        model.train()
        epoch_loss = 0.0
        batches_in_epoch = 0
        
        print(f"\n--- Epoch {epoch}/{epochs} ---")
        for batch_idx, (images, labels, domains) in enumerate(train_loader):
            images = images.to(device)
            labels = labels.to(device)
            
            optimizer.zero_grad()
            
            try:
                if scaler is not None and device.type == "cuda":
                    with torch.cuda.amp.autocast():
                        outputs = model(images)
                        loss = criterion(outputs, labels)
                    scaler.scale(loss).backward()
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    outputs = model(images)
                    loss = criterion(outputs, labels)
                    loss.backward()
                    optimizer.step()
            except torch.cuda.OutOfMemoryError as oom_e:
                oom_count += 1
                torch.cuda.empty_cache()
                print(f"[CUDA OOM in batch {batch_idx}] count={oom_count}")
                if oom_count > max_oom_allowed:
                    raise RuntimeError("HALT: Exceeded 3 CUDA OOM crashes. Recommend Cloud GPU (RunPod RTX 4090).") from oom_e
                continue
                
            epoch_loss += loss.item()
            batches_in_epoch += 1
            step_count += 1
            
            if device.type == "cuda":
                current_vram = torch.cuda.max_memory_allocated() / (1024 ** 3)
                if current_vram > peak_vram_gb:
                    peak_vram_gb = current_vram
                torch.cuda.empty_cache()
                
            if batch_idx % 100 == 0:
                vram_str = f" | Peak VRAM: {peak_vram_gb:.2f} GB" if device.type == "cuda" else ""
                print(f"  Step {step_count} (Batch {batch_idx}/{len(train_loader)}): Loss = {loss.item():.4f}{vram_str}")
                
            # Intermediate evaluation every 500 steps
            if step_count % 500 == 0:
                val_auc, val_loss = evaluate_validation(model, val_loader, device, criterion)
                print(f"  --> Step {step_count} Validation: Loss = {val_loss:.4f}, AUC = {val_auc:.4f}")
                training_log["evaluations"].append({
                    "step": step_count,
                    "epoch": epoch,
                    "val_loss": val_loss,
                    "val_auc": val_auc
                })
                
                if val_auc > best_val_auc:
                    best_val_auc = val_auc
                    best_lora_weights = extract_lora_state_dict(model)
                    patience_counter = 0
                else:
                    patience_counter += 1
                    
        scheduler.step()
        avg_train_loss = epoch_loss / max(1, batches_in_epoch)
        
        # End of epoch validation
        val_auc, val_loss = evaluate_validation(model, val_loader, device, criterion)
        print(f"Epoch {epoch} Result: Train Loss = {avg_train_loss:.4f}, Val Loss = {val_loss:.4f}, Val AUC = {val_auc:.4f} (Best: {best_val_auc:.4f})")
        
        training_log["history"].append({
            "epoch": epoch,
            "train_loss": avg_train_loss,
            "val_loss": val_loss,
            "val_auc": val_auc,
            "lr": scheduler.get_last_lr()[0]
        })
        
        if val_auc > best_val_auc:
            best_val_auc = val_auc
            best_lora_weights = extract_lora_state_dict(model)
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print(f"Early stopping triggered after {patience} evaluations without improvement.")
                break
                
    elapsed_time = time.time() - start_time
    print(f"\nTraining completed in {elapsed_time:.1f}s. Best Val AUC = {best_val_auc:.4f}")
    
    # Save checkpoint
    output_checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    if best_lora_weights is None:
        best_lora_weights = extract_lora_state_dict(model)
        
    torch.save(best_lora_weights, output_checkpoint_path)
    print(f"[OK] Saved best LoRA weights to {output_checkpoint_path}")
    
    training_log["summary"] = {
        "best_val_auc": best_val_auc,
        "peak_vram_gb": peak_vram_gb,
        "elapsed_seconds": elapsed_time,
        "epochs_completed": epoch,
        "saved_checkpoint": str(output_checkpoint_path.resolve())
    }
    
    with open(log_output_path, "w", encoding="utf-8") as f:
        json.dump(training_log, f, indent=2)
    print(f"[OK] Saved training log to {log_output_path}")
    
    return training_log


def evaluate_validation(
    model: nn.Module,
    val_loader: DataLoader,
    device: torch.device,
    criterion: nn.Module
) -> Tuple[float, float]:
    model.eval()
    total_loss = 0.0
    all_targets = []
    all_scores = []
    
    with torch.no_grad():
        for images, labels, _ in val_loader:
            images = images.to(device)
            labels = labels.to(device)
            outputs = model(images)
            loss = criterion(outputs, labels)
            total_loss += loss.item()
            
            probs = torch.softmax(outputs, dim=1)[:, 1].cpu().numpy()
            all_scores.extend(probs)
            all_targets.extend(labels.cpu().numpy())
            
    val_loss = total_loss / max(1, len(val_loader))
    all_targets = np.array(all_targets)
    all_scores = np.array(all_scores)
    
    if len(np.unique(all_targets)) < 2:
        val_auc = 0.5
    else:
        val_auc = float(roc_auc_score(all_targets, all_scores))
        
    model.train()
    return val_auc, val_loss


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using compute device: {device} ({torch.cuda.get_device_name(0) if device.type == 'cuda' else 'CPU'})")
    
    manifest_path = backend_dir / "evaluation" / "manifests" / "phase_30_training_manifest.json"
    base_checkpoint = backend_dir.parent / "models" / "forensic" / "xception_ffpp_c23.pth"
    
    # 1. Main Training Run: LoRA with Replay Buffer (50% StyleGAN + 50% FF++/FFHQ)
    out_checkpoint = backend_dir.parent / "models" / "forensic" / "xception_lora_stylegan.pth"
    log_path = backend_dir / "evaluation" / "results" / "phase_30_training_log.json"
    
    # Save a top-level copy as requested
    top_log_path = backend_dir / "phase_30_training_log.json"
    
    log_data = train_lora_model(
        manifest_path=manifest_path,
        base_checkpoint_path=base_checkpoint,
        output_checkpoint_path=out_checkpoint,
        log_output_path=log_path,
        device=device,
        use_replay_buffer=True,
        batch_size=8,
        epochs=10,
        lr=1e-4,
        weight_decay=0.01,
        lora_r=8,
        lora_alpha=16.0
    )
    
    with open(top_log_path, "w", encoding="utf-8") as f:
        json.dump(log_data, f, indent=2)
        
    print("\n=====================================================================")
    print("PRIORITY 2: LORA TRAINING COMPLETE")
    print(f"Checkpoint: {out_checkpoint}")
    print(f"Best Validation AUC: {log_data['summary']['best_val_auc']:.4f}")
    print("=====================================================================")

if __name__ == "__main__":
    main()
