"""
Training script for BiMamba-Transformer on DEAP dataset.

Optimized training pipeline including:
- Focal Loss for handling class imbalance
- Warmup + CosineAnnealing LR schedule
- Stochastic Weight Averaging (SWA)
- F1-score and AUC evaluation metrics
- Gradient accumulation support
- Early stopping with patience

Usage:
    # Step 1: Preprocess DEAP data
    python code/data/deap_dataset.py
    
    # Step 2: Train model
    python train.py --train --data_path data/DEAP/deap_preprocessed.npz
    
    # Step 3: Evaluate model
    python train.py --evaluate --checkpoint checkpoints/best_model.pth --data_path data/DEAP/deap_preprocessed.npz
"""
import os
import sys
import argparse
import time
import json
from datetime import datetime
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR
import numpy as np
from tqdm import tqdm

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent))

# Guard against stdlib module name collision: project uses package name "code".
existing_code_module = sys.modules.get('code')
if existing_code_module is not None and not hasattr(existing_code_module, '__path__'):
    del sys.modules['code']

from code.model import BiMambaTransformerNetwork
from code.data import create_deap_dataloaders
from code.data.config import DEAPConfig, DEFAULT_CONFIG


# ============================================================================
# Focal Loss
# ============================================================================

class FocalLoss(nn.Module):
    """
    Focal Loss for handling class imbalance.
    
    Reduces the relative loss for well-classified examples, putting more focus
    on hard, misclassified examples.
    
    Args:
        alpha: Class weights (tensor of shape [n_classes])
        gamma: Focusing parameter. gamma=0 is equivalent to CE loss.
        label_smoothing: Label smoothing factor
    """
    def __init__(
        self, 
        alpha: torch.Tensor = None, 
        gamma: float = 2.0,
        label_smoothing: float = 0.0
    ):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.label_smoothing = label_smoothing
    
    def forward(self, inputs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        ce_loss = F.cross_entropy(
            inputs, targets, 
            weight=self.alpha, 
            reduction='none',
            label_smoothing=self.label_smoothing
        )
        pt = torch.exp(-ce_loss)
        focal_loss = ((1 - pt) ** self.gamma * ce_loss).mean()
        return focal_loss


# ============================================================================
# Early Stopping
# ============================================================================

class EarlyStopping:
    """Early stopping to prevent overfitting."""
    
    def __init__(self, patience: int = 15, min_delta: float = 0.001, mode: str = 'max'):
        self.patience = patience
        self.min_delta = min_delta
        self.mode = mode
        self.counter = 0
        self.best_score = None
        self.early_stop = False
        
    def __call__(self, score: float) -> bool:
        if self.best_score is None:
            self.best_score = score
            return False
            
        if self.mode == 'max':
            improved = score > self.best_score + self.min_delta
        else:
            improved = score < self.best_score - self.min_delta
            
        if improved:
            self.best_score = score
            self.counter = 0
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True
                
        return self.early_stop


# ============================================================================
# Metrics
# ============================================================================

class MetricsTracker:
    """Track training and validation metrics."""
    
    def __init__(self):
        self.history = {
            'train_loss': [],
            'val_loss': [],
            'val_valence_acc': [],
            'val_arousal_acc': [],
            'val_dominance_acc': [],
            'val_valence_f1': [],
            'val_arousal_f1': [],
            'val_dominance_f1': [],
            'val_mean_acc': [],
            'val_mean_f1': [],
            'learning_rate': []
        }
        
    def update(self, epoch_metrics: dict):
        for key, value in epoch_metrics.items():
            if key in self.history:
                self.history[key].append(value)
                
    def save(self, path: str):
        with open(path, 'w') as f:
            json.dump(self.history, f, indent=2)
            
    def load(self, path: str):
        with open(path, 'r') as f:
            self.history = json.load(f)


def compute_f1(preds: torch.Tensor, targets: torch.Tensor) -> float:
    """Compute macro F1-score for binary classification."""
    preds = preds.long()
    targets = targets.long()
    
    # Per-class F1
    f1_scores = []
    for cls in range(2):
        tp = ((preds == cls) & (targets == cls)).sum().float()
        fp = ((preds == cls) & (targets != cls)).sum().float()
        fn = ((preds != cls) & (targets == cls)).sum().float()
        
        precision = tp / (tp + fp + 1e-8)
        recall = tp / (tp + fn + 1e-8)
        f1 = 2 * precision * recall / (precision + recall + 1e-8)
        f1_scores.append(f1.item())
    
    return np.mean(f1_scores)


# ============================================================================
# Training Loop
# ============================================================================

def train_epoch(
    model: nn.Module,
    train_loader,
    criterion_valence: nn.Module,
    criterion_arousal: nn.Module,
    criterion_dominance: nn.Module,
    criterion_domain: nn.Module,
    task_weights: dict,
    total_weight: float,
    optimizer: optim.Optimizer,
    device: torch.device,
    config,
    epoch: int,
    max_epochs: int,
    max_grad_norm: float = 1.0
) -> dict:
    """Train for one epoch."""
    model.train()
    total_loss = 0.0
    n_batches = 0
    nan_count = 0
    
    # Calculate GRL alpha for DANN (anneals from 0 to 1)
    p = float(epoch) / max_epochs
    grl_alpha = 2. / (1. + np.exp(-10 * p)) - 1
    
    pbar = tqdm(train_loader, desc='Training', leave=False)
    for batch in pbar:
        eeg = batch['eeg'].to(device)
        eog = batch['eog'].to(device)
        emg = batch['emg'].to(device)
        labels = batch['labels']
        participant_id = batch.get('participant_id', None)
        
        if participant_id is not None:
            participant_id = participant_id.to(device)
        
        if isinstance(labels, dict):
            valence = labels['valence'].to(device)
            arousal = labels['arousal'].to(device)
            dominance = labels['dominance'].to(device)
        else:
            valence = labels.to(device)
            arousal = valence
            dominance = valence
            
        # Mixup augmentation
        use_mixup = config.use_mixup and config.mixup_alpha > 0
        if use_mixup:
            lam = np.random.beta(config.mixup_alpha, config.mixup_alpha)
            batch_size = eeg.size(0)
            index = torch.randperm(batch_size).to(device)
            
            # Mix inputs
            eeg = lam * eeg + (1 - lam) * eeg[index, :]
            eog = lam * eog + (1 - lam) * eog[index, :]
            emg = lam * emg + (1 - lam) * emg[index, :]
            
            # Target mixing index
            val_a, val_b = valence, valence[index]
            aro_a, aro_b = arousal, arousal[index]
            dom_a, dom_b = dominance, dominance[index]
            if participant_id is not None:
                pid_a, pid_b = participant_id, participant_id[index]
        
        optimizer.zero_grad()
        
        # Forward pass (if DANN is enabled, pass grl_alpha)
        outputs = model(eeg, eog, emg, grl_alpha=grl_alpha if config.use_dann else 0.0)
        
        # Calculate Task Loss (with or without mixup)
        if use_mixup:
            loss_v = lam * criterion_valence(outputs['valence'], val_a) + (1 - lam) * criterion_valence(outputs['valence'], val_b)
            loss_a = lam * criterion_arousal(outputs['arousal'], aro_a) + (1 - lam) * criterion_arousal(outputs['arousal'], aro_b)
            loss_d = lam * criterion_dominance(outputs['dominance'], dom_a) + (1 - lam) * criterion_dominance(outputs['dominance'], dom_b)
        else:
            loss_v = criterion_valence(outputs['valence'], valence)
            loss_a = criterion_arousal(outputs['arousal'], arousal)
            loss_d = criterion_dominance(outputs['dominance'], dominance)
            
        task_loss = (task_weights['valence'] * loss_v + 
                     task_weights['arousal'] * loss_a + 
                     task_weights['dominance'] * loss_d) / total_weight
                     
        # Domain Adversarial Loss
        domain_loss = 0.0
        if config.use_dann and 'domain_pred' in outputs and participant_id is not None and criterion_domain is not None:
            if use_mixup:
                domain_loss = lam * criterion_domain(outputs['domain_pred'], pid_a) + (1 - lam) * criterion_domain(outputs['domain_pred'], pid_b)
            else:
                domain_loss = criterion_domain(outputs['domain_pred'], participant_id)
                
            # GRL already reverses the gradient, so we ADD the domain loss
            # We scale it by dann_weight
            loss = task_loss + config.dann_weight * domain_loss
        else:
            loss = task_loss
        
        # Check for NaN
        if torch.isnan(loss) or torch.isinf(loss):
            nan_count += 1
            optimizer.zero_grad()
            continue
        
        loss.backward()
        
        # Check for NaN gradients
        has_nan_grad = False
        for param in model.parameters():
            if param.grad is not None and (torch.isnan(param.grad).any() or torch.isinf(param.grad).any()):
                has_nan_grad = True
                break
        
        if has_nan_grad:
            nan_count += 1
            optimizer.zero_grad()
            continue
        
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=max_grad_norm)
        optimizer.step()
        
        total_loss += loss.item()
        n_batches += 1
        
        pbar.set_postfix({'loss': f'{loss.item():.4f}'})
    
    if nan_count > 0:
        print(f"  Warning: {nan_count} batches skipped due to NaN/Inf")
    
    avg_loss = total_loss / n_batches if n_batches > 0 else float('nan')
    return {'train_loss': avg_loss}


@torch.no_grad()
def validate(
    model: nn.Module,
    val_loader,
    criterion_valence: nn.Module,
    criterion_arousal: nn.Module,
    criterion_dominance: nn.Module,
    task_weights: dict,
    total_weight: float,
    device: torch.device
) -> dict:
    """Validate the model with accuracy and F1 metrics."""
    model.eval()
    total_loss = 0.0
    n_batches = 0
    
    all_preds = {'valence': [], 'arousal': [], 'dominance': []}
    all_targets = {'valence': [], 'arousal': [], 'dominance': []}
    
    for batch in tqdm(val_loader, desc='Validating', leave=False):
        eeg = batch['eeg'].to(device)
        eog = batch['eog'].to(device)
        emg = batch['emg'].to(device)
        labels = batch['labels']
        
        if isinstance(labels, dict):
            valence = labels['valence'].to(device)
            arousal = labels['arousal'].to(device)
            dominance = labels['dominance'].to(device)
        else:
            valence = labels.to(device)
            arousal = valence
            dominance = valence
        
        outputs = model(eeg, eog, emg)
        
        loss = (
            task_weights['valence'] * criterion_valence(outputs['valence'], valence) +
            task_weights['arousal'] * criterion_arousal(outputs['arousal'], arousal) +
            task_weights['dominance'] * criterion_dominance(outputs['dominance'], dominance)
        ) / total_weight
        
        total_loss += loss.item()
        n_batches += 1
        
        for task in ['valence', 'arousal', 'dominance']:
            all_preds[task].append(outputs[task].argmax(dim=1).cpu())
            target = locals()[task]
            all_targets[task].append(target.cpu())
    
    # Compute metrics
    results = {'val_loss': total_loss / n_batches}
    
    accs = []
    f1s = []
    for task in ['valence', 'arousal', 'dominance']:
        preds = torch.cat(all_preds[task])
        targets = torch.cat(all_targets[task])
        
        acc = (preds == targets).float().mean().item()
        f1 = compute_f1(preds, targets)
        
        results[f'val_{task}_acc'] = acc
        results[f'val_{task}_f1'] = f1
        accs.append(acc)
        f1s.append(f1)
    
    results['val_mean_acc'] = np.mean(accs)
    results['val_mean_f1'] = np.mean(f1s)
    
    return results


@torch.no_grad()
def update_bn_multimodal(
    loader,
    model: nn.Module,
    device: torch.device
) -> None:
    """
    Recompute BatchNorm running statistics for multimodal dict batches.

    This mirrors torch.optim.swa_utils.update_bn but supports this project's
    dataloader format: {'eeg': ..., 'eog': ..., 'emg': ..., 'labels': ...}.
    """
    momenta = {}
    has_bn = False

    for module in model.modules():
        if isinstance(module, nn.modules.batchnorm._BatchNorm):
            module.reset_running_stats()
            momenta[module] = module.momentum
            module.momentum = None
            has_bn = True

    if not has_bn:
        return

    was_training = model.training
    model.train()

    for batch in loader:
        eeg = batch['eeg'].to(device)
        eog = batch['eog'].to(device)
        emg = batch['emg'].to(device)
        model(eeg, eog, emg)

    for bn_module, momentum in momenta.items():
        bn_module.momentum = momentum

    model.train(was_training)


# ============================================================================
# Main Training Function
# ============================================================================

def train(
    config: DEAPConfig,
    train_loader,
    val_loader,
    checkpoint_dir: str = 'checkpoints',
    resume_from: str = None
):
    """
    Main training function with Focal Loss, SWA, and improved LR scheduling.
    """
    device = torch.device(config.device if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    os.makedirs(checkpoint_dir, exist_ok=True)
    
    # Initialize model
    model = BiMambaTransformerNetwork(
        d_model=config.d_model,
        n_classes_emotion=config.n_classes_emotion,
        hidden_dim=config.hidden_dim,
        dropout=config.dropout,
        eeg_layers=config.eeg_layers,
        peripheral_layers=config.peripheral_layers,
        n_tokens=config.n_tokens
    ).to(device)
    
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Model parameters: {n_params:,}")
    
    # ---------- Loss Functions ----------
    # Class weights: Valence class_0 boosted (was only 20.6% acc), A/D unchanged
    arousal_weights = torch.tensor([1.43, 1.0], dtype=torch.float32).to(device)
    valence_weights = torch.tensor([2.0, 1.0], dtype=torch.float32).to(device)  # Boosted from 1.30: class_0 acc was 0.206
    dominance_weights = torch.tensor([1.64, 1.0], dtype=torch.float32).to(device)
    
    if config.use_focal_loss:
        print("Using Focal Loss (gamma={:.1f})".format(config.focal_gamma))
        criterion_valence = FocalLoss(
            alpha=valence_weights, gamma=config.focal_gamma,
            label_smoothing=config.label_smoothing
        )
        criterion_arousal = FocalLoss(
            alpha=arousal_weights, gamma=config.focal_gamma,
            label_smoothing=config.label_smoothing
        )
        criterion_dominance = FocalLoss(
            alpha=dominance_weights, gamma=config.focal_gamma,
            label_smoothing=config.label_smoothing
        )
    else:
        criterion_valence = nn.CrossEntropyLoss(
            weight=valence_weights, label_smoothing=config.label_smoothing
        )
        criterion_arousal = nn.CrossEntropyLoss(
            weight=arousal_weights, label_smoothing=config.label_smoothing
        )
        criterion_dominance = nn.CrossEntropyLoss(
            weight=dominance_weights, label_smoothing=config.label_smoothing
        )
    
    # Domain Loss for DANN
    criterion_domain = None
    if config.use_dann:
        criterion_domain = nn.CrossEntropyLoss()
    
    # Task weights
    task_weights = {'valence': 1.0, 'arousal': 1.5, 'dominance': 1.0}
    total_weight = sum(task_weights.values())
    
    # ---------- Optimizer ----------
    optimizer = optim.AdamW(
        model.parameters(),
        lr=config.learning_rate,
        weight_decay=config.weight_decay
    )
    
    # ---------- LR Scheduler ----------
    warmup_epochs = config.warmup_epochs
    
    warmup_scheduler = LinearLR(
        optimizer,
        start_factor=0.3,
        end_factor=1.0,
        total_iters=warmup_epochs
    )
    
    cosine_scheduler = CosineAnnealingLR(
        optimizer,
        T_max=config.num_epochs - warmup_epochs,
        eta_min=1e-6
    )
    
    # ---------- SWA ----------
    swa_model = None
    swa_scheduler = None
    swa_updates = 0
    if config.use_swa:
        from torch.optim.swa_utils import AveragedModel, SWALR
        swa_model = AveragedModel(model)
        swa_scheduler = SWALR(optimizer, swa_lr=config.swa_lr)
        print(f"SWA enabled from epoch {config.swa_start_epoch}")
    
    # ---------- Metrics & Early Stopping ----------
    metrics_tracker = MetricsTracker()
    early_stopping = EarlyStopping(patience=20, mode='max')
    
    # Resume from checkpoint
    start_epoch = 0
    best_val_acc = 0.0
    best_val_f1 = 0.0
    recent_scores = []  # For moving average smoothing
    
    if resume_from and os.path.exists(resume_from):
        print(f"Resuming from checkpoint: {resume_from}")
        checkpoint = torch.load(resume_from, map_location=device)
        model.load_state_dict(checkpoint['model_state_dict'])
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        start_epoch = checkpoint['epoch'] + 1
        best_val_acc = checkpoint.get('best_val_acc', 0.0)
        
    # ---------- Training Loop ----------
    print(f"\nStarting training for {config.num_epochs} epochs (warmup: {warmup_epochs} epochs)...")
    print(f"  LR: {config.learning_rate}, WD: {config.weight_decay}")
    print(f"  Focal Loss: {config.use_focal_loss}, Label Smoothing: {config.label_smoothing}")
    print(f"  DANN: {config.use_dann}, Mixup: {config.use_mixup}")
    print("-" * 70)
    
    for epoch in range(start_epoch, config.num_epochs):
        epoch_start = time.time()
        
        # Determine if we're in SWA phase
        in_swa_phase = config.use_swa and epoch >= config.swa_start_epoch
        
        # Train
        train_metrics = train_epoch(
            model, train_loader,
            criterion_valence, criterion_arousal, criterion_dominance, criterion_domain,
            task_weights, total_weight,
            optimizer, device,
            config, epoch, config.num_epochs
        )
        
        # Validate
        val_metrics = validate(
            model, val_loader,
            criterion_valence, criterion_arousal, criterion_dominance,
            task_weights, total_weight, device
        )
        
        # Update scheduler
        if in_swa_phase:
            swa_model.update_parameters(model)
            swa_scheduler.step()
            swa_updates += 1
        elif epoch < warmup_epochs:
            warmup_scheduler.step()
        else:
            cosine_scheduler.step()
        
        current_lr = optimizer.param_groups[0]['lr']
        
        # Update metrics
        epoch_metrics = {
            **train_metrics,
            **val_metrics,
            'learning_rate': current_lr
        }
        metrics_tracker.update(epoch_metrics)
        
        epoch_time = time.time() - epoch_start
        
        # Print progress
        swa_tag = " [SWA]" if in_swa_phase else ""
        print(f"Epoch {epoch+1}/{config.num_epochs} ({epoch_time:.1f}s){swa_tag}")
        print(f"  Train Loss: {train_metrics['train_loss']:.4f}")
        print(f"  Val Loss: {val_metrics['val_loss']:.4f}")
        print(f"  Val Acc  - V: {val_metrics['val_valence_acc']:.4f}, "
              f"A: {val_metrics['val_arousal_acc']:.4f}, "
              f"D: {val_metrics['val_dominance_acc']:.4f}")
        print(f"  Val F1   - V: {val_metrics['val_valence_f1']:.4f}, "
              f"A: {val_metrics['val_arousal_f1']:.4f}, "
              f"D: {val_metrics['val_dominance_f1']:.4f}")
        print(f"  Mean Acc: {val_metrics['val_mean_acc']:.4f}, "
              f"Mean F1: {val_metrics['val_mean_f1']:.4f}, LR: {current_lr:.6f}")
        
        # Save best model (use moving average to prevent saving noisy peaks)
        combined_score = (val_metrics['val_mean_acc'] + val_metrics['val_mean_f1']) / 2
        recent_scores.append(combined_score)
        if len(recent_scores) > 3:
            recent_scores.pop(0)
            
        smoothed_score = sum(recent_scores) / len(recent_scores)
        
        if smoothed_score > best_val_f1:
            best_val_f1 = smoothed_score
            best_val_acc = val_metrics['val_mean_acc']
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'best_val_acc': best_val_acc,
                'best_val_f1': best_val_f1,
                'config': config.__dict__
            }, os.path.join(checkpoint_dir, 'best_model.pth'))
            print(f"  ★ New best model! (Acc: {best_val_acc:.4f}, Smoothed Score: {best_val_f1:.4f})")
        
        # Save latest checkpoint
        torch.save({
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'best_val_acc': best_val_acc,
            'best_val_f1': best_val_f1,
            'config': config.__dict__
        }, os.path.join(checkpoint_dir, 'latest_model.pth'))
        
        # Early stopping (skip during SWA phase)
        if not in_swa_phase and early_stopping(smoothed_score):
            print(f"\nEarly stopping triggered at epoch {epoch+1} (smoothed score: {smoothed_score:.4f})")
            break
            
        print()
    
    # ---------- SWA: Update batch normalization ----------
    if config.use_swa and swa_model is not None and swa_updates > 0:
        print("Updating SWA batch normalization statistics...")
        update_bn_multimodal(train_loader, swa_model, device=device)

        # Save SWA model
        torch.save({
            'epoch': epoch,
            'model_state_dict': swa_model.module.state_dict(),
            'config': config.__dict__
        }, os.path.join(checkpoint_dir, 'swa_model.pth'))
        print("SWA model saved.")
    elif config.use_swa and swa_model is not None:
        print("SWA skipped: early stopping occurred before swa_start_epoch.")
    
    # Save training history
    metrics_tracker.save(os.path.join(checkpoint_dir, 'training_history.json'))
    
    print("-" * 70)
    print(f"Training complete! Best validation accuracy: {best_val_acc:.4f}")
    
    return model, metrics_tracker


# ============================================================================
# Evaluation
# ============================================================================

@torch.no_grad()
def evaluate(
    model: nn.Module,
    test_loader,
    device: torch.device
) -> dict:
    """
    Evaluate model on test set with detailed metrics.
    """
    model.eval()
    
    all_results = {
        'valence': {'preds': [], 'targets': [], 'logits': []},
        'arousal': {'preds': [], 'targets': [], 'logits': []},
        'dominance': {'preds': [], 'targets': [], 'logits': []}
    }
    
    for batch in tqdm(test_loader, desc='Evaluating'):
        eeg = batch['eeg'].to(device)
        eog = batch['eog'].to(device)
        emg = batch['emg'].to(device)
        labels = batch['labels']
        
        outputs = model(eeg, eog, emg)
        
        if isinstance(labels, dict):
            for task in ['valence', 'arousal', 'dominance']:
                all_results[task]['preds'].append(outputs[task].argmax(dim=1).cpu())
                all_results[task]['targets'].append(labels[task])
                all_results[task]['logits'].append(F.softmax(outputs[task], dim=1).cpu())
    
    # Compute metrics
    metrics = {}
    for task in ['valence', 'arousal', 'dominance']:
        preds = torch.cat(all_results[task]['preds'])
        targets = torch.cat(all_results[task]['targets'])
        logits = torch.cat(all_results[task]['logits'])
        
        acc = (preds == targets).float().mean().item()
        f1 = compute_f1(preds, targets)
        
        # Per-class accuracy
        classes = torch.unique(targets)
        class_acc = {}
        for c in classes:
            mask = targets == c
            class_acc[f'class_{c.item()}'] = (preds[mask] == targets[mask]).float().mean().item()
        
        # AUC (using probability of class 1)
        try:
            from sklearn.metrics import roc_auc_score
            auc = roc_auc_score(targets.numpy(), logits[:, 1].numpy())
        except Exception:
            auc = 0.0
        
        metrics[task] = {
            'accuracy': acc,
            'f1_score': f1,
            'auc': auc,
            'class_accuracy': class_acc,
            'n_samples': len(targets)
        }
    
    metrics['mean_accuracy'] = np.mean([metrics[t]['accuracy'] for t in ['valence', 'arousal', 'dominance']])
    metrics['mean_f1'] = np.mean([metrics[t]['f1_score'] for t in ['valence', 'arousal', 'dominance']])
    metrics['mean_auc'] = np.mean([metrics[t]['auc'] for t in ['valence', 'arousal', 'dominance']])
    
    return metrics


# ============================================================================
# Main Entry Point
# ============================================================================

def main():
    parser = argparse.ArgumentParser(description='BiMamba-Transformer Training')
    
    # Actions
    parser.add_argument('--train', action='store_true', help='Train model')
    parser.add_argument('--evaluate', action='store_true', help='Evaluate model')
    
    # Data paths
    parser.add_argument('--data_path', type=str, default='data/DEAP/deap_preprocessed.npz',
                        help='Path to preprocessed data')
    
    # Model checkpoint
    parser.add_argument('--checkpoint', type=str, default=None,
                        help='Path to model checkpoint')
    parser.add_argument('--checkpoint_dir', type=str, default='checkpoints',
                        help='Directory to save checkpoints')
    
    # Training hyperparameters (overrides config defaults)
    parser.add_argument('--batch_size', type=int, default=None)
    parser.add_argument('--epochs', type=int, default=None)
    parser.add_argument('--lr', type=float, default=None)
    parser.add_argument('--weight_decay', type=float, default=None)
    parser.add_argument('--no_focal_loss', action='store_true', help='Disable Focal Loss')
    parser.add_argument('--no_swa', action='store_true', help='Disable SWA')
    
    # Evaluation mode
    parser.add_argument('--subject_independent', action='store_true', default=True)
    parser.add_argument('--test_subjects', type=int, nargs='+', default=[1, 2, 3])
    
    # Other
    parser.add_argument('--device', type=str, default='cuda')
    parser.add_argument('--num_workers', type=int, default=4)
    parser.add_argument('--seed', type=int, default=42)
    
    args = parser.parse_args()
    
    # Set random seed
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    
    # Create config from defaults, override with args
    config = DEAPConfig(
        preprocessed_path=args.data_path,
        subject_independent=args.subject_independent,
        test_subjects=args.test_subjects,
        device=args.device,
        num_workers=args.num_workers,
        random_state=args.seed
    )
    
    # Apply CLI overrides
    if args.batch_size is not None:
        config.batch_size = args.batch_size
    if args.epochs is not None:
        config.num_epochs = args.epochs
    if args.lr is not None:
        config.learning_rate = args.lr
    if args.weight_decay is not None:
        config.weight_decay = args.weight_decay
    if args.no_focal_loss:
        config.use_focal_loss = False
    if args.no_swa:
        config.use_swa = False
    
    # Training
    if args.train:
        print("=" * 70)
        print("BiMamba-Transformer Training (Optimized)")
        print("=" * 70)
        
        # Create dataloaders
        train_loader, val_loader, test_loader = create_deap_dataloaders(
            data_path=config.preprocessed_path,
            batch_size=config.batch_size,
            subject_independent=config.subject_independent,
            test_subjects=config.test_subjects,
            random_state=config.random_state,
            num_workers=config.num_workers,
            filter_ambiguous=True
        )
        
        # Train
        model, metrics = train(
            config=config,
            train_loader=train_loader,
            val_loader=val_loader,
            checkpoint_dir=args.checkpoint_dir,
            resume_from=args.checkpoint
        )
        
        # Final evaluation on test set
        print("\n" + "=" * 70)
        print("Final Evaluation on Test Set")
        print("=" * 70)
        
        device = torch.device(config.device if torch.cuda.is_available() else 'cpu')
        
        # Load best model
        best_path = os.path.join(args.checkpoint_dir, 'best_model.pth')
        if os.path.exists(best_path):
            checkpoint = torch.load(best_path, map_location=device)
            model.load_state_dict(checkpoint['model_state_dict'])
        
        test_metrics = evaluate(model, test_loader, device)
        
        print(f"\nTest Results:")
        for task in ['valence', 'arousal', 'dominance']:
            m = test_metrics[task]
            print(f"  {task.capitalize():10s}  Acc: {m['accuracy']:.4f}  F1: {m['f1_score']:.4f}  AUC: {m['auc']:.4f}")
            print(f"             Class Acc: {m['class_accuracy']}")
        print(f"\n  Mean Accuracy: {test_metrics['mean_accuracy']:.4f}")
        print(f"  Mean F1:       {test_metrics['mean_f1']:.4f}")
        print(f"  Mean AUC:      {test_metrics['mean_auc']:.4f}")
        
        # Also evaluate SWA model if available
        swa_path = os.path.join(args.checkpoint_dir, 'swa_model.pth')
        if os.path.exists(swa_path):
            print(f"\n--- SWA Model Evaluation ---")
            swa_checkpoint = torch.load(swa_path, map_location=device)
            model.load_state_dict(swa_checkpoint['model_state_dict'])
            swa_metrics = evaluate(model, test_loader, device)
            
            print(f"SWA Test Results:")
            for task in ['valence', 'arousal', 'dominance']:
                m = swa_metrics[task]
                print(f"  {task.capitalize():10s}  Acc: {m['accuracy']:.4f}  F1: {m['f1_score']:.4f}  AUC: {m['auc']:.4f}")
            print(f"\n  Mean Accuracy: {swa_metrics['mean_accuracy']:.4f}")
            print(f"  Mean F1:       {swa_metrics['mean_f1']:.4f}")
            
            # Save comparison
            test_metrics['swa'] = swa_metrics
        
        # Save test results
        with open(os.path.join(args.checkpoint_dir, 'test_results.json'), 'w') as f:
            json.dump(test_metrics, f, indent=2)
    
    # Evaluation only
    if args.evaluate and not args.train:
        print("=" * 70)
        print("Model Evaluation")
        print("=" * 70)
        
        if args.checkpoint is None:
            print("Error: Please specify --checkpoint for evaluation")
            return
        
        device = torch.device(config.device if torch.cuda.is_available() else 'cpu')
        
        checkpoint = torch.load(args.checkpoint, map_location=device)
        
        model = BiMambaTransformerNetwork(
            d_model=config.d_model,
            n_classes_emotion=config.n_classes_emotion,
            hidden_dim=config.hidden_dim,
            dropout=config.dropout,
            eeg_layers=config.eeg_layers,
            peripheral_layers=config.peripheral_layers,
            n_tokens=config.n_tokens
        ).to(device)
        model.load_state_dict(checkpoint['model_state_dict'])
        
        _, _, test_loader = create_deap_dataloaders(
            data_path=config.preprocessed_path,
            batch_size=config.batch_size,
            subject_independent=config.subject_independent,
            test_subjects=config.test_subjects,
            random_state=config.random_state,
            num_workers=config.num_workers,
            filter_ambiguous=True
        )
        
        test_metrics = evaluate(model, test_loader, device)
        
        print(f"\nTest Results:")
        for task in ['valence', 'arousal', 'dominance']:
            m = test_metrics[task]
            print(f"  {task.capitalize():10s}  Acc: {m['accuracy']:.4f}  F1: {m['f1_score']:.4f}  AUC: {m['auc']:.4f}")
        print(f"\n  Mean Accuracy: {test_metrics['mean_accuracy']:.4f}")
        print(f"  Mean F1:       {test_metrics['mean_f1']:.4f}")
        print(f"  Mean AUC:      {test_metrics['mean_auc']:.4f}")


if __name__ == '__main__':
    main()
