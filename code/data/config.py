"""
Configuration file for DEAP dataset preprocessing and training.
"""
from dataclasses import dataclass, field
from typing import List, Optional


@dataclass
class DEAPConfig:
    """
    Configuration for DEAP dataset preprocessing and training.
    
    Preprocessing parameters:
        data_dir: Path to raw DEAP data directory
        preprocessed_path: Path to save/load preprocessed data
        baseline_duration: Duration of baseline period in seconds
        segment_length: Length of each segment in seconds
        segment_overlap: Overlap between segments in seconds
        binary_labels: Whether to convert labels to binary (low/high)
        label_threshold_low: Labels below this are "low" class
        label_threshold_high: Labels at or above this are "high" class
        
    Training parameters:
        batch_size: Batch size for training
        num_epochs: Number of training epochs
        learning_rate: Initial learning rate
        weight_decay: Weight decay for optimizer
        
    Evaluation parameters:
        subject_independent: Whether to use subject-independent evaluation
        test_subjects: List of subject IDs for testing
        test_size: Fraction of data for testing (subject-dependent mode)
        val_size: Fraction of training data for validation
    """
    # Data paths
    data_dir: str = "data/DEAP/data_preprocessed_python"
    preprocessed_path: str = "data/deap_preprocessed.npz"
    
    # Preprocessing parameters
    baseline_duration: float = 3.0
    segment_length: float = 4.0
    segment_overlap: float = 2.0  # 50% overlap for 2x more training samples
    binary_labels: bool = True
    # Label thresholds: exclude ambiguous labels in [threshold_low, threshold_high)
    label_threshold_low: float = 4.0   # < this -> class 0
    label_threshold_high: float = 6.0  # >= this -> class 1
    
    # Modality-specific filter parameters (EOG/EMG only; EEG already filtered in DEAP)
    eog_lowcut: float = 1.0
    eog_highcut: float = 45.0
    emg_lowcut: float = 10.0
    emg_highcut: float = 45.0
    
    # Model parameters
    d_model: int = 96
    n_classes_emotion: int = 2
    hidden_dim: int = 192
    dropout: float = 0.3  # Reduced from 0.4: combined with Focal Loss + feature dropout was over-regularizing
    eeg_layers: int = 3
    peripheral_layers: int = 2
    n_tokens: int = 16  # Number of temporal tokens per modality after downsampling
    
    # Training parameters
    batch_size: int = 64
    num_epochs: int = 120
    learning_rate: float = 1e-4
    weight_decay: float = 0.05       # Heavily increased for stronger regularization
    warmup_epochs: int = 5
    label_smoothing: float = 0.15    # Increased to prevent overconfidence
    
    # Advanced Regularization (DANN & Mixup)
    use_dann: bool = True            # Domain Adversarial Neural Network
    dann_weight: float = 0.02        # Reduced from 0.1: GRL gradients destabilize learning with small val set
    use_mixup: bool = True           # Mixup data augmentation
    mixup_alpha: float = 0.2         # Alpha for Beta distribution in Mixup
    
    # Focal Loss
    use_focal_loss: bool = True
    focal_gamma: float = 1.5  # Reduced from 2.0: dataset only mildly imbalanced (~60/40), gamma=2 over-suppresses easy examples
    
    # SWA (Stochastic Weight Averaging)
    use_swa: bool = True
    swa_start_epoch: int = 80
    swa_lr: float = 1e-5
    
    # Evaluation parameters
    subject_independent: bool = True
    test_subjects: List[int] = field(default_factory=lambda: [1, 2, 3])
    test_size: float = 0.2
    val_size: float = 0.25
    
    # Other
    random_state: int = 42
    num_workers: int = 4
    device: str = "cuda"
    
    def __post_init__(self):
        """Validate configuration."""
        assert 0 < self.segment_length <= 60, "Segment length must be between 0 and 60 seconds"
        assert 0 <= self.segment_overlap < self.segment_length, "Overlap must be less than segment length"
        assert 0 < self.test_size < 1, "Test size must be between 0 and 1"
        assert 0 < self.val_size < 1, "Val size must be between 0 and 1"
        assert self.label_threshold_low < self.label_threshold_high, \
            "label_threshold_low must be < label_threshold_high"


# Default configuration
DEFAULT_CONFIG = DEAPConfig()


# Configuration for subject-independent evaluation (LOSO)
LOSO_CONFIG = DEAPConfig(
    subject_independent=True,
    test_subjects=[1, 2, 3, 4],
    batch_size=64,
    num_epochs=150
)


# Configuration for subject-dependent evaluation
SUBJECT_DEPENDENT_CONFIG = DEAPConfig(
    subject_independent=False,
    test_size=0.2,
    val_size=0.15,
    batch_size=32,
    num_epochs=100
)


# Quick debug configuration (smaller data for testing)
DEBUG_CONFIG = DEAPConfig(
    segment_length=2.0,
    segment_overlap=0.0,
    batch_size=16,
    num_epochs=5,
    num_workers=0
)
