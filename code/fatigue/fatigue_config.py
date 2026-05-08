"""
Centralized Configuration for Driving Fatigue Detection System.

All tuneable parameters are defined here to avoid hardcoded magic numbers
scattered across modules. Model architecture parameters are inherited from
DEAPConfig to guarantee checkpoint compatibility.
"""
from dataclasses import dataclass, field
from typing import Dict, List, Tuple
import sys
import importlib.util
from pathlib import Path

# Import DEAPConfig directly from config.py to avoid triggering
# code/data/__init__.py which eagerly imports scipy-dependent modules.
_config_path = Path(__file__).parent.parent / "data" / "config.py"
_spec = importlib.util.spec_from_file_location("deap_config", _config_path)
_config_module = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_config_module)
DEAPConfig = _config_module.DEAPConfig


@dataclass
class FatigueConfig:
    """
    Configuration for the fatigue detection system.

    Model parameters are read from DEAPConfig to stay in sync with
    the training pipeline and avoid checkpoint load errors.

    Attributes:
        # ── Model (inherited from DEAPConfig) ──
        d_model:            Encoder / fusion hidden dimension
        n_classes_emotion:  Number of emotion classes (binary)
        hidden_dim:         Task-aware layer hidden dimension
        dropout:            Dropout probability
        eeg_layers:         Number of BiMamba layers in EEG encoder
        peripheral_layers:  Number of BiMamba layers in EOG/EMG encoders
        n_tokens:           Number of temporal tokens per modality

        # ── Fatigue Rule-Based Mapping ──
        arousal_weight:     Weight of arousal deficit in fatigue score
        valence_weight:     Weight of valence deficit in fatigue score
        dominance_weight:   Weight of dominance deficit in fatigue score
        threshold_mild:     Fatigue score >= this → MILD
        threshold_moderate: Fatigue score >= this → MODERATE
        threshold_severe:   Fatigue score >= this → SEVERE

        # ── Temporal Smoothing ──
        smooth_buffer_size: Number of recent assessments for smoothing

        # ── Inference Engine ──
        inference_hz:       Inference frequency in Hz
        history_size:       Max assessments to store in history
        signal_queue_size:  Max pending signal frames in queue

        # ── Alert System ──
        cooldown_moderate:  Cooldown seconds after MODERATE alert
        cooldown_severe:    Cooldown seconds after SEVERE alert
        escalation_window:  Seconds within which escalation bypasses cooldown

        # ── Signal Simulator ──
        simulator_fs:       Sampling frequency (Hz)
        simulator_segment:  Segment length in seconds
        n_eeg_channels:     Number of EEG channels

        # ── Fusion Head (fine-tune mode) ──
        fusion_hidden:      Hidden dim for trainable fusion head
    """

    # ── Model (auto-synced from DEAPConfig) ───────────────────────────────
    d_model: int = 0            # Filled in __post_init__
    n_classes_emotion: int = 0
    hidden_dim: int = 0
    dropout: float = 0.0
    eeg_layers: int = 0
    peripheral_layers: int = 0
    n_tokens: int = 0

    # ── Fatigue Rule-Based Mapping ────────────────────────────────────────
    arousal_weight: float = 0.55
    valence_weight: float = 0.30
    dominance_weight: float = 0.15
    threshold_mild: float = 0.30
    threshold_moderate: float = 0.55
    threshold_severe: float = 0.75

    # ── Temporal Smoothing ────────────────────────────────────────────────
    smooth_buffer_size: int = 5

    # ── Inference Engine ──────────────────────────────────────────────────
    inference_hz: float = 1.0
    history_size: int = 60
    signal_queue_size: int = 10

    # ── Alert System ──────────────────────────────────────────────────────
    cooldown_moderate: float = 30.0
    cooldown_severe: float = 15.0
    escalation_window: float = 60.0

    # ── Signal Simulator ──────────────────────────────────────────────────
    simulator_fs: int = 128
    simulator_segment: float = 4.0
    n_eeg_channels: int = 32

    # ── Fusion Head ───────────────────────────────────────────────────────
    fusion_hidden: int = 64

    def __post_init__(self):
        """Inherit model parameters from DEAPConfig."""
        cfg = DEAPConfig()
        self.d_model = cfg.d_model
        self.n_classes_emotion = cfg.n_classes_emotion
        self.hidden_dim = cfg.hidden_dim
        self.dropout = cfg.dropout
        self.eeg_layers = cfg.eeg_layers
        self.peripheral_layers = cfg.peripheral_layers
        self.n_tokens = cfg.n_tokens

    @property
    def backbone_config(self) -> dict:
        """Return a dict suitable for BiMambaTransformerNetwork(**config)."""
        return {
            "d_model": self.d_model,
            "n_classes_emotion": self.n_classes_emotion,
            "hidden_dim": self.hidden_dim,
            "dropout": self.dropout,
            "eeg_layers": self.eeg_layers,
            "peripheral_layers": self.peripheral_layers,
            "n_tokens": self.n_tokens,
        }

    @property
    def fatigue_weights(self) -> Tuple[float, float, float]:
        """Return (arousal_w, valence_w, dominance_w)."""
        return (self.arousal_weight, self.valence_weight, self.dominance_weight)

    @property
    def fatigue_thresholds(self) -> Tuple[float, float, float]:
        """Return (mild, moderate, severe) thresholds."""
        return (self.threshold_mild, self.threshold_moderate, self.threshold_severe)

    @property
    def n_samples(self) -> int:
        """Number of time-domain samples per segment."""
        return int(self.simulator_fs * self.simulator_segment)


# Default singleton
DEFAULT_FATIGUE_CONFIG = FatigueConfig()


# ── Self-test ────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    cfg = FatigueConfig()
    print("✅ FatigueConfig OK")
    print(f"   backbone_config = {cfg.backbone_config}")
    print(f"   fatigue_weights = {cfg.fatigue_weights}")
    print(f"   thresholds      = {cfg.fatigue_thresholds}")
    print(f"   n_samples       = {cfg.n_samples}")
    # Verify sync with DEAPConfig
    deap = DEAPConfig()
    assert cfg.d_model == deap.d_model
    assert cfg.dropout == deap.dropout
    assert cfg.n_tokens == deap.n_tokens
    print("✅ DEAPConfig sync verified")
