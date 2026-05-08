"""
Fatigue detection extension module for BiMamba-Transformer.

Extends the DEAP emotion recognition model for real-time driving
fatigue monitoring. Maps Valence/Arousal/Dominance outputs to a
4-level fatigue scale (ALERT → MILD → MODERATE → SEVERE).

Modules:
    fatigue_config:     Centralized configuration
    fatigue_classifier: FatigueClassifier wrapping BiMambaTransformerNetwork
    signal_simulator:   Physiologically-plausible signal generator
    alert_system:       Alert management with cooldown
    inference_engine:   Thread-safe real-time inference loop
"""

from .fatigue_config import FatigueConfig
from .fatigue_classifier import FatigueClassifier, FatigueLevel, FatigueAssessment
from .signal_simulator import SignalSimulator
from .alert_system import AlertManager
from .inference_engine import InferenceEngine

__all__ = [
    'FatigueConfig',
    'FatigueClassifier',
    'FatigueLevel',
    'FatigueAssessment',
    'SignalSimulator',
    'AlertManager',
    'InferenceEngine',
]
