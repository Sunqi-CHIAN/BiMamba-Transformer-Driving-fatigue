"""
Fatigue Classifier — Wraps BiMambaTransformerNetwork for driving fatigue detection.

Maps the multi-dimensional emotion outputs (Valence, Arousal, Dominance)
to a 4-level fatigue scale suitable for intelligent driving applications.

Fatigue Levels:
    0 - ALERT:    Normal driving state, no intervention needed
    1 - MILD:     Slight attention reduction, advisory warning
    2 - MODERATE: Significant fatigue, active warning required
    3 - SEVERE:   High crash risk, emergency intervention required

Reference:
    Åkerstedt & Gillberg (1990). Subjective and objective sleepiness in
    the active individual. International Journal of Neuroscience, 52(1-2).

    Zheng et al. (2017). Multimodal Emotion Recognition Using EEG and Eye
    Tracking Data. IEEE EMBC.
"""
import logging
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Dict, Tuple, Optional
from dataclasses import dataclass
from enum import IntEnum

import sys
from pathlib import Path
_project_root = str(Path(__file__).parent.parent.parent)
if _project_root not in sys.path:
    sys.path.insert(0, _project_root)

from code.model import BiMambaTransformerNetwork
from code.fatigue.fatigue_config import FatigueConfig

logger = logging.getLogger("fatigue_system.classifier")


class FatigueLevel(IntEnum):
    ALERT    = 0  # 正常警觉
    MILD     = 1  # 轻度疲劳
    MODERATE = 2  # 中度疲劳
    SEVERE   = 3  # 高度疲劳


FATIGUE_DESCRIPTIONS = {
    FatigueLevel.ALERT:    {"zh": "正常警觉",   "en": "Alert",    "color": "#00C851", "action": "none"},
    FatigueLevel.MILD:     {"zh": "轻度疲劳",   "en": "Mild",     "color": "#FFB300", "action": "advisory"},
    FatigueLevel.MODERATE: {"zh": "中度疲劳",   "en": "Moderate", "color": "#FF6D00", "action": "warning"},
    FatigueLevel.SEVERE:   {"zh": "高度疲劳",   "en": "Severe",   "color": "#FF1744", "action": "emergency"},
}


@dataclass
class FatigueAssessment:
    """Single fatigue assessment result."""
    fatigue_level: FatigueLevel
    confidence: float          # 0.0 - 1.0
    valence_prob: float        # P(valence=high)
    arousal_prob: float        # P(arousal=high)
    dominance_prob: float      # P(dominance=high)
    alert_required: bool
    description: str
    recommended_action: str
    timestamp: Optional[float] = None

    def to_dict(self) -> dict:
        return {
            "fatigue_level": int(self.fatigue_level),
            "fatigue_name": FATIGUE_DESCRIPTIONS[self.fatigue_level]["zh"],
            "confidence": round(self.confidence, 4),
            "valence_prob": round(self.valence_prob, 4),
            "arousal_prob": round(self.arousal_prob, 4),
            "dominance_prob": round(self.dominance_prob, 4),
            "alert_required": self.alert_required,
            "color": FATIGUE_DESCRIPTIONS[self.fatigue_level]["color"],
            "action": FATIGUE_DESCRIPTIONS[self.fatigue_level]["action"],
            "description": self.description,
            "recommended_action": self.recommended_action,
            "timestamp": self.timestamp,
        }


class FatigueClassifier(nn.Module):
    """
    Wraps BiMambaTransformerNetwork for real-time driving fatigue detection.

    Architecture:
        BiMambaTransformerNetwork (pretrained on DEAP)
            ↓ Valence, Arousal, Dominance logits
        FusionHead (new, trainable) [optional]
            ↓
        4-level fatigue score

    Two usage modes:
        1. inference_only=True:  Use DEAP-pretrained model directly with
                                 rule-based mapping (no extra training needed)
        2. inference_only=False: Add a trainable FusionHead for fine-tuning
                                 on fatigue-labeled driving data

    Args:
        config: FatigueConfig instance (default: auto-created)
        checkpoint_path: Path to pretrained DEAP checkpoint
        inference_only: If True, use rule-based mapping without FusionHead
        device: Compute device
    """

    def __init__(
        self,
        config: FatigueConfig = None,
        checkpoint_path: str = None,
        inference_only: bool = True,
        device: str = "cpu",
    ):
        super().__init__()
        self.config = config or FatigueConfig()
        self.inference_only = inference_only
        self.device = torch.device(device)

        # Load backbone with config-driven parameters (synced with DEAPConfig)
        self.backbone = BiMambaTransformerNetwork(**self.config.backbone_config)

        if checkpoint_path is not None:
            self._load_checkpoint(checkpoint_path)

        # Optional trainable fusion head for fatigue fine-tuning
        if not inference_only:
            # Input: 6 features (V_prob, A_prob, D_prob + V_logit_diff, A_logit_diff, D_logit_diff)
            self.fusion_head = nn.Sequential(
                nn.Linear(6, self.config.fusion_hidden),
                nn.ReLU(),
                nn.Dropout(0.2),
                nn.Linear(self.config.fusion_hidden, 4),  # 4 fatigue levels
            )
        else:
            self.fusion_head = None

        # Temporal smoothing buffer (for real-time use)
        self._history_buffer = []
        self._buffer_size = self.config.smooth_buffer_size

        self.to(self.device)

    def _load_checkpoint(self, path: str):
        """Load pretrained DEAP checkpoint."""
        try:
            ckpt = torch.load(path, map_location=self.device, weights_only=False)
            state_dict = ckpt.get("model_state_dict", ckpt)
            self.backbone.load_state_dict(state_dict, strict=False)
            logger.info(f"Loaded checkpoint: {path}")
        except FileNotFoundError:
            logger.warning(f"Checkpoint not found: {path}. Using random weights.")
        except Exception as e:
            logger.warning(f"Checkpoint load error: {e}. Using random weights.")

    def _rule_based_fatigue(
        self,
        v_prob: float,
        a_prob: float,
        d_prob: float,
    ) -> Tuple[FatigueLevel, float]:
        """
        Rule-based mapping from emotion probabilities to fatigue level.

        Core insight (from driving fatigue literature):
            - Low Arousal  → drowsiness / reduced alertness
            - Low Valence  → negative affect, distraction, stress
            - Low Dominance → loss of perceived control (heightens danger)

        Returns:
            (FatigueLevel, confidence)
        """
        w_a, w_v, w_d = self.config.fatigue_weights
        t_mild, t_mod, t_sev = self.config.fatigue_thresholds

        # Deficit scores: higher = more fatigued
        arousal_deficit = 1.0 - a_prob
        valence_deficit = 1.0 - v_prob
        dominance_deficit = 1.0 - d_prob

        # Weighted fatigue score [0, 1]
        fatigue_score = (
            w_a * arousal_deficit +
            w_v * valence_deficit +
            w_d * dominance_deficit
        )

        # Map to 4 levels with confidence
        if fatigue_score < t_mild:
            level = FatigueLevel.ALERT
            confidence = 1.0 - fatigue_score / t_mild
        elif fatigue_score < t_mod:
            level = FatigueLevel.MILD
            confidence = (fatigue_score - t_mild) / (t_mod - t_mild)
        elif fatigue_score < t_sev:
            level = FatigueLevel.MODERATE
            confidence = (fatigue_score - t_mod) / (t_sev - t_mod)
        else:
            level = FatigueLevel.SEVERE
            confidence = min(1.0, (fatigue_score - t_sev) / (1.0 - t_sev))

        return level, round(float(confidence), 4)

    def _get_action_text(self, level: FatigueLevel, confidence: float) -> Tuple[str, str]:
        """Get description and recommended action for a fatigue level."""
        actions = {
            FatigueLevel.ALERT: (
                "驾驶员状态良好，注意力集中",
                "继续正常驾驶"
            ),
            FatigueLevel.MILD: (
                "检测到轻度疲劳信号，建议适当休息",
                "建议15分钟内靠边停车休息或补充水分"
            ),
            FatigueLevel.MODERATE: (
                "⚠️ 中度疲劳，驾驶风险显著升高",
                "立即靠边停车休息，禁止继续长途驾驶"
            ),
            FatigueLevel.SEVERE: (
                "🚨 严重疲劳！极高事故风险",
                "紧急停车！呼叫协助或拨打导航求援"
            ),
        }
        return actions[level]

    @torch.no_grad()
    def assess(
        self,
        eeg: torch.Tensor,
        eog: torch.Tensor,
        emg: torch.Tensor,
        smooth: bool = True,
        timestamp: Optional[float] = None,
    ) -> FatigueAssessment:
        """
        Perform a single fatigue assessment.

        Args:
            eeg:   (1, 1, 32, T) EEG tensor
            eog:   (1, 2, T) EOG tensor
            emg:   (1, 2, T) EMG tensor
            smooth: Apply temporal smoothing over recent assessments
            timestamp: Unix timestamp for this assessment

        Returns:
            FatigueAssessment dataclass
        """
        self.backbone.eval()

        eeg = eeg.to(self.device)
        eog = eog.to(self.device)
        emg = emg.to(self.device)

        outputs = self.backbone(eeg, eog, emg)

        # Get probabilities for "high" class (index 1)
        v_prob = float(F.softmax(outputs["valence"], dim=1)[0, 1])
        a_prob = float(F.softmax(outputs["arousal"], dim=1)[0, 1])
        d_prob = float(F.softmax(outputs["dominance"], dim=1)[0, 1])

        if self.fusion_head is not None:
            # Fine-tuned mode: use trained fusion head
            v_diff = float(outputs["valence"][0, 1] - outputs["valence"][0, 0])
            a_diff = float(outputs["arousal"][0, 1] - outputs["arousal"][0, 0])
            d_diff = float(outputs["dominance"][0, 1] - outputs["dominance"][0, 0])
            feat = torch.tensor([[v_prob, a_prob, d_prob, v_diff, a_diff, d_diff]],
                                 dtype=torch.float32, device=self.device)
            logits = self.fusion_head(feat)
            probs = F.softmax(logits, dim=1)[0]
            level = FatigueLevel(int(probs.argmax()))
            confidence = float(probs.max())
        else:
            # Rule-based mode
            level, confidence = self._rule_based_fatigue(v_prob, a_prob, d_prob)

        # Temporal smoothing
        if smooth:
            self._history_buffer.append((int(level), confidence))
            if len(self._history_buffer) > self._buffer_size:
                self._history_buffer.pop(0)
            # Weighted majority vote (more recent = higher weight)
            weights = np.linspace(0.5, 1.0, len(self._history_buffer))
            level_votes = np.zeros(4)
            for w, (lv, cf) in zip(weights, self._history_buffer):
                level_votes[lv] += w * cf
            level = FatigueLevel(int(np.argmax(level_votes)))
            confidence = float(np.max(level_votes) / (np.sum(level_votes) + 1e-8))

        description, action = self._get_action_text(level, confidence)

        return FatigueAssessment(
            fatigue_level=level,
            confidence=confidence,
            valence_prob=v_prob,
            arousal_prob=a_prob,
            dominance_prob=d_prob,
            alert_required=(level >= FatigueLevel.MODERATE),
            description=description,
            recommended_action=action,
            timestamp=timestamp,
        )

    def reset_history(self):
        """Clear temporal smoothing buffer (call when new driver session starts)."""
        self._history_buffer.clear()


# ── Self-test ────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(name)s | %(message)s")
    cfg = FatigueConfig()
    clf = FatigueClassifier(config=cfg, inference_only=True, device="cpu")
    n_samples = cfg.n_samples  # 512
    eeg = torch.randn(1, 1, 32, n_samples)
    eog = torch.randn(1, 2, n_samples)
    emg = torch.randn(1, 2, n_samples)
    result = clf.assess(eeg, eog, emg, smooth=False)
    print(f"✅ FatigueClassifier OK")
    print(f"   Level: {result.fatigue_level.name} ({result.fatigue_level})")
    print(f"   Confidence: {result.confidence:.3f}")
    print(f"   Alert: {result.alert_required}")
    print(f"   Action: {result.recommended_action}")
    print(f"   V={result.valence_prob:.3f}  A={result.arousal_prob:.3f}  D={result.dominance_prob:.3f}")
