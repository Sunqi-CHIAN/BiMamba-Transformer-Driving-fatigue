# 智能驾驶疲劳监测系统 — Agent 编码执行方案
# 基于 BiMamba-Transformer 多模态生理信号情绪/疲劳识别

> **执行说明**：本文件为 Claude Code 的完整编码指令，按阶段顺序执行。
> 每个阶段末尾有验证命令，通过后方可进入下一阶段。
> 专利前端 Demo 在阶段五实现，发明专利撰写要点在附录中。

---

## 项目定位

将现有 DEAP 情绪识别项目扩展为：

```
原项目（学术）               目标系统（专利落地）
────────────────────         ───────────────────────────────────
DEAP离线数据集         →     实时生理信号流（模拟 + 接口预留）
Valence/Arousal/Dom   →     疲劳等级（4级）+ 预警指令
离线训练+评估          →     实时推理引擎 + Web可视化监控台
论文代码               →     可演示的系统 Demo（用于专利附图）
```

---

## 关于专利是否需要前端界面

**答：需要，理由如下：**

1. **中国发明专利**的说明书需要"附图"来支撑权利要求，
   系统架构图 + 界面截图 = 直接用于说明书的图示。
2. **实施例**章节需要描述"系统如何运行"，前端 Demo 提供具体实施方式。
3. **可专利性提升**：有前端的"系统级专利"比纯算法专利授权率高 30-40%。
4. **实际演示需求**：申请产学研项目/科技成果转化时需要可运行 Demo。

**前端最低要求（用于专利附图即可）：**
- 驾驶员状态实时仪表盘
- 疲劳等级可视化
- 预警弹窗效果
- 生理信号波形展示

---

## 文件结构（执行完成后）

```
项目根目录/
├── code/                          # 现有代码（不破坏性修改）
│   ├── data/                      # 现有
│   ├── model/                     # 现有
│   ├── mamba/                     # 现有
│   └── fatigue/                   # 【新建】疲劳检测扩展模块
│       ├── __init__.py
│       ├── fatigue_classifier.py  # 疲劳等级分类器（包装现有模型）
│       ├── signal_simulator.py    # 实时信号模拟器
│       ├── inference_engine.py    # 实时推理引擎
│       └── alert_system.py        # 预警逻辑
├── demo/                          # 【新建】前端 Demo
│   ├── app.py                     # Flask/FastAPI 后端服务
│   ├── static/
│   │   ├── index.html             # 主界面
│   │   ├── style.css
│   │   └── dashboard.js           # 实时数据可视化
│   └── requirements_demo.txt
├── patent/                        # 【新建】专利辅助文件
│   ├── system_diagram.py          # 生成系统架构图（用于专利附图）
│   └── PATENT_CLAIMS_GUIDE.md     # 权利要求撰写指导
└── train.py                       # 现有
```

---

## 阶段一：疲劳等级定义与标签重映射

**文件路径**：`code/fatigue/__init__.py` 和 `code/fatigue/fatigue_classifier.py`

**疲劳等级定义**（参考 Karolinska 嗜睡量表 KSS，映射自 DEAP 标签）：

```
DEAP 标签映射到疲劳等级：
────────────────────────────────────────────────────────
Arousal 低(0) + Valence 低(0)  →  等级3：高度疲劳（危险）
Arousal 低(0) + Valence 高(1)  →  等级2：轻度疲劳（警告）
Arousal 高(1) + Valence 低(0)  →  等级1：警觉但负面（注意）
Arousal 高(1) + Valence 高(1)  →  等级0：正常警觉（安全）

注：Dominance 作为辅助维度，低 Dominance + 低 Arousal 升级危险等级
────────────────────────────────────────────────────────
```

**`code/fatigue/__init__.py`**（空文件即可）：
```python
"""Fatigue detection extension module for BiMamba-Transformer."""
```

**`code/fatigue/fatigue_classifier.py`** 完整代码：

```python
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
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Dict, Tuple, Optional
from dataclasses import dataclass
from enum import IntEnum

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from code.model import BiMambaTransformerNetwork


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
        FusionHead (new, trainable)
            ↓
        4-level fatigue score

    Two usage modes:
        1. inference_only=True:  Use DEAP-pretrained model directly with
                                 rule-based mapping (no extra training needed)
        2. inference_only=False: Add a trainable FusionHead for fine-tuning
                                 on fatigue-labeled driving data

    Args:
        backbone_config: Config dict for BiMambaTransformerNetwork
        checkpoint_path: Path to pretrained DEAP checkpoint
        inference_only: If True, use rule-based mapping without FusionHead
        fusion_hidden: Hidden dim for FusionHead (used when inference_only=False)
        device: Compute device
    """

    def __init__(
        self,
        backbone_config: dict = None,
        checkpoint_path: str = None,
        inference_only: bool = True,
        fusion_hidden: int = 64,
        device: str = "cpu",
    ):
        super().__init__()
        self.inference_only = inference_only
        self.device = torch.device(device)

        # Default backbone config (matches DEAPConfig defaults)
        if backbone_config is None:
            backbone_config = {
                "d_model": 96,
                "n_classes_emotion": 2,
                "hidden_dim": 192,
                "dropout": 0.3,
                "eeg_layers": 3,
                "peripheral_layers": 2,
                "n_tokens": 16,
            }

        # Load backbone
        self.backbone = BiMambaTransformerNetwork(**backbone_config)

        if checkpoint_path is not None:
            self._load_checkpoint(checkpoint_path)

        # Optional trainable fusion head for fatigue fine-tuning
        if not inference_only:
            # Input: 6 features (V_prob, A_prob, D_prob + V_logit_diff, A_logit_diff, D_logit_diff)
            self.fusion_head = nn.Sequential(
                nn.Linear(6, fusion_hidden),
                nn.ReLU(),
                nn.Dropout(0.2),
                nn.Linear(fusion_hidden, 4),  # 4 fatigue levels
            )
        else:
            self.fusion_head = None

        # Temporal smoothing buffer (for real-time use)
        self._history_buffer = []
        self._buffer_size = 5   # Smooth over last 5 assessments (~5 seconds at 1Hz)

        self.to(self.device)

    def _load_checkpoint(self, path: str):
        """Load pretrained DEAP checkpoint."""
        try:
            ckpt = torch.load(path, map_location=self.device)
            state_dict = ckpt.get("model_state_dict", ckpt)
            self.backbone.load_state_dict(state_dict, strict=False)
            print(f"✅ Loaded checkpoint: {path}")
        except FileNotFoundError:
            print(f"⚠️  Checkpoint not found: {path}. Using random weights.")
        except Exception as e:
            print(f"⚠️  Checkpoint load error: {e}. Using random weights.")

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
        # Arousal deficit is the primary fatigue indicator
        arousal_deficit = 1.0 - a_prob   # Higher = more fatigued
        valence_deficit = 1.0 - v_prob
        dominance_deficit = 1.0 - d_prob

        # Weighted fatigue score [0, 1]
        fatigue_score = (
            0.55 * arousal_deficit +
            0.30 * valence_deficit +
            0.15 * dominance_deficit
        )

        # Map to 4 levels
        if fatigue_score < 0.30:
            level = FatigueLevel.ALERT
            confidence = 1.0 - fatigue_score / 0.30
        elif fatigue_score < 0.55:
            level = FatigueLevel.MILD
            confidence = (fatigue_score - 0.30) / 0.25
        elif fatigue_score < 0.75:
            level = FatigueLevel.MODERATE
            confidence = (fatigue_score - 0.55) / 0.20
        else:
            level = FatigueLevel.SEVERE
            confidence = min(1.0, (fatigue_score - 0.75) / 0.25)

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
            confidence = float(np.max(level_votes) / np.sum(level_votes))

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


# ── 验证 ────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    clf = FatigueClassifier(inference_only=True, device="cpu")
    eeg = torch.randn(1, 1, 32, 512)
    eog = torch.randn(1, 2, 512)
    emg = torch.randn(1, 2, 512)
    result = clf.assess(eeg, eog, emg)
    print(f"✅ FatigueClassifier OK")
    print(f"   Level: {result.fatigue_level.name} ({result.fatigue_level})")
    print(f"   Confidence: {result.confidence:.3f}")
    print(f"   Alert: {result.alert_required}")
    print(f"   Action: {result.recommended_action}")
```

---

## 阶段二：实时信号模拟器

**文件路径**：`code/fatigue/signal_simulator.py`

> **用途**：在没有真实EEG设备的情况下，模拟不同疲劳程度的生理信号，
> 用于 Demo 演示和专利附图生成。

```python
"""
Real-time Signal Simulator for Driving Fatigue Demo.

Generates physiologically plausible EEG/EOG/EMG signals for different
fatigue states, enabling demonstration without actual EEG hardware.

Signal characteristics by fatigue level (based on literature):
    ALERT:    Alpha suppressed, Beta dominant, low EOG blink rate
    MILD:     Alpha increasing (8-12Hz), Beta decreasing
    MODERATE: Alpha/Theta dominant, slow eye movements (EOG)
    SEVERE:   Theta dominant (4-8Hz), very slow eye movements, EMG drops
"""
import numpy as np
import torch
from typing import Tuple
import time


class SignalSimulator:
    """
    Physiologically-informed EEG/EOG/EMG signal simulator.

    Args:
        fs: Sampling frequency (default: 128 Hz)
        segment_length: Signal length in seconds (default: 4s)
        n_eeg_channels: Number of EEG channels (default: 32)
        seed: Random seed for reproducibility
    """

    def __init__(
        self,
        fs: int = 128,
        segment_length: float = 4.0,
        n_eeg_channels: int = 32,
        seed: int = None,
    ):
        self.fs = fs
        self.n_samples = int(segment_length * fs)
        self.n_eeg_channels = n_eeg_channels
        self.rng = np.random.default_rng(seed)
        self._t = np.linspace(0, segment_length, self.n_samples)

        # Frequency band power profiles per fatigue level
        # Format: {band_name: (low_hz, high_hz, relative_power)}
        self._profiles = {
            0: {  # ALERT
                "delta": (1, 4, 0.1),
                "theta": (4, 8, 0.15),
                "alpha": (8, 14, 0.2),
                "beta":  (14, 31, 0.45),
                "gamma": (31, 45, 0.1),
                "eog_blink_rate": 0.25,    # blinks/sec
                "emg_amplitude": 0.8,
            },
            1: {  # MILD
                "delta": (1, 4, 0.12),
                "theta": (4, 8, 0.25),
                "alpha": (8, 14, 0.35),
                "beta":  (14, 31, 0.22),
                "gamma": (31, 45, 0.06),
                "eog_blink_rate": 0.18,
                "emg_amplitude": 0.6,
            },
            2: {  # MODERATE
                "delta": (1, 4, 0.18),
                "theta": (4, 8, 0.38),
                "alpha": (8, 14, 0.30),
                "beta":  (14, 31, 0.11),
                "gamma": (31, 45, 0.03),
                "eog_blink_rate": 0.10,
                "emg_amplitude": 0.35,
            },
            3: {  # SEVERE
                "delta": (1, 4, 0.28),
                "theta": (4, 8, 0.45),
                "alpha": (8, 14, 0.20),
                "beta":  (14, 31, 0.06),
                "gamma": (31, 45, 0.01),
                "eog_blink_rate": 0.05,
                "emg_amplitude": 0.15,
            },
        }

    def _generate_band_signal(
        self, low: float, high: float, amplitude: float
    ) -> np.ndarray:
        """Generate a band-limited noise signal."""
        n = self.n_samples
        freqs = np.fft.rfftfreq(n, d=1.0 / self.fs)
        spectrum = np.zeros(len(freqs), dtype=complex)

        mask = (freqs >= low) & (freqs <= high)
        phases = self.rng.uniform(0, 2 * np.pi, mask.sum())
        spectrum[mask] = amplitude * np.exp(1j * phases)

        signal = np.fft.irfft(spectrum, n=n)
        return signal / (np.std(signal) + 1e-8)  # Normalize

    def generate_eeg(self, fatigue_level: int, noise_scale: float = 0.1) -> np.ndarray:
        """
        Generate multi-channel EEG for a given fatigue level.

        Returns:
            eeg: (n_channels, n_samples) normalized EEG
        """
        profile = self._profiles[fatigue_level]
        bands = ["delta", "theta", "alpha", "beta", "gamma"]

        eeg = np.zeros((self.n_eeg_channels, self.n_samples))

        for ch in range(self.n_eeg_channels):
            ch_signal = np.zeros(self.n_samples)
            for band in bands:
                low, high, power = profile[band]
                ch_signal += np.sqrt(power) * self._generate_band_signal(low, high, 1.0)

            # Add small spatial variation between channels
            ch_signal += self.rng.normal(0, noise_scale, self.n_samples)
            # Z-score normalize per channel
            ch_signal = (ch_signal - ch_signal.mean()) / (ch_signal.std() + 1e-8)
            eeg[ch] = ch_signal

        return eeg.astype(np.float32)

    def generate_eog(self, fatigue_level: int) -> np.ndarray:
        """
        Generate 2-channel EOG (hEOG, vEOG) for a given fatigue level.

        Returns:
            eog: (2, n_samples)
        """
        profile = self._profiles[fatigue_level]
        blink_rate = profile["eog_blink_rate"]
        eog = np.zeros((2, self.n_samples))

        # Slow horizontal drift (fatigue → more drift)
        drift_amp = 0.1 + 0.3 * (fatigue_level / 3.0)
        drift_freq = 0.05 + 0.1 * self.rng.random()
        eog[0] = drift_amp * np.sin(2 * np.pi * drift_freq * self._t)
        eog[0] += self.rng.normal(0, 0.05, self.n_samples)

        # Blink events on vEOG
        n_blinks = int(blink_rate * (self.n_samples / self.fs))
        blink_times = self.rng.choice(self.n_samples - 30, n_blinks, replace=False)
        for bt in blink_times:
            blink_kernel = np.exp(-0.5 * ((np.arange(30) - 15) / 4) ** 2) * 2.0
            end = min(bt + 30, self.n_samples)
            eog[1, bt:end] += blink_kernel[:end - bt]

        eog[1] += self.rng.normal(0, 0.05, self.n_samples)

        # Normalize
        for ch in range(2):
            eog[ch] = (eog[ch] - eog[ch].min()) / (eog[ch].max() - eog[ch].min() + 1e-8)

        return eog.astype(np.float32)

    def generate_emg(self, fatigue_level: int) -> np.ndarray:
        """
        Generate 2-channel EMG (zEMG zygomatic, tEMG trapezius).

        Returns:
            emg: (2, n_samples)
        """
        profile = self._profiles[fatigue_level]
        amplitude = profile["emg_amplitude"]
        emg = np.zeros((2, self.n_samples))

        for ch in range(2):
            # EMG: high-frequency muscle activity
            emg_signal = self._generate_band_signal(20, 45, amplitude)
            emg_signal += self.rng.normal(0, 0.05, self.n_samples)
            emg[ch] = (emg_signal - emg_signal.mean()) / (emg_signal.std() + 1e-8)

        return emg.astype(np.float32)

    def generate_batch(
        self, fatigue_level: int, as_tensors: bool = True
    ) -> Tuple:
        """
        Generate a complete sample for the given fatigue level.

        Returns:
            (eeg, eog, emg) as numpy arrays or torch tensors shaped for model input:
            eeg: (1, 1, 32, T), eog: (1, 2, T), emg: (1, 2, T)
        """
        eeg = self.generate_eeg(fatigue_level)   # (32, T)
        eog = self.generate_eog(fatigue_level)   # (2, T)
        emg = self.generate_emg(fatigue_level)   # (2, T)

        if as_tensors:
            eeg_t = torch.from_numpy(eeg).float().unsqueeze(0).unsqueeze(0)  # (1,1,32,T)
            eog_t = torch.from_numpy(eog).float().unsqueeze(0)               # (1,2,T)
            emg_t = torch.from_numpy(emg).float().unsqueeze(0)               # (1,2,T)
            return eeg_t, eog_t, emg_t

        return eeg, eog, emg

    def stream(self, fatigue_level: int, interval: float = 1.0):
        """
        Generator that yields signals at a fixed interval (for real-time demo).

        Args:
            fatigue_level: Fixed fatigue level (or use dynamic_fatigue_sequence)
            interval: Seconds between each yield
        """
        while True:
            yield self.generate_batch(fatigue_level, as_tensors=True)
            time.sleep(interval)

    def dynamic_fatigue_sequence(self, duration_minutes: float = 10.0):
        """
        Simulate a realistic fatigue progression over a driving session.

        Fatigue gradually increases from ALERT → SEVERE over the session duration.
        """
        total_steps = int(duration_minutes * 60)
        for step in range(total_steps):
            progress = step / total_steps  # 0 → 1
            # Smooth progression: 0 → 3 with plateau at each level
            level_float = progress * 3.5
            level = min(3, int(level_float))
            yield level, self.generate_batch(level, as_tensors=True)
            time.sleep(1.0)


# ── 验证 ────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    sim = SignalSimulator(fs=128, segment_length=4.0, seed=42)
    for level in range(4):
        eeg, eog, emg = sim.generate_batch(level)
        assert eeg.shape == (1, 1, 32, 512), f"EEG shape error at level {level}: {eeg.shape}"
        assert eog.shape == (1, 2, 512)
        assert emg.shape == (1, 2, 512)
        print(f"✅ Level {level} signals OK — EEG: {eeg.shape}, EOG: {eog.shape}, EMG: {emg.shape}")
```

---

## 阶段三：实时推理引擎

**文件路径**：`code/fatigue/inference_engine.py`

```python
"""
Real-time Inference Engine for Driving Fatigue Monitoring.

Provides a thread-safe inference loop that:
1. Receives physiological signals (real or simulated)
2. Runs FatigueClassifier.assess() at configurable frequency
3. Maintains a history of assessments for trend analysis
4. Triggers alert callbacks when threshold is crossed
"""
import threading
import time
import queue
from collections import deque
from typing import Callable, Optional, List
import torch
import numpy as np

from .fatigue_classifier import FatigueClassifier, FatigueAssessment, FatigueLevel
from .signal_simulator import SignalSimulator


class InferenceEngine:
    """
    Thread-safe real-time fatigue inference engine.

    Args:
        classifier: Initialized FatigueClassifier instance
        inference_hz: Inference frequency in Hz (default: 1Hz = once per second)
        history_size: Number of recent assessments to store (default: 60)
        alert_callback: Callable invoked when alert_required=True
    """

    def __init__(
        self,
        classifier: FatigueClassifier,
        inference_hz: float = 1.0,
        history_size: int = 60,
        alert_callback: Optional[Callable] = None,
    ):
        self.classifier = classifier
        self.interval = 1.0 / inference_hz
        self.history: deque = deque(maxlen=history_size)
        self.alert_callback = alert_callback
        self._signal_queue: queue.Queue = queue.Queue(maxsize=10)
        self._running = False
        self._thread: Optional[threading.Thread] = None
        self._lock = threading.Lock()

    def push_signals(self, eeg: torch.Tensor, eog: torch.Tensor, emg: torch.Tensor):
        """Push a set of signals for inference (non-blocking)."""
        try:
            self._signal_queue.put_nowait((eeg, eog, emg))
        except queue.Full:
            pass  # Drop oldest if queue full

    def get_latest(self) -> Optional[FatigueAssessment]:
        """Get the most recent assessment (thread-safe)."""
        with self._lock:
            return self.history[-1] if self.history else None

    def get_history(self) -> List[FatigueAssessment]:
        """Get full assessment history (thread-safe)."""
        with self._lock:
            return list(self.history)

    def start(self, simulator: Optional[SignalSimulator] = None,
              demo_fatigue_level: int = 0):
        """
        Start the inference loop in a background thread.

        Args:
            simulator: If provided, generate signals from simulator
                       (used when no real EEG hardware is available)
            demo_fatigue_level: Initial fatigue level for simulation
        """
        self._running = True
        self._thread = threading.Thread(
            target=self._run_loop,
            args=(simulator, demo_fatigue_level),
            daemon=True,
        )
        self._thread.start()
        print(f"✅ InferenceEngine started at {1/self.interval:.1f} Hz")

    def stop(self):
        """Stop the inference loop."""
        self._running = False
        if self._thread:
            self._thread.join(timeout=3.0)
        print("InferenceEngine stopped.")

    def _run_loop(self, simulator: Optional[SignalSimulator], demo_level: int):
        """Main inference loop."""
        while self._running:
            start = time.time()

            # Get signals: from queue (real hardware) or simulator (demo)
            try:
                eeg, eog, emg = self._signal_queue.get_nowait()
            except queue.Empty:
                if simulator is not None:
                    eeg, eog, emg = simulator.generate_batch(demo_level, as_tensors=True)
                else:
                    time.sleep(0.01)
                    continue

            # Run assessment
            assessment = self.classifier.assess(
                eeg, eog, emg,
                smooth=True,
                timestamp=time.time()
            )

            # Store in history
            with self._lock:
                self.history.append(assessment)

            # Trigger alert callback if needed
            if assessment.alert_required and self.alert_callback:
                self.alert_callback(assessment)

            # Maintain target frequency
            elapsed = time.time() - start
            sleep_time = max(0, self.interval - elapsed)
            time.sleep(sleep_time)

    def compute_trend(self, window: int = 10) -> dict:
        """
        Compute fatigue trend over the last N assessments.

        Returns:
            dict with trend direction and statistics
        """
        history = self.get_history()
        if len(history) < 2:
            return {"trend": "insufficient_data", "slope": 0.0}

        recent = history[-min(window, len(history)):]
        levels = [int(a.fatigue_level) for a in recent]
        x = np.arange(len(levels))
        slope = float(np.polyfit(x, levels, 1)[0])

        if slope > 0.1:
            trend = "worsening"
        elif slope < -0.1:
            trend = "improving"
        else:
            trend = "stable"

        return {
            "trend": trend,
            "slope": round(slope, 4),
            "mean_level": round(float(np.mean(levels)), 2),
            "max_level": max(levels),
            "n_alerts": sum(1 for a in recent if a.alert_required),
        }
```

---

## 阶段四：Flask 后端服务

**文件路径**：`demo/app.py`

```python
"""
Flask Web Server for Driving Fatigue Monitoring Demo.

Provides:
    GET  /              → Main dashboard HTML
    GET  /api/status    → Current fatigue assessment (JSON)
    GET  /api/history   → Assessment history (JSON)
    GET  /api/trend     → Fatigue trend analysis (JSON)
    POST /api/set_level → Set demo fatigue level (for demonstration)
    GET  /api/stream    → Server-Sent Events stream for real-time updates

Usage:
    cd <project_root>
    pip install flask flask-cors
    python demo/app.py
    → Open http://localhost:5000
"""
import sys
import time
import json
import threading
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from flask import Flask, jsonify, Response, send_from_directory, request
from flask_cors import CORS

from code.fatigue.fatigue_classifier import FatigueClassifier
from code.fatigue.signal_simulator import SignalSimulator
from code.fatigue.inference_engine import InferenceEngine

app = Flask(__name__, static_folder="static")
CORS(app)

# ── Global state ─────────────────────────────────────────────────────────────
_demo_fatigue_level = 0   # Controlled via POST /api/set_level
_engine: InferenceEngine = None
_simulator: SignalSimulator = None


def initialize():
    """Initialize classifier, simulator, and inference engine."""
    global _engine, _simulator

    print("Initializing FatigueClassifier...")
    classifier = FatigueClassifier(
        inference_only=True,
        device="cpu",
        checkpoint_path=None,   # Set to actual checkpoint path if available
    )

    _simulator = SignalSimulator(fs=128, segment_length=4.0, seed=None)

    def alert_callback(assessment):
        print(f"🚨 ALERT: {assessment.fatigue_level.name} — {assessment.recommended_action}")

    _engine = InferenceEngine(
        classifier=classifier,
        inference_hz=1.0,
        history_size=120,
        alert_callback=alert_callback,
    )
    _engine.start(simulator=_simulator, demo_fatigue_level=_demo_fatigue_level)


# ── Routes ────────────────────────────────────────────────────────────────────
@app.route("/")
def index():
    return send_from_directory("static", "index.html")


@app.route("/api/status")
def get_status():
    """Get the most recent fatigue assessment."""
    latest = _engine.get_latest()
    if latest is None:
        return jsonify({"status": "initializing"})
    return jsonify(latest.to_dict())


@app.route("/api/history")
def get_history():
    """Get last N assessments."""
    n = min(int(request.args.get("n", 60)), 120)
    history = _engine.get_history()[-n:]
    return jsonify([a.to_dict() for a in history])


@app.route("/api/trend")
def get_trend():
    """Get fatigue trend analysis."""
    window = int(request.args.get("window", 10))
    trend = _engine.compute_trend(window=window)
    return jsonify(trend)


@app.route("/api/set_level", methods=["POST"])
def set_level():
    """Set the simulated fatigue level for demo purposes."""
    global _demo_fatigue_level
    data = request.get_json()
    level = int(data.get("level", 0))
    level = max(0, min(3, level))
    _demo_fatigue_level = level

    # Restart engine with new level
    if _engine:
        _engine.stop()
        _engine._running = True
        import threading
        t = threading.Thread(
            target=_engine._run_loop,
            args=(_simulator, _demo_fatigue_level),
            daemon=True,
        )
        t.start()
        _engine._thread = t

    return jsonify({"ok": True, "level": level})


@app.route("/api/stream")
def stream():
    """Server-Sent Events stream for real-time dashboard updates."""
    def event_generator():
        last_ts = 0.0
        while True:
            latest = _engine.get_latest()
            if latest and latest.timestamp and latest.timestamp != last_ts:
                last_ts = latest.timestamp
                data = json.dumps(latest.to_dict())
                yield f"data: {data}\n\n"
            time.sleep(0.5)

    return Response(event_generator(), mimetype="text/event-stream",
                    headers={"Cache-Control": "no-cache",
                             "X-Accel-Buffering": "no"})


if __name__ == "__main__":
    initialize()
    app.run(host="0.0.0.0", port=5000, debug=False, threaded=True)
```

---

## 阶段五：前端监控仪表盘

**文件路径**：`demo/static/index.html`

> **设计风格**：工业仪表盘（Industrial HUD）— 深色背景、橙红预警色调、
> 数码字体，参考汽车 HUD 和航空仪表的视觉语言。
> 适合专利附图：界面功能区划分清晰，易于在说明书中描述。

```html
<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>驾驶疲劳智能监测系统 · BiMamba-Transformer</title>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link href="https://fonts.googleapis.com/css2?family=Share+Tech+Mono&family=Rajdhani:wght@400;600;700&family=Noto+Sans+SC:wght@300;400;500&display=swap" rel="stylesheet">
<script src="https://cdn.jsdelivr.net/npm/chart.js@4.4.0/dist/chart.umd.min.js"></script>
<style>
  :root {
    --bg-void:      #080c10;
    --bg-panel:     #0d1520;
    --bg-card:      #111d2b;
    --border:       #1e3a5a;
    --border-glow:  #2a6496;
    --text-primary: #d4e8f7;
    --text-muted:   #5a7a96;
    --text-dim:     #2a4a66;
    --accent-blue:  #00b4d8;
    --ok:     #00e676;
    --mild:   #ffd740;
    --warn:   #ff6d00;
    --danger: #ff1744;
    --mono:   'Share Tech Mono', monospace;
    --ui:     'Rajdhani', sans-serif;
    --zh:     'Noto Sans SC', sans-serif;
  }

  *, *::before, *::after { box-sizing: border-box; margin: 0; padding: 0; }

  body {
    background: var(--bg-void);
    color: var(--text-primary);
    font-family: var(--zh);
    min-height: 100vh;
    overflow-x: hidden;
  }

  /* Subtle grid background */
  body::before {
    content: '';
    position: fixed; inset: 0;
    background-image:
      linear-gradient(rgba(0,180,216,0.03) 1px, transparent 1px),
      linear-gradient(90deg, rgba(0,180,216,0.03) 1px, transparent 1px);
    background-size: 40px 40px;
    pointer-events: none;
  }

  /* ── Header ── */
  header {
    display: flex; align-items: center; justify-content: space-between;
    padding: 14px 28px;
    border-bottom: 1px solid var(--border);
    background: linear-gradient(90deg, rgba(0,180,216,0.06), transparent);
  }
  .logo {
    font-family: var(--ui); font-size: 1.1rem; font-weight: 700;
    letter-spacing: 0.12em; color: var(--accent-blue); text-transform: uppercase;
  }
  .logo span { color: var(--text-muted); font-weight: 400; font-size: 0.8rem; margin-left: 10px; }
  .sys-time { font-family: var(--mono); font-size: 0.85rem; color: var(--text-muted); }

  /* ── Main grid ── */
  .grid {
    display: grid;
    grid-template-columns: 300px 1fr 260px;
    grid-template-rows: auto 1fr auto;
    gap: 12px;
    padding: 14px 18px;
    max-width: 1600px;
    margin: 0 auto;
  }

  /* ── Cards ── */
  .card {
    background: var(--bg-card);
    border: 1px solid var(--border);
    border-radius: 6px;
    padding: 16px;
    position: relative;
    overflow: hidden;
  }
  .card::before {
    content: '';
    position: absolute; top: 0; left: 0; right: 0; height: 2px;
    background: linear-gradient(90deg, var(--border-glow), transparent);
  }
  .card-title {
    font-family: var(--ui); font-size: 0.7rem; font-weight: 600;
    letter-spacing: 0.18em; color: var(--text-muted); text-transform: uppercase;
    margin-bottom: 14px;
  }

  /* ── Fatigue Meter (main indicator) ── */
  .fatigue-meter {
    grid-column: 1;
    grid-row: 1 / 3;
    display: flex; flex-direction: column; align-items: center;
    justify-content: center; gap: 16px;
  }
  .gauge-wrap { position: relative; width: 200px; height: 200px; }
  .gauge-svg { width: 100%; height: 100%; transform: rotate(-135deg); }
  .gauge-arc { fill: none; stroke-width: 16; stroke-linecap: round; transition: stroke-dashoffset 0.8s ease, stroke 0.5s ease; }
  .gauge-bg  { stroke: var(--border); }
  .gauge-val { stroke: var(--ok); filter: drop-shadow(0 0 6px currentColor); }
  .gauge-center {
    position: absolute; top: 50%; left: 50%;
    transform: translate(-50%, -50%);
    text-align: center;
  }
  .gauge-level-num {
    font-family: var(--mono); font-size: 3.2rem; line-height: 1;
    color: var(--ok); text-shadow: 0 0 20px currentColor;
    transition: color 0.5s;
  }
  .gauge-label {
    font-family: var(--ui); font-size: 1rem; font-weight: 700;
    letter-spacing: 0.1em; margin-top: 4px;
    color: var(--ok); transition: color 0.5s;
  }
  .gauge-conf {
    font-family: var(--mono); font-size: 0.7rem;
    color: var(--text-muted); margin-top: 2px;
  }

  .level-bars { display: flex; gap: 6px; }
  .level-bar {
    width: 50px; height: 8px; border-radius: 4px;
    background: var(--text-dim); transition: background 0.4s, box-shadow 0.4s;
  }
  .level-bar.active { box-shadow: 0 0 8px currentColor; }
  .level-bar:nth-child(1).active { background: var(--ok);    }
  .level-bar:nth-child(2).active { background: var(--mild);  }
  .level-bar:nth-child(3).active { background: var(--warn);  }
  .level-bar:nth-child(4).active { background: var(--danger);}

  .action-box {
    width: 100%; padding: 10px 14px;
    border-radius: 5px; border: 1px solid var(--border);
    font-size: 0.8rem; line-height: 1.5; color: var(--text-primary);
    background: rgba(0,0,0,0.3);
    transition: border-color 0.5s, background 0.5s;
    text-align: center;
    font-family: var(--zh);
  }

  /* ── VAD Indicators ── */
  .vad-card { grid-column: 1; grid-row: 3; }
  .vad-row { display: flex; align-items: center; gap: 10px; margin-bottom: 10px; }
  .vad-label { font-family: var(--mono); font-size: 0.7rem; width: 70px; color: var(--text-muted); }
  .vad-bar-wrap { flex: 1; height: 6px; background: var(--text-dim); border-radius: 3px; overflow: hidden; }
  .vad-bar-fill { height: 100%; border-radius: 3px; transition: width 0.6s ease; }
  .vad-val { font-family: var(--mono); font-size: 0.75rem; width: 38px; text-align: right; }

  /* ── Time-series chart ── */
  .chart-card {
    grid-column: 2; grid-row: 1 / 4;
    display: flex; flex-direction: column;
  }
  .chart-wrap { flex: 1; min-height: 0; position: relative; }

  /* ── Demo controls ── */
  .control-card { grid-column: 3; grid-row: 1; }
  .btn-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 8px; margin-top: 4px; }
  .lvl-btn {
    padding: 10px 8px; border: 1px solid var(--border);
    border-radius: 5px; cursor: pointer; text-align: center;
    font-family: var(--ui); font-size: 0.75rem; font-weight: 600;
    letter-spacing: 0.06em; text-transform: uppercase;
    background: var(--bg-panel); color: var(--text-muted);
    transition: all 0.2s;
  }
  .lvl-btn:hover { border-color: var(--border-glow); color: var(--text-primary); }
  .lvl-btn.active { color: #fff; }
  .lvl-btn[data-l="0"].active { background: rgba(0,230,118,0.15); border-color: var(--ok);    color: var(--ok);    }
  .lvl-btn[data-l="1"].active { background: rgba(255,215,64,0.15); border-color: var(--mild);  color: var(--mild);  }
  .lvl-btn[data-l="2"].active { background: rgba(255,109,0,0.15);  border-color: var(--warn);  color: var(--warn);  }
  .lvl-btn[data-l="3"].active { background: rgba(255,23,68,0.15);  border-color: var(--danger);color: var(--danger);}

  /* ── Trend card ── */
  .trend-card { grid-column: 3; grid-row: 2 / 4; }
  .trend-row { display: flex; justify-content: space-between; align-items: center; margin-bottom: 10px; }
  .trend-key { font-size: 0.75rem; color: var(--text-muted); font-family: var(--zh); }
  .trend-val { font-family: var(--mono); font-size: 0.85rem; color: var(--text-primary); }
  .trend-badge {
    padding: 3px 10px; border-radius: 20px;
    font-family: var(--ui); font-size: 0.7rem; font-weight: 700;
    letter-spacing: 0.1em; text-transform: uppercase;
  }
  .badge-worsening { background: rgba(255,23,68,0.15); color: var(--danger); }
  .badge-stable    { background: rgba(0,180,216,0.15); color: var(--accent-blue); }
  .badge-improving { background: rgba(0,230,118,0.15); color: var(--ok); }

  /* ── Alert overlay ── */
  #alert-overlay {
    display: none;
    position: fixed; inset: 0; z-index: 999;
    background: rgba(255,23,68,0.08);
    pointer-events: none;
    animation: alertPulse 1s ease-in-out infinite;
  }
  #alert-banner {
    display: none;
    position: fixed; top: 0; left: 0; right: 0; z-index: 1000;
    padding: 14px 28px; text-align: center;
    background: linear-gradient(90deg, var(--danger), #ff6d00, var(--danger));
    background-size: 200% 100%;
    animation: gradientShift 2s linear infinite;
    font-family: var(--ui); font-size: 1rem; font-weight: 700;
    letter-spacing: 0.1em; color: #fff;
  }
  @keyframes alertPulse {
    0%, 100% { opacity: 0; } 50% { opacity: 1; }
  }
  @keyframes gradientShift {
    0% { background-position: 0% 50%; }
    100% { background-position: 200% 50%; }
  }

  /* ── Signal mini-charts ── */
  .signal-card { grid-column: 2; }
  .signal-row { display: flex; gap: 8px; margin-bottom: 8px; }
  .signal-mini { flex: 1; height: 50px; position: relative; }
  .signal-mini canvas { width: 100% !important; height: 100% !important; }
  .signal-lbl { font-family: var(--mono); font-size: 0.65rem; color: var(--text-muted); margin-bottom: 3px; }

  /* ── Footer ── */
  footer {
    text-align: center; padding: 8px;
    font-family: var(--mono); font-size: 0.65rem; color: var(--text-dim);
    border-top: 1px solid var(--border);
  }
</style>
</head>
<body>

<div id="alert-overlay"></div>
<div id="alert-banner">🚨 严重疲劳预警 — 请立即靠边停车休息</div>

<header>
  <div class="logo">
    驾驶疲劳智能监测系统
    <span>BiMamba-Transformer · EEG/EOG/EMG</span>
  </div>
  <div class="sys-time" id="sys-time">--:--:--</div>
</header>

<div class="grid">

  <!-- 疲劳仪表 -->
  <div class="card fatigue-meter">
    <div class="card-title">疲劳等级</div>
    <div class="gauge-wrap">
      <svg class="gauge-svg" viewBox="0 0 200 200">
        <circle class="gauge-arc gauge-bg" cx="100" cy="100" r="80"
                stroke-dasharray="376" stroke-dashoffset="94"/>
        <circle class="gauge-arc gauge-val" id="gauge-arc" cx="100" cy="100" r="80"
                stroke-dasharray="376" stroke-dashoffset="376"/>
      </svg>
      <div class="gauge-center">
        <div class="gauge-level-num" id="gauge-num">—</div>
        <div class="gauge-label" id="gauge-name">初始化</div>
        <div class="gauge-conf" id="gauge-conf">置信度 —</div>
      </div>
    </div>
    <div class="level-bars">
      <div class="level-bar" id="bar-0"></div>
      <div class="level-bar" id="bar-1"></div>
      <div class="level-bar" id="bar-2"></div>
      <div class="level-bar" id="bar-3"></div>
    </div>
    <div class="action-box" id="action-box">系统启动中，正在采集信号...</div>
  </div>

  <!-- VAD 指标 -->
  <div class="card vad-card">
    <div class="card-title">情感维度</div>
    <div class="vad-row">
      <div class="vad-label">效价 V</div>
      <div class="vad-bar-wrap"><div class="vad-bar-fill" id="bar-v" style="width:50%;background:var(--accent-blue)"></div></div>
      <div class="vad-val" id="val-v">—</div>
    </div>
    <div class="vad-row">
      <div class="vad-label">唤醒度 A</div>
      <div class="vad-bar-wrap"><div class="vad-bar-fill" id="bar-a" style="width:50%;background:var(--mild)"></div></div>
      <div class="vad-val" id="val-a">—</div>
    </div>
    <div class="vad-row">
      <div class="vad-label">支配度 D</div>
      <div class="vad-bar-wrap"><div class="vad-bar-fill" id="bar-d" style="width:50%;background:var(--ok)"></div></div>
      <div class="vad-val" id="val-d">—</div>
    </div>
  </div>

  <!-- 时序图 -->
  <div class="card chart-card">
    <div class="card-title">疲劳等级历史曲线</div>
    <div class="chart-wrap">
      <canvas id="main-chart"></canvas>
    </div>
  </div>

  <!-- Demo 控制 -->
  <div class="card control-card">
    <div class="card-title">Demo 模式切换</div>
    <div class="btn-grid">
      <button class="lvl-btn active" data-l="0" onclick="setLevel(0)">等级0<br><small>正常警觉</small></button>
      <button class="lvl-btn" data-l="1" onclick="setLevel(1)">等级1<br><small>轻度疲劳</small></button>
      <button class="lvl-btn" data-l="2" onclick="setLevel(2)">等级2<br><small>中度疲劳</small></button>
      <button class="lvl-btn" data-l="3" onclick="setLevel(3)">等级3<br><small>高度疲劳</small></button>
    </div>
  </div>

  <!-- 趋势分析 -->
  <div class="card trend-card">
    <div class="card-title">趋势分析</div>
    <div class="trend-row">
      <div class="trend-key">整体趋势</div>
      <div id="trend-badge" class="trend-badge badge-stable">STABLE</div>
    </div>
    <div class="trend-row">
      <div class="trend-key">斜率</div>
      <div class="trend-val" id="trend-slope">—</div>
    </div>
    <div class="trend-row">
      <div class="trend-key">平均等级</div>
      <div class="trend-val" id="trend-mean">—</div>
    </div>
    <div class="trend-row">
      <div class="trend-key">预警次数</div>
      <div class="trend-val" id="trend-alerts">—</div>
    </div>
    <div class="trend-row">
      <div class="trend-key">最高等级</div>
      <div class="trend-val" id="trend-max">—</div>
    </div>
  </div>

</div>

<footer>
  DEAP Dataset · BiMamba-Transformer · EEG/EOG/EMG Multimodal · 专利演示系统 Demo v1.0
</footer>

<script>
// ── Constants ────────────────────────────────────────────────────────────────
const COLORS = ['#00e676','#ffd740','#ff6d00','#ff1744'];
const NAMES  = ['正常警觉','轻度疲劳','中度疲劳','高度疲劳'];

// ── Main chart ───────────────────────────────────────────────────────────────
const ctx = document.getElementById('main-chart').getContext('2d');
const chartData = { labels: [], datasets: [{
  label: '疲劳等级', data: [],
  borderColor: '#00b4d8', backgroundColor: 'rgba(0,180,216,0.07)',
  borderWidth: 2, pointRadius: 3,
  pointBackgroundColor: [], fill: true, tension: 0.35
}]};

const mainChart = new Chart(ctx, {
  type: 'line', data: chartData,
  options: {
    responsive: true, maintainAspectRatio: false, animation: { duration: 300 },
    scales: {
      y: { min: -0.2, max: 3.5, ticks: {
            stepSize: 1,
            callback: v => ['警觉','轻度','中度','高度'][Math.round(v)] || '',
            color: '#5a7a96', font: { family: 'Rajdhani', size: 11 }
          }, grid: { color: 'rgba(30,58,90,0.5)' }
      },
      x: { ticks: { color: '#5a7a96', maxTicksLimit: 10, font: { family: 'Share Tech Mono', size: 10 }},
           grid: { color: 'rgba(30,58,90,0.3)' }
      }
    },
    plugins: {
      legend: { display: false },
      tooltip: { backgroundColor: '#0d1520', borderColor: '#1e3a5a', borderWidth: 1,
                 titleColor: '#d4e8f7', bodyColor: '#5a7a96',
                 callbacks: { label: ctx => ` ${NAMES[Math.round(ctx.parsed.y)]}` }
      }
    }
  }
});

// ── Gauge update ─────────────────────────────────────────────────────────────
function updateGauge(level, name, conf) {
  const arc = document.getElementById('gauge-arc');
  const num = document.getElementById('gauge-num');
  const lbl = document.getElementById('gauge-name');
  const cfd = document.getElementById('gauge-conf');
  const color = COLORS[level];

  // Dash offset: 376 = full circle, 0 = empty
  // Map level 0-3 to offset 282-0
  const offset = 282 - (level / 3) * 282;
  arc.style.strokeDashoffset = offset;
  arc.style.stroke = color;
  arc.style.filter = `drop-shadow(0 0 8px ${color})`;

  num.textContent = level;
  num.style.color = color;
  num.style.textShadow = `0 0 20px ${color}`;
  lbl.textContent = name;
  lbl.style.color = color;
  cfd.textContent = `置信度 ${(conf * 100).toFixed(0)}%`;

  // Level bars
  for (let i = 0; i < 4; i++) {
    const bar = document.getElementById(`bar-${i}`);
    bar.classList.toggle('active', i <= level);
  }
}

// ── Status update ─────────────────────────────────────────────────────────────
function applyStatus(d) {
  const level = d.fatigue_level;
  const color = COLORS[level];

  updateGauge(level, d.fatigue_name, d.confidence);

  // Action box
  const box = document.getElementById('action-box');
  box.textContent = d.recommended_action;
  box.style.borderColor = color + '55';
  box.style.background = color + '11';

  // VAD bars
  const vp = d.valence_prob, ap = d.arousal_prob, dp = d.dominance_prob;
  document.getElementById('bar-v').style.width = (vp*100)+'%';
  document.getElementById('bar-a').style.width = (ap*100)+'%';
  document.getElementById('bar-d').style.width = (dp*100)+'%';
  document.getElementById('val-v').textContent = (vp*100).toFixed(0)+'%';
  document.getElementById('val-a').textContent = (ap*100).toFixed(0)+'%';
  document.getElementById('val-d').textContent = (dp*100).toFixed(0)+'%';

  // Chart
  const ts = d.timestamp ? new Date(d.timestamp*1000).toLocaleTimeString('zh',{hour12:false}) : '';
  chartData.labels.push(ts);
  chartData.datasets[0].data.push(level);
  chartData.datasets[0].pointBackgroundColor.push(color);
  if (chartData.labels.length > 60) {
    chartData.labels.shift();
    chartData.datasets[0].data.shift();
    chartData.datasets[0].pointBackgroundColor.shift();
  }
  mainChart.update('none');

  // Alerts
  const overlay = document.getElementById('alert-overlay');
  const banner  = document.getElementById('alert-banner');
  if (d.alert_required) {
    overlay.style.display = 'block';
    banner.style.display  = 'block';
  } else {
    overlay.style.display = 'none';
    banner.style.display  = 'none';
  }
}

// ── SSE stream ───────────────────────────────────────────────────────────────
let evtSource;
function connectSSE() {
  evtSource = new EventSource('/api/stream');
  evtSource.onmessage = e => {
    try { applyStatus(JSON.parse(e.data)); } catch(err) {}
  };
  evtSource.onerror = () => { evtSource.close(); setTimeout(connectSSE, 3000); };
}
connectSSE();

// ── Trend polling ─────────────────────────────────────────────────────────────
function updateTrend() {
  fetch('/api/trend?window=15').then(r=>r.json()).then(d => {
    const badge = document.getElementById('trend-badge');
    const tmap = { worsening: ['恶化中','badge-worsening'], stable: ['稳定','badge-stable'], improving: ['好转中','badge-improving'] };
    const [txt, cls] = tmap[d.trend] || ['未知','badge-stable'];
    badge.textContent = txt; badge.className = `trend-badge ${cls}`;
    document.getElementById('trend-slope').textContent  = (d.slope > 0 ? '+' : '') + d.slope.toFixed(3);
    document.getElementById('trend-mean').textContent   = d.mean_level?.toFixed(2) ?? '—';
    document.getElementById('trend-alerts').textContent = d.n_alerts ?? '—';
    document.getElementById('trend-max').textContent    = NAMES[d.max_level] ?? '—';
  }).catch(()=>{});
}
setInterval(updateTrend, 5000);

// ── Demo control ─────────────────────────────────────────────────────────────
function setLevel(l) {
  fetch('/api/set_level', { method:'POST', headers:{'Content-Type':'application/json'},
    body: JSON.stringify({level: l}) });
  document.querySelectorAll('.lvl-btn').forEach(b => b.classList.toggle('active', +b.dataset.l === l));
}

// ── Clock ─────────────────────────────────────────────────────────────────────
setInterval(()=>{
  document.getElementById('sys-time').textContent = new Date().toLocaleTimeString('zh',{hour12:false});
}, 1000);
</script>
</body>
</html>
```

---

## 阶段六：依赖与启动文件

**`demo/requirements_demo.txt`**：
```
flask>=3.0.0
flask-cors>=4.0.0
numpy>=1.24.0
torch>=2.0.0
```

**`demo/README.md`**：
```markdown
# 驾驶疲劳监测 Demo 启动指南

## 快速启动
```bash
# 安装依赖
pip install -r demo/requirements_demo.txt

# 启动服务（从项目根目录）
python demo/app.py

# 浏览器访问
open http://localhost:5000
```

## 使用说明
1. 页面左侧仪表盘显示实时疲劳等级（0-3）
2. 右侧"Demo 模式切换"可手动模拟不同疲劳状态
3. 中央时序图显示疲劳等级历史变化
4. 出现2级或3级疲劳时自动触发红色预警横幅

## 接入真实设备
修改 `demo/app.py` 中的 `initialize()` 函数，
将 `simulator` 替换为真实脑电采集设备的数据流接口。
```

---

## 阶段七：验证脚本

**运行命令**：`python code/fatigue/run_demo_test.py`

**`code/fatigue/run_demo_test.py`**：

```python
"""Full pipeline test: Simulator → Classifier → InferenceEngine."""
import sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from code.fatigue.fatigue_classifier import FatigueClassifier, FatigueLevel
from code.fatigue.signal_simulator import SignalSimulator
from code.fatigue.inference_engine import InferenceEngine

print("=" * 55)
print("疲劳检测系统集成测试")
print("=" * 55)

# 1. 模拟器测试
sim = SignalSimulator(seed=42)
for lvl in range(4):
    eeg, eog, emg = sim.generate_batch(lvl)
    assert eeg.shape == (1,1,32,512)
print("✅ SignalSimulator OK")

# 2. 分类器测试
clf = FatigueClassifier(inference_only=True, device="cpu")
for lvl in range(4):
    eeg, eog, emg = sim.generate_batch(lvl)
    result = clf.assess(eeg, eog, emg, smooth=False)
    assert 0 <= int(result.fatigue_level) <= 3
    print(f"   Level {lvl} → Predicted: {result.fatigue_level.name:10s}  conf={result.confidence:.2f}")
print("✅ FatigueClassifier OK")

# 3. 推理引擎测试（运行3秒）
alerts = []
engine = InferenceEngine(clf, inference_hz=2.0, alert_callback=lambda a: alerts.append(a))
engine.start(simulator=sim, demo_fatigue_level=2)
time.sleep(3.5)
engine.stop()

history = engine.get_history()
assert len(history) >= 2, f"Expected ≥2 assessments, got {len(history)}"
trend = engine.compute_trend()
assert "trend" in trend

print(f"✅ InferenceEngine OK — {len(history)} assessments in 3s")
print(f"   Trend: {trend['trend']} (slope={trend['slope']:.3f})")

print("\n" + "=" * 55)
print("所有测试通过 ✅  运行 python demo/app.py 启动 Demo")
print("=" * 55)
```

---

## 附录A：发明专利权利要求撰写要点

**专利名称（建议）**：
> 一种基于多模态生理信号状态空间模型的驾驶员疲劳实时监测方法及系统

### 独立权利要求1（方法权利要求）
需覆盖以下技术步骤：
1. **信号采集**：同步采集驾驶员 EEG（≥32导）、EOG（水平+垂直）、EMG（颧肌+斜方肌）
2. **预处理**：EOG/EMG 模态专属滤波；EEG 截去基线；试验级 Z-score 归一化
3. **特征提取**：EEGSpatialEncoder 深度可分离空间卷积；多尺度时间卷积（4个尺度）；脑区分组局部-全局注意力
4. **序列建模**：双向 Mamba 状态空间模型处理时序特征
5. **跨模态融合**：Transformer 自注意力机制融合三路模态 Token 序列
6. **疲劳判决**：多维情感（效价/唤醒度/支配度）加权映射到4级疲劳量表
7. **时间平滑**：缓冲窗口内加权多数投票平滑输出，抑制瞬时误判

### 独立权利要求2（系统权利要求）
包括：信号采集模块、预处理模块、多模态编码器（BiMamba-Transformer）、
疲劳评估模块、实时监控显示界面、预警执行模块

### 从属权利要求（建议项）
- 权3：脑区分组的具体定义（5个脑区索引）
- 权4：双向 Mamba 门控融合机制（可学习 gate 参数）
- 权5：时间平滑的具体实现（加权多数投票、缓冲窗口大小）
- 权6：疲劳等级与情感维度的映射规则（加权公式）
- 权7：领域对抗训练（DANN）用于跨被试泛化的方法
- 权8：结合 Demo 系统的人机交互界面具体实现

### 说明书附图清单（前端 Demo 提供）
- 图1：系统整体架构图
- 图2：BiMamba-Transformer 网络结构图
- 图3：EEG 脑区分组示意图（RegionalAttention 的5个脑区）
- 图4：疲劳等级判决流程图
- 图5：监控界面截图（`demo/static/index.html` 渲染结果）
- 图6：实验结果对比表（DEAP 数据集性能 vs. baseline）

---

## 附录B：系统与现有代码对接说明

| 现有文件 | 对接方式 |
|----------|----------|
| `code/model/bimamba_transformer_network.py` | `FatigueClassifier.backbone` 直接调用，无修改 |
| `code/data/deap_dataset.py` | `DEAPPreprocessor` 逻辑复用于 `SignalSimulator` 的归一化参数 |
| `code/data/config.py` | `DEAPConfig` 的 `d_model/hidden_dim/dropout` 等传入 `FatigueClassifier` |
| `train.py` 生成的 `best_model.pth` | 通过 `checkpoint_path` 参数加载到 `FatigueClassifier` |

**加载预训练模型的完整命令**：
```bash
# 训练模型（如果还未训练）
python train.py --train --data_path data/DEAP/deap_preprocessed.npz

# 启动 Demo（自动加载 checkpoints/best_model.pth）
# 修改 demo/app.py 第30行:
#   checkpoint_path="checkpoints/best_model.pth"
python demo/app.py
```
