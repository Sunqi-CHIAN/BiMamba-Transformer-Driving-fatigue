"""
Full pipeline integration test: Config → Simulator → Classifier → AlertManager → InferenceEngine.

Verifies all modules work together correctly, including the improvements:
    1. FatigueConfig syncs with DEAPConfig
    2. Signal simulator z-score normalization
    3. AlertManager cooldown mechanism
    4. InferenceEngine thread-safe level switching
"""
import sys
import time
import logging
from pathlib import Path

_project_root = str(Path(__file__).parent.parent.parent)
if _project_root not in sys.path:
    sys.path.insert(0, _project_root)

from code.fatigue.fatigue_config import FatigueConfig, DEAPConfig
from code.fatigue.fatigue_classifier import FatigueClassifier, FatigueLevel
from code.fatigue.signal_simulator import SignalSimulator
from code.fatigue.alert_system import AlertManager, AlertType
from code.fatigue.inference_engine import InferenceEngine

import torch

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(name)s | %(levelname)s | %(message)s",
    datefmt="%H:%M:%S",
)

# Auto-detect device (BiMamba requires CUDA for causal_conv1d)
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

print("=" * 60)
print("  智能驾驶疲劳检测系统 — 集成测试")
print("=" * 60)
print(f"  Device: {DEVICE}")


# ═══════════════════════════════════════════════════════════════
# Test 1: FatigueConfig ← DEAPConfig synchronization
# ═══════════════════════════════════════════════════════════════
print("\n[1/6] FatigueConfig 参数同步测试...")
cfg = FatigueConfig()
deap = DEAPConfig()

assert cfg.d_model == deap.d_model, f"d_model mismatch: {cfg.d_model} vs {deap.d_model}"
assert cfg.dropout == deap.dropout, f"dropout mismatch: {cfg.dropout} vs {deap.dropout}"
assert cfg.hidden_dim == deap.hidden_dim, f"hidden_dim mismatch"
assert cfg.n_tokens == deap.n_tokens, f"n_tokens mismatch"
assert cfg.eeg_layers == deap.eeg_layers, f"eeg_layers mismatch"
assert cfg.peripheral_layers == deap.peripheral_layers, f"peripheral_layers mismatch"
print(f"   backbone_config = {cfg.backbone_config}")
print("✅ FatigueConfig 与 DEAPConfig 完全同步")


# ═══════════════════════════════════════════════════════════════
# Test 2: SignalSimulator z-score normalization
# ═══════════════════════════════════════════════════════════════
print("\n[2/6] 信号模拟器 z-score 归一化测试...")
sim = SignalSimulator(config=cfg, seed=42)
n = cfg.n_samples

for level in range(4):
    eeg, eog, emg = sim.generate_batch(level)
    assert eeg.shape == (1, 1, 32, n), f"EEG shape error at level {level}"
    assert eog.shape == (1, 2, n), f"EOG shape error at level {level}"
    assert emg.shape == (1, 2, n), f"EMG shape error at level {level}"

    # Verify z-score distribution for ALL modalities
    for name, tensor, channels in [("EEG", eeg, 32), ("EOG", eog, 2), ("EMG", emg, 2)]:
        data = tensor.numpy().squeeze()
        if data.ndim == 1:
            data = data.reshape(1, -1)
        for ch in range(channels):
            mean = abs(data[ch].mean())
            std = data[ch].std()
            assert mean < 0.15, f"{name} ch{ch} level{level}: mean={mean:.3f} too large"
            assert 0.5 < std < 1.5, f"{name} ch{ch} level{level}: std={std:.3f} not ≈ 1"

    print(f"   Level {level} — EEG:{eeg.shape} EOG:{eog.shape} EMG:{emg.shape} ✓")

print("✅ 所有模态 z-score 归一化验证通过")


# ═══════════════════════════════════════════════════════════════
# Test 3: FatigueClassifier
# ═══════════════════════════════════════════════════════════════
print("\n[3/6] 疲劳分类器测试...")
clf = FatigueClassifier(config=cfg, inference_only=True, device=DEVICE)

for level in range(4):
    eeg, eog, emg = sim.generate_batch(level)
    result = clf.assess(eeg, eog, emg, smooth=False)
    assert 0 <= int(result.fatigue_level) <= 3
    assert 0.0 <= result.confidence <= 1.0
    assert isinstance(result.alert_required, bool)
    print(f"   Input level {level} → Predicted: {result.fatigue_level.name:10s}  "
          f"conf={result.confidence:.2f}  V={result.valence_prob:.2f} "
          f"A={result.arousal_prob:.2f} D={result.dominance_prob:.2f}")

clf.reset_history()
print("✅ FatigueClassifier 功能正常")


# ═══════════════════════════════════════════════════════════════
# Test 4: AlertManager cooldown & escalation
# ═══════════════════════════════════════════════════════════════
print("\n[4/6] 预警管理器冷却/升级测试...")
alerts = []
mgr = AlertManager(config=cfg, on_alert=lambda e: alerts.append(e))

t = 1000.0

# ALERT state — no alert
mgr.evaluate(0, 0.9, timestamp=t)
assert len(alerts) == 0, "ALERT should not trigger"

# First MODERATE — should fire
mgr.evaluate(2, 0.8, timestamp=t + 1)
assert len(alerts) == 1 and alerts[-1].alert_type == AlertType.WARNING
print(f"   t+1s:   MODERATE → WARNING fired ✓")

# MODERATE within cooldown — should NOT fire
mgr.evaluate(2, 0.8, timestamp=t + 5)
assert len(alerts) == 1, "Cooldown should suppress"
print(f"   t+5s:   MODERATE → suppressed by cooldown ✓")

# SEVERE within escalation window — should fire (bypass cooldown)
mgr.evaluate(3, 0.9, timestamp=t + 10)
assert len(alerts) == 2 and alerts[-1].alert_type == AlertType.ESCALATION
print(f"   t+10s:  SEVERE → ESCALATION bypass ✓")

# Recovery to ALERT
mgr.evaluate(0, 0.95, timestamp=t + 20)
assert len(alerts) == 3 and alerts[-1].alert_type == AlertType.RECOVERY
print(f"   t+20s:  ALERT → RECOVERY notification ✓")

# MODERATE after cooldown expires (>30s)
mgr.evaluate(2, 0.7, timestamp=t + 200)
assert len(alerts) == 4
print(f"   t+200s: MODERATE → fires after cooldown expires ✓")

print(f"✅ AlertManager OK — {len(alerts)} events fired correctly")


# ═══════════════════════════════════════════════════════════════
# Test 5: InferenceEngine (run 3 seconds)
# ═══════════════════════════════════════════════════════════════
print("\n[5/6] 推理引擎测试 (3秒运行)...")
engine_alerts = []
clf2 = FatigueClassifier(config=cfg, inference_only=True, device=DEVICE)
sim2 = SignalSimulator(config=cfg, seed=None)

engine = InferenceEngine(
    classifier=clf2,
    config=cfg,
    alert_callback=lambda e: engine_alerts.append(e),
)
engine.start(signal_source=sim2, demo_fatigue_level=0)
time.sleep(1.5)

# Switch to MODERATE without restarting
engine.set_demo_level(2)
time.sleep(2.0)

engine.stop()

history = engine.get_history()
assert len(history) >= 2, f"Expected ≥2 assessments, got {len(history)}"
trend = engine.compute_trend()
assert "trend" in trend
assert "slope" in trend

print(f"   Assessments: {len(history)}")
print(f"   Trend: {trend['trend']} (slope={trend['slope']:.3f})")
print(f"   Mean level: {trend.get('mean_level', 'N/A')}")
print(f"   Alerts: {len(engine_alerts)}")
print(f"✅ InferenceEngine OK — set_demo_level() 无重启切换正常")


# ═══════════════════════════════════════════════════════════════
# Test 6: SignalSource interface
# ═══════════════════════════════════════════════════════════════
print("\n[6/6] SignalSource 抽象接口测试...")
sim3 = SignalSimulator(config=cfg, seed=42)
assert sim3.is_available() == True
sim3.set_level(3)
eeg, eog, emg = sim3.acquire()
assert eeg.shape == (1, 1, 32, n)
assert eog.shape == (1, 2, n)
assert emg.shape == (1, 2, n)
print(f"   acquire() shape: EEG={eeg.shape} EOG={eog.shape} EMG={emg.shape}")
print("✅ SignalSource 接口验证通过")


# ═══════════════════════════════════════════════════════════════
# Summary
# ═══════════════════════════════════════════════════════════════
print("\n" + "=" * 60)
print("  所有测试通过 ✅")
print("=" * 60)
print()
print("模块清单:")
print("  ├── fatigue_config.py      — 配置中心 (同步 DEAPConfig)")
print("  ├── fatigue_classifier.py  — 疲劳分类器 (规则映射 + FusionHead)")
print("  ├── signal_simulator.py    — 信号模拟器 (z-score, SignalSource)")
print("  ├── alert_system.py        — 预警管理 (冷却/升级/恢复)")
print("  └── inference_engine.py    — 推理引擎 (线程安全, set_demo_level)")
print()
print("下一步: 运行 python demo/app.py 启动前端 Demo")
print("=" * 60)
