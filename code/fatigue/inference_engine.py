"""
Real-time Inference Engine for Driving Fatigue Monitoring.

Provides a thread-safe inference loop that:
1. Receives physiological signals (real or simulated via SignalSource)
2. Runs FatigueClassifier.assess() at configurable frequency
3. Maintains a history of assessments for trend analysis
4. Integrates AlertManager for intelligent alert handling
"""
import logging
import threading
import time
import queue
from collections import deque
from typing import Callable, Optional, List
import torch
import numpy as np

from .fatigue_classifier import FatigueClassifier, FatigueAssessment, FatigueLevel
from .fatigue_config import FatigueConfig
from .signal_simulator import SignalSimulator, SignalSource
from .alert_system import AlertManager

logger = logging.getLogger("fatigue_system.engine")


class InferenceEngine:
    """
    Thread-safe real-time fatigue inference engine.

    Args:
        classifier: Initialized FatigueClassifier instance
        config: FatigueConfig instance
        alert_manager: Optional AlertManager instance (created automatically if None)
        alert_callback: Legacy callback for simple alert handling (used only
                        if alert_manager is not provided)
    """

    def __init__(
        self,
        classifier: FatigueClassifier,
        config: FatigueConfig = None,
        alert_manager: AlertManager = None,
        alert_callback: Optional[Callable] = None,
    ):
        self.config = config or FatigueConfig()
        self.classifier = classifier
        self.interval = 1.0 / self.config.inference_hz
        self.history: deque = deque(maxlen=self.config.history_size)

        # Alert management
        if alert_manager is not None:
            self.alert_manager = alert_manager
        elif alert_callback is not None:
            # Wrap legacy callback in an AlertManager
            self.alert_manager = AlertManager(
                config=self.config,
                on_alert=lambda event: alert_callback(event),
            )
        else:
            self.alert_manager = AlertManager(config=self.config)

        # Signal input: queue for external push, or SignalSource for pull
        self._signal_queue: queue.Queue = queue.Queue(
            maxsize=self.config.signal_queue_size
        )
        self._signal_source: Optional[SignalSource] = None

        # Thread-safe demo level (can be changed without restart)
        self._demo_level: int = 0
        self._demo_level_lock = threading.Lock()

        # Thread control
        self._running = False
        self._thread: Optional[threading.Thread] = None
        self._lock = threading.Lock()

    def set_demo_level(self, level: int):
        """
        Thread-safe demo level update. No engine restart needed.

        Args:
            level: Fatigue level 0-3
        """
        with self._demo_level_lock:
            self._demo_level = max(0, min(3, level))
        logger.info(f"Demo level set to {self._demo_level}")

    def get_demo_level(self) -> int:
        """Get current demo level (thread-safe)."""
        with self._demo_level_lock:
            return self._demo_level

    def push_signals(self, eeg: torch.Tensor, eog: torch.Tensor, emg: torch.Tensor):
        """Push a set of signals for inference (non-blocking)."""
        try:
            self._signal_queue.put_nowait((eeg, eog, emg))
        except queue.Full:
            pass  # Drop if queue full (real-time: latest data matters most)

    def get_latest(self) -> Optional[FatigueAssessment]:
        """Get the most recent assessment (thread-safe)."""
        with self._lock:
            return self.history[-1] if self.history else None

    def get_history(self) -> List[FatigueAssessment]:
        """Get full assessment history (thread-safe)."""
        with self._lock:
            return list(self.history)

    def start(
        self,
        signal_source: Optional[SignalSource] = None,
        demo_fatigue_level: int = 0,
    ):
        """
        Start the inference loop in a background thread.

        Args:
            signal_source: If provided, pull signals from this source
                           (used when no real EEG hardware is available)
            demo_fatigue_level: Initial fatigue level for simulation
        """
        self._signal_source = signal_source
        self.set_demo_level(demo_fatigue_level)
        self._running = True
        self._thread = threading.Thread(
            target=self._run_loop,
            daemon=True,
            name="fatigue-inference",
        )
        self._thread.start()
        logger.info(f"InferenceEngine started at {self.config.inference_hz:.1f} Hz")

    def stop(self):
        """Stop the inference loop."""
        self._running = False
        if self._thread:
            self._thread.join(timeout=3.0)
        logger.info("InferenceEngine stopped.")

    def _run_loop(self):
        """Main inference loop."""
        while self._running:
            start = time.time()

            # Get signals: from queue (real hardware) or signal source (demo)
            try:
                eeg, eog, emg = self._signal_queue.get_nowait()
            except queue.Empty:
                if self._signal_source is not None:
                    # Update simulator level each iteration (thread-safe read)
                    current_level = self.get_demo_level()
                    if isinstance(self._signal_source, SignalSimulator):
                        self._signal_source.set_level(current_level)
                    eeg, eog, emg = self._signal_source.acquire()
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

            # Evaluate alert
            self.alert_manager.evaluate(
                fatigue_level=int(assessment.fatigue_level),
                confidence=assessment.confidence,
                timestamp=assessment.timestamp,
            )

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


# ── Self-test ────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(name)s | %(levelname)s | %(message)s")

    cfg = FatigueConfig()
    clf = FatigueClassifier(config=cfg, inference_only=True, device="cpu")
    sim = SignalSimulator(config=cfg, seed=42)

    alerts = []
    engine = InferenceEngine(
        classifier=clf,
        config=cfg,
        alert_callback=lambda e: alerts.append(e),
    )
    engine.start(signal_source=sim, demo_fatigue_level=0)
    time.sleep(2.5)

    # Switch level without restart
    engine.set_demo_level(2)
    time.sleep(2.5)

    engine.stop()

    history = engine.get_history()
    assert len(history) >= 2, f"Expected ≥2 assessments, got {len(history)}"
    trend = engine.compute_trend()
    assert "trend" in trend

    print(f"✅ InferenceEngine OK — {len(history)} assessments")
    print(f"   Trend: {trend['trend']} (slope={trend['slope']:.3f})")
    print(f"   Alerts fired: {len(alerts)}")
    print(f"   set_demo_level() worked without restart ✅")
