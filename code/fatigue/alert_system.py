"""
Alert Management System for Driving Fatigue Monitoring.

Provides intelligent alert management with:
    - Cooldown periods to prevent alarm fatigue
    - Escalation detection (bypasses cooldown on rapid worsening)
    - Recovery notifications when state improves
    - Alert history logging

This module corresponds to the "预警执行模块" in the patent system
architecture (independent claim 2).
"""
import logging
import time
from collections import deque
from dataclasses import dataclass, field
from enum import IntEnum
from typing import Callable, Optional, List

import sys
from pathlib import Path
_project_root = str(Path(__file__).parent.parent.parent)
if _project_root not in sys.path:
    sys.path.insert(0, _project_root)

from code.fatigue.fatigue_config import FatigueConfig

logger = logging.getLogger("fatigue_system.alert")


class AlertType(IntEnum):
    """Types of alert events."""
    WARNING = 0       # MODERATE fatigue detected
    EMERGENCY = 1     # SEVERE fatigue detected
    ESCALATION = 2    # Rapid worsening (MODERATE → SEVERE within window)
    RECOVERY = 3      # Returned to ALERT/MILD from MODERATE/SEVERE


@dataclass
class AlertEvent:
    """Record of a single alert event."""
    alert_type: AlertType
    fatigue_level: int
    confidence: float
    timestamp: float
    message: str
    cooldown_remaining: float = 0.0

    def to_dict(self) -> dict:
        return {
            "alert_type": self.alert_type.name,
            "fatigue_level": self.fatigue_level,
            "confidence": round(self.confidence, 4),
            "timestamp": self.timestamp,
            "message": self.message,
            "cooldown_remaining": round(self.cooldown_remaining, 1),
        }


class AlertManager:
    """
    Intelligent alert management with cooldown and escalation.

    Prevents "alarm fatigue" by enforcing cooldown periods between
    repeated alerts of the same level, while allowing immediate
    escalation alerts when fatigue rapidly worsens.

    Args:
        config: FatigueConfig instance
        on_alert: Callback invoked when an alert should be fired.
                  Receives an AlertEvent as argument.
    """

    def __init__(
        self,
        config: FatigueConfig = None,
        on_alert: Optional[Callable] = None,
    ):
        self.config = config or FatigueConfig()
        self.on_alert = on_alert

        # Last alert timestamps per level (for cooldown tracking)
        self._last_alert_time = {
            2: 0.0,  # MODERATE
            3: 0.0,  # SEVERE
        }

        # Track previous level for escalation and recovery detection
        self._prev_level: Optional[int] = None
        self._prev_alert_level: Optional[int] = None

        # Time when MODERATE was first detected (for escalation window)
        self._moderate_onset_time: float = 0.0

        # Alert history
        self.history: deque = deque(maxlen=100)

    def _get_cooldown(self, level: int) -> float:
        """Get cooldown period for a fatigue level."""
        if level == 3:
            return self.config.cooldown_severe
        elif level == 2:
            return self.config.cooldown_moderate
        return 0.0

    def _is_in_cooldown(self, level: int, now: float) -> bool:
        """Check if we're still in cooldown for this level."""
        last = self._last_alert_time.get(level, 0.0)
        cooldown = self._get_cooldown(level)
        return (now - last) < cooldown

    def _is_escalation(self, level: int, now: float) -> bool:
        """
        Check if this is a rapid escalation that should bypass cooldown.

        Escalation = went from MODERATE to SEVERE within the escalation window.
        """
        if level != 3:
            return False
        if self._moderate_onset_time == 0.0:
            return False
        return (now - self._moderate_onset_time) < self.config.escalation_window

    def evaluate(self, fatigue_level: int, confidence: float, timestamp: float = None):
        """
        Evaluate whether an alert should be fired based on the current state.

        Call this method once per inference cycle with the latest assessment.

        Args:
            fatigue_level: Current fatigue level (0-3)
            confidence: Assessment confidence
            timestamp: Current time (default: time.time())
        """
        now = timestamp or time.time()

        # ── Recovery detection ────────────────────────────────────────────
        if (self._prev_alert_level is not None
                and self._prev_alert_level >= 2
                and fatigue_level <= 1):
            event = AlertEvent(
                alert_type=AlertType.RECOVERY,
                fatigue_level=fatigue_level,
                confidence=confidence,
                timestamp=now,
                message="驾驶员状态恢复正常，请保持良好驾驶习惯",
            )
            self._fire(event)
            self._prev_alert_level = None
            self._moderate_onset_time = 0.0

        # ── No alert needed for ALERT/MILD ────────────────────────────────
        if fatigue_level < 2:
            self._prev_level = fatigue_level
            return

        # ── Track MODERATE onset time ─────────────────────────────────────
        if fatigue_level == 2 and (self._prev_level is None or self._prev_level < 2):
            self._moderate_onset_time = now

        # ── Escalation check (bypasses cooldown) ──────────────────────────
        if self._is_escalation(fatigue_level, now):
            event = AlertEvent(
                alert_type=AlertType.ESCALATION,
                fatigue_level=fatigue_level,
                confidence=confidence,
                timestamp=now,
                message="🚨 疲劳状态急剧恶化！请立即停车休息！",
            )
            self._fire(event)
            self._last_alert_time[fatigue_level] = now
            self._prev_level = fatigue_level
            self._prev_alert_level = fatigue_level
            return

        # ── Normal alert with cooldown ────────────────────────────────────
        if not self._is_in_cooldown(fatigue_level, now):
            if fatigue_level == 3:
                msg = "🚨 严重疲劳预警！极高事故风险，紧急停车！"
                alert_type = AlertType.EMERGENCY
            else:
                msg = "⚠️ 中度疲劳预警，请尽快靠边停车休息"
                alert_type = AlertType.WARNING

            remaining = self._get_cooldown(fatigue_level)
            event = AlertEvent(
                alert_type=alert_type,
                fatigue_level=fatigue_level,
                confidence=confidence,
                timestamp=now,
                message=msg,
                cooldown_remaining=remaining,
            )
            self._fire(event)
            self._last_alert_time[fatigue_level] = now
            self._prev_alert_level = fatigue_level

        self._prev_level = fatigue_level

    def _fire(self, event: AlertEvent):
        """Fire an alert event: log, store, and call callback."""
        self.history.append(event)
        logger.warning(f"[{event.alert_type.name}] Level={event.fatigue_level} "
                       f"Conf={event.confidence:.2f} — {event.message}")
        if self.on_alert:
            try:
                self.on_alert(event)
            except Exception as e:
                logger.error(f"Alert callback error: {e}")

    def get_history(self) -> List[AlertEvent]:
        """Return alert history as a list."""
        return list(self.history)

    def reset(self):
        """Reset all state (call when starting a new driving session)."""
        self._last_alert_time = {2: 0.0, 3: 0.0}
        self._prev_level = None
        self._prev_alert_level = None
        self._moderate_onset_time = 0.0
        self.history.clear()


# ── Self-test ────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(name)s | %(levelname)s | %(message)s")

    fired = []
    cfg = FatigueConfig()
    mgr = AlertManager(config=cfg, on_alert=lambda e: fired.append(e))

    t = 100.0

    # Normal state — no alert
    mgr.evaluate(0, 0.9, timestamp=t)
    assert len(fired) == 0, "Should not alert on ALERT level"

    # MODERATE — first alert fires
    mgr.evaluate(2, 0.8, timestamp=t + 1)
    assert len(fired) == 1, "Should fire on first MODERATE"
    assert fired[-1].alert_type == AlertType.WARNING

    # MODERATE again within cooldown — should NOT fire
    mgr.evaluate(2, 0.8, timestamp=t + 5)
    assert len(fired) == 1, "Should be in cooldown"

    # SEVERE within escalation window — should fire (escalation bypasses cooldown)
    mgr.evaluate(3, 0.9, timestamp=t + 10)
    assert len(fired) == 2, "Escalation should bypass cooldown"
    assert fired[-1].alert_type == AlertType.ESCALATION

    # Recovery to ALERT — should fire recovery
    mgr.evaluate(0, 0.95, timestamp=t + 20)
    assert len(fired) == 3, "Should fire recovery"
    assert fired[-1].alert_type == AlertType.RECOVERY

    # MODERATE after cooldown expires
    mgr.evaluate(2, 0.7, timestamp=t + 200)
    assert len(fired) == 4, "Should fire after cooldown expires"

    print(f"✅ AlertManager OK — {len(fired)} events fired correctly")
    for e in fired:
        print(f"   [{e.alert_type.name:12s}] level={e.fatigue_level} t={e.timestamp:.0f} — {e.message}")
