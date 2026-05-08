"""
Real-time Signal Simulator for Driving Fatigue Demo.

Generates physiologically plausible EEG/EOG/EMG signals for different
fatigue states, enabling demonstration without actual EEG hardware.

Signal characteristics by fatigue level (based on literature):
    ALERT:    Alpha suppressed, Beta dominant, low EOG blink rate
    MILD:     Alpha increasing (8-12Hz), Beta decreasing
    MODERATE: Alpha/Theta dominant, slow eye movements (EOG)
    SEVERE:   Theta dominant (4-8Hz), very slow eye movements, EMG drops

All modalities use z-score normalization to match the DEAP training
pipeline (DEAPPreprocessor.normalize_trial with method='zscore').
"""
import logging
import time
import numpy as np
import torch
from typing import Tuple, Optional
from abc import ABC, abstractmethod

import sys
from pathlib import Path
_project_root = str(Path(__file__).parent.parent.parent)
if _project_root not in sys.path:
    sys.path.insert(0, _project_root)

from code.fatigue.fatigue_config import FatigueConfig

logger = logging.getLogger("fatigue_system.simulator")


class SignalSource(ABC):
    """
    Abstract base class for physiological signal acquisition.

    All signal sources (simulator, real hardware, file replay) must
    implement this interface so that InferenceEngine can work with
    any source transparently.

    This abstraction is also important for patent claims — it defines
    the "signal acquisition module" interface referenced in the system
    architecture (independent claim 2).
    """

    @abstractmethod
    def acquire(self) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Acquire one frame of physiological signals.

        Returns:
            (eeg, eog, emg) as torch tensors shaped for model input:
            eeg: (1, 1, n_channels, n_samples)
            eog: (1, 2, n_samples)
            emg: (1, 2, n_samples)
        """
        ...

    @abstractmethod
    def is_available(self) -> bool:
        """Check if signal source is connected and ready."""
        ...


class SignalSimulator(SignalSource):
    """
    Physiologically-informed EEG/EOG/EMG signal simulator.

    Implements the SignalSource interface for use as a drop-in
    replacement for real hardware during demo and testing.

    Args:
        config: FatigueConfig instance
        seed: Random seed for reproducibility (None = non-deterministic)
    """

    def __init__(
        self,
        config: FatigueConfig = None,
        seed: Optional[int] = None,
    ):
        self.config = config or FatigueConfig()
        self.fs = self.config.simulator_fs
        self.n_samples = self.config.n_samples
        self.n_eeg_channels = self.config.n_eeg_channels
        self.rng = np.random.default_rng(seed)
        self._t = np.linspace(0, self.config.simulator_segment, self.n_samples)

        # Current fatigue level for acquire() calls
        self._current_level = 0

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

    # ── SignalSource interface ────────────────────────────────────────────

    def acquire(self) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Acquire one frame at the current fatigue level."""
        return self.generate_batch(self._current_level, as_tensors=True)

    def is_available(self) -> bool:
        """Simulator is always available."""
        return True

    def set_level(self, level: int):
        """Set the current fatigue level for acquire() calls."""
        self._current_level = max(0, min(3, level))

    # ── Signal generation ─────────────────────────────────────────────────

    def _generate_band_signal(
        self, low: float, high: float, amplitude: float
    ) -> np.ndarray:
        """Generate a band-limited noise signal via frequency-domain synthesis."""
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
            eeg: (n_channels, n_samples) z-score normalized EEG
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
            # Z-score normalize per channel (matches DEAP preprocessing)
            ch_signal = (ch_signal - ch_signal.mean()) / (ch_signal.std() + 1e-8)
            eeg[ch] = ch_signal

        return eeg.astype(np.float32)

    def generate_eog(self, fatigue_level: int) -> np.ndarray:
        """
        Generate 2-channel EOG (hEOG, vEOG) for a given fatigue level.

        Uses z-score normalization to match DEAP training pipeline.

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
        # Guard: cap n_blinks at available positions to prevent errors
        max_positions = max(1, self.n_samples - 30)
        n_blinks = min(n_blinks, max_positions)

        if n_blinks > 0:
            blink_times = self.rng.choice(max_positions, n_blinks, replace=False)
            for bt in blink_times:
                blink_kernel = np.exp(-0.5 * ((np.arange(30) - 15) / 4) ** 2) * 2.0
                end = min(bt + 30, self.n_samples)
                eog[1, bt:end] += blink_kernel[:end - bt]

        eog[1] += self.rng.normal(0, 0.05, self.n_samples)

        # Z-score normalize per channel (matches DEAP training pipeline)
        for ch in range(2):
            eog[ch] = (eog[ch] - eog[ch].mean()) / (eog[ch].std() + 1e-8)

        return eog.astype(np.float32)

    def generate_emg(self, fatigue_level: int) -> np.ndarray:
        """
        Generate 2-channel EMG (zEMG zygomatic, tEMG trapezius).

        Returns:
            emg: (2, n_samples) z-score normalized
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
            fatigue_level: Fixed fatigue level to simulate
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


# ── Self-test ────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(name)s | %(message)s")
    cfg = FatigueConfig()
    sim = SignalSimulator(config=cfg, seed=42)

    for level in range(4):
        eeg, eog, emg = sim.generate_batch(level)
        n = cfg.n_samples
        assert eeg.shape == (1, 1, 32, n), f"EEG shape error at level {level}: {eeg.shape}"
        assert eog.shape == (1, 2, n), f"EOG shape error at level {level}: {eog.shape}"
        assert emg.shape == (1, 2, n), f"EMG shape error at level {level}: {emg.shape}"

        # Verify z-score distribution (mean ≈ 0, std ≈ 1)
        eeg_np = eeg.numpy().squeeze()
        for ch in range(32):
            assert abs(eeg_np[ch].mean()) < 0.1, f"EEG ch{ch} mean too large"
            assert abs(eeg_np[ch].std() - 1.0) < 0.2, f"EEG ch{ch} std not ≈ 1"

        eog_np = eog.numpy().squeeze()
        for ch in range(2):
            assert abs(eog_np[ch].mean()) < 0.1, f"EOG ch{ch} mean too large"
            assert abs(eog_np[ch].std() - 1.0) < 0.2, f"EOG ch{ch} std not ≈ 1"

        print(f"✅ Level {level} signals OK — EEG: {eeg.shape}, EOG: {eog.shape}, EMG: {emg.shape}")

    # Test SignalSource interface
    sim.set_level(2)
    eeg, eog, emg = sim.acquire()
    assert eeg.shape == (1, 1, 32, cfg.n_samples)
    print("✅ SignalSource.acquire() OK")
    print("✅ All z-score distribution checks passed")
