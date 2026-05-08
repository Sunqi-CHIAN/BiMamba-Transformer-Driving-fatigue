"""
DEAP Dataset Preprocessing and Loading Module.

This module provides utilities for preprocessing and loading the DEAP dataset
(Database for Emotion Analysis using Physiological Signals) for use with
the BiMamba-Transformer network.

DEAP Dataset Structure:
- 32 participants
- 40 trials per participant (40 music videos)
- 32 EEG channels + 8 peripheral channels (40 total)
- Labels: Valence, Arousal, Dominance, Liking (1-9 scale)

Reference:
Koelstra, S., et al. (2012). DEAP: A Database for Emotion Analysis 
using Physiological Signals. IEEE Transactions on Affective Computing.
"""
import os
import pickle
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from typing import Tuple, Optional, Dict, List
from scipy import signal
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
import warnings


# DEAP Dataset Constants
DEAP_SAMPLING_RATE = 128  # Hz
DEAP_TRIAL_DURATION = 63  # seconds (3s baseline + 60s trial)
DEAP_NUM_PARTICIPANTS = 32
DEAP_NUM_TRIALS = 40
DEAP_NUM_EEG_CHANNELS = 32
DEAP_NUM_PERIPHERAL_CHANNELS = 8

# Channel indices in DEAP data
# EEG: 0-31, hEOG: 32, vEOG: 33, zEMG: 34, tEMG: 35, 
# GSR: 36, Respiration: 37, Plethysmograph: 38, Temperature: 39
EEG_CHANNEL_IDX = slice(0, 32)
EOG_CHANNEL_IDX = [32, 33]  # hEOG (horizontal) and vEOG (vertical)
EMG_CHANNEL_IDX = [34, 35]  # zEMG (zygomatic) and tEMG (trapezius)

# EEG Channel Names (10-20 system)
EEG_CHANNEL_NAMES = [
    'Fp1', 'AF3', 'F3', 'F7', 'FC5', 'FC1', 'C3', 'T7',
    'CP5', 'CP1', 'P3', 'P7', 'PO3', 'O1', 'Oz', 'Pz',
    'Fp2', 'AF4', 'Fz', 'F4', 'F8', 'FC6', 'FC2', 'Cz',
    'C4', 'T8', 'CP6', 'CP2', 'P4', 'P8', 'PO4', 'O2'
]

# DE frequency bands
DE_FREQ_BANDS = {
    'delta': (1, 4),
    'theta': (4, 8),
    'alpha': (8, 14),
    'beta': (14, 31),
    'gamma': (31, 45)
}


class DEAPPreprocessor:
    """
    Preprocessor for DEAP dataset.
    
    Key improvements over prior version:
    - EEG signals are NOT re-filtered (already 4-45Hz in data_preprocessed_python)
    - EOG/EMG get modality-specific bandpass filtering
    - Trial-level z-score normalization (preserves amplitude info across segments)
    - Ambiguous labels (between threshold_low and threshold_high) are marked for exclusion
    
    Args:
        data_dir: Path to DEAP data directory containing s01.dat to s32.dat
        baseline_duration: Duration of baseline period in seconds (default: 3)
        eog_lowcut/eog_highcut: EOG bandpass filter range
        emg_lowcut/emg_highcut: EMG bandpass filter range
        segment_length: Length of each segment in seconds (default: 4)
        segment_overlap: Overlap between segments in seconds (default: 0)
        binary_labels: If True, convert labels to binary (low/high)
        label_threshold_low: Labels below this are "low" class (default: 4.0)
        label_threshold_high: Labels >= this are "high" class (default: 6.0)
    """
    def __init__(
        self,
        data_dir: str,
        baseline_duration: float = 3.0,
        eog_lowcut: float = 1.0,
        eog_highcut: float = 45.0,
        emg_lowcut: float = 10.0,
        emg_highcut: float = 45.0,
        segment_length: float = 4.0,
        segment_overlap: float = 0.0,
        binary_labels: bool = True,
        label_threshold_low: float = 4.0,
        label_threshold_high: float = 6.0
    ):
        self.data_dir = data_dir
        self.baseline_duration = baseline_duration
        self.eog_lowcut = eog_lowcut
        self.eog_highcut = eog_highcut
        self.emg_lowcut = emg_lowcut
        self.emg_highcut = emg_highcut
        self.segment_length = segment_length
        self.segment_overlap = segment_overlap
        self.binary_labels = binary_labels
        self.label_threshold_low = label_threshold_low
        self.label_threshold_high = label_threshold_high
        self.fs = DEAP_SAMPLING_RATE
        
        # Calculate sample indices
        self.baseline_samples = int(baseline_duration * self.fs)
        self.segment_samples = int(segment_length * self.fs)
        self.overlap_samples = int(segment_overlap * self.fs)
        
    def load_participant(self, participant_id: int) -> Tuple[np.ndarray, np.ndarray]:
        """
        Load data for a single participant.
        
        Args:
            participant_id: Participant number (1-32)
            
        Returns:
            Tuple of (data, labels)
            - data: shape (40, 40, 8064) - 40 trials, 40 channels, 8064 samples
            - labels: shape (40, 4) - Valence, Arousal, Dominance, Liking
        """
        filename = f"s{participant_id:02d}.dat"
        filepath = os.path.join(self.data_dir, filename)
        
        if not os.path.exists(filepath):
            raise FileNotFoundError(f"DEAP data file not found: {filepath}")
            
        with open(filepath, 'rb') as f:
            data = pickle.load(f, encoding='latin1')
            
        return data['data'], data['labels']
    
    def _bandpass_filter(self, data: np.ndarray, lowcut: float, highcut: float) -> np.ndarray:
        """Apply bandpass filter to the data with specified cutoff frequencies."""
        nyquist = self.fs / 2
        low = max(lowcut / nyquist, 0.001)
        high = min(highcut / nyquist, 0.999)
        
        b, a = signal.butter(4, [low, high], btype='band')
        filtered = signal.filtfilt(b, a, data, axis=-1)
        return filtered
    
    def bandpass_filter_eog(self, data: np.ndarray) -> np.ndarray:
        """Apply EOG-specific bandpass filter (1-45Hz)."""
        return self._bandpass_filter(data, self.eog_lowcut, self.eog_highcut)
    
    def bandpass_filter_emg(self, data: np.ndarray) -> np.ndarray:
        """Apply EMG-specific bandpass filter (10-45Hz)."""
        return self._bandpass_filter(data, self.emg_lowcut, self.emg_highcut)
    
    def remove_baseline_period(self, data: np.ndarray) -> np.ndarray:
        """
        Remove baseline period and subtract baseline mean from trial data.
        
        Args:
            data: Input data with shape (..., samples)
            
        Returns:
            Data with baseline removed and baseline mean subtracted
        """
        baseline = data[..., :self.baseline_samples]
        trial = data[..., self.baseline_samples:]
        baseline_mean = baseline.mean(axis=-1, keepdims=True)
        trial_corrected = trial - baseline_mean
        return trial_corrected
    
    def segment_data(self, data: np.ndarray) -> np.ndarray:
        """
        Segment continuous data into fixed-length windows.
        
        Args:
            data: Input data with shape (channels, samples)
            
        Returns:
            Segmented data with shape (num_segments, channels, segment_samples)
        """
        n_channels, n_samples = data.shape
        step = self.segment_samples - self.overlap_samples
        
        segments = []
        start = 0
        while start + self.segment_samples <= n_samples:
            segment = data[:, start:start + self.segment_samples]
            segments.append(segment)
            start += step
            
        if len(segments) == 0:
            padded = np.zeros((n_channels, self.segment_samples))
            padded[:, :n_samples] = data
            segments.append(padded)
            
        return np.array(segments)

    def _count_segments(self, n_samples: int) -> int:
        """Count how many segments will be produced for a sequence length."""
        step = self.segment_samples - self.overlap_samples
        if step <= 0:
            raise ValueError("segment_overlap must be smaller than segment_length")

        if n_samples < self.segment_samples:
            return 1

        return 1 + (n_samples - self.segment_samples) // step
    
    def normalize_trial(self, data: np.ndarray, method: str = 'zscore') -> np.ndarray:
        """
        Normalize data at the trial level (before segmentation).
        This preserves amplitude information across segments within the same trial.
        
        Args:
            data: Input data of shape (channels, samples)
            method: Normalization method ('zscore', 'minmax')
            
        Returns:
            Normalized data of same shape
        """
        if method == 'zscore':
            mean = data.mean(axis=-1, keepdims=True)
            std = data.std(axis=-1, keepdims=True) + 1e-8
            return (data - mean) / std
        elif method == 'minmax':
            min_val = data.min(axis=-1, keepdims=True)
            max_val = data.max(axis=-1, keepdims=True)
            return (data - min_val) / (max_val - min_val + 1e-8)
        else:
            raise ValueError(f"Unknown normalization method: {method}")
    
    def extract_signals(
        self, 
        data: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Extract EEG, EOG, and EMG signals from DEAP data.
        
        Args:
            data: Raw DEAP data with shape (40, samples)
            
        Returns:
            Tuple of (eeg, eog, emg)
        """
        eeg = data[EEG_CHANNEL_IDX]   # (32, samples)
        eog = data[EOG_CHANNEL_IDX]   # (2, samples)
        emg = data[EMG_CHANNEL_IDX]   # (2, samples)
        return eeg, eog, emg
    
    def preprocess_trial(
        self, 
        trial_data: np.ndarray, 
        labels: np.ndarray
    ) -> Optional[Dict]:
        """
        Preprocess a single trial.
        
        Key improvements:
        - EEG: NO re-filtering (DEAP data_preprocessed_python is already 4-45Hz filtered)
        - EOG/EMG: modality-specific bandpass filtering
        - Trial-level normalization BEFORE segmentation (preserves amplitude info)
        - Ambiguous labels are flagged for exclusion
        
        Args:
            trial_data: Raw trial data with shape (40, 8064)
            labels: Trial labels [valence, arousal, dominance, liking]
            
        Returns:
            Dictionary containing preprocessed segments and labels, or None if all labels ambiguous
        """
        # Extract modalities
        eeg, eog, emg = self.extract_signals(trial_data)
        
        # EEG: NO additional filtering (already 4-45Hz in data_preprocessed_python)
        # Only remove baseline period
        eeg_processed = self.remove_baseline_period(eeg)
        
        # EOG/EMG: Apply modality-specific bandpass filters, then remove baseline
        eog_filtered = self.bandpass_filter_eog(eog)
        emg_filtered = self.bandpass_filter_emg(emg)
        eog_processed = self.remove_baseline_period(eog_filtered)
        emg_processed = self.remove_baseline_period(emg_filtered)
        
        # Trial-level normalization BEFORE segmentation
        eeg_normalized = self.normalize_trial(eeg_processed, method='zscore')
        eog_normalized = self.normalize_trial(eog_processed, method='zscore')
        emg_normalized = self.normalize_trial(emg_processed, method='zscore')
        
        # Segment data
        eeg_segments = self.segment_data(eeg_normalized).astype(np.float32, copy=False)   # (n_seg, 32, seg_len)
        eog_segments = self.segment_data(eog_normalized).astype(np.float32, copy=False)   # (n_seg, 2, seg_len)
        emg_segments = self.segment_data(emg_normalized).astype(np.float32, copy=False)   # (n_seg, 2, seg_len)
        
        # Process labels with ambiguity handling
        if self.binary_labels:
            processed_labels = np.full(4, -1, dtype=np.int64)  # -1 = ambiguous
            valid_mask = np.zeros(4, dtype=bool)
            
            for i in range(4):  # V, A, D, L
                if labels[i] < self.label_threshold_low:
                    processed_labels[i] = 0  # Low
                    valid_mask[i] = True
                elif labels[i] >= self.label_threshold_high:
                    processed_labels[i] = 1  # High
                    valid_mask[i] = True
                # else: stays -1 (ambiguous), valid_mask stays False
        else:
            processed_labels = labels.astype(np.float32)
            valid_mask = np.ones(4, dtype=bool)
            
        return {
            'eeg': eeg_segments,
            'eog': eog_segments,
            'emg': emg_segments,
            'valence': processed_labels[0],
            'arousal': processed_labels[1],
            'dominance': processed_labels[2],
            'liking': processed_labels[3],
            'valid_valence': valid_mask[0],
            'valid_arousal': valid_mask[1],
            'valid_dominance': valid_mask[2],
            'valid_liking': valid_mask[3],
            'n_segments': len(eeg_segments)
        }
    
    def preprocess_all(
        self, 
        participant_ids: Optional[List[int]] = None,
        save_path: Optional[str] = None,
        verbose: bool = True
    ) -> Dict:
        """
        Preprocess data for all specified participants.
        
        Args:
            participant_ids: List of participant IDs to process, None for all
            save_path: Path to save preprocessed data
            verbose: Whether to print progress
            
        Returns:
            Dictionary containing all preprocessed data
        """
        if participant_ids is None:
            participant_ids = list(range(1, DEAP_NUM_PARTICIPANTS + 1))

        available_participants = []
        for pid in participant_ids:
            filename = f"s{pid:02d}.dat"
            filepath = os.path.join(self.data_dir, filename)
            if os.path.exists(filepath):
                available_participants.append(pid)
            elif verbose:
                print(f"Warning: DEAP data file not found: {filepath}")

        if len(available_participants) == 0:
            raise FileNotFoundError(
                f"No DEAP participant files found in: {self.data_dir}"
            )

        # Pre-allocate arrays to avoid Python list overhead that can trigger OOM.
        trial_samples = int(DEAP_TRIAL_DURATION * self.fs) - self.baseline_samples
        segments_per_trial = self._count_segments(trial_samples)
        total_samples = len(available_participants) * DEAP_NUM_TRIALS * segments_per_trial

        label_dtype = np.int8 if self.binary_labels else np.float32

        all_data = {
            'eeg': np.empty((total_samples, DEAP_NUM_EEG_CHANNELS, self.segment_samples), dtype=np.float32),
            'eog': np.empty((total_samples, len(EOG_CHANNEL_IDX), self.segment_samples), dtype=np.float32),
            'emg': np.empty((total_samples, len(EMG_CHANNEL_IDX), self.segment_samples), dtype=np.float32),
            'valence': np.empty((total_samples,), dtype=label_dtype),
            'arousal': np.empty((total_samples,), dtype=label_dtype),
            'dominance': np.empty((total_samples,), dtype=label_dtype),
            'liking': np.empty((total_samples,), dtype=label_dtype),
            'valid_valence': np.empty((total_samples,), dtype=bool),
            'valid_arousal': np.empty((total_samples,), dtype=bool),
            'valid_dominance': np.empty((total_samples,), dtype=bool),
            'valid_liking': np.empty((total_samples,), dtype=bool),
            'participant_id': np.empty((total_samples,), dtype=np.int16),
            'trial_id': np.empty((total_samples,), dtype=np.int16)
        }

        if verbose:
            bytes_per_sample = (DEAP_NUM_EEG_CHANNELS + len(EOG_CHANNEL_IDX) + len(EMG_CHANNEL_IDX)) * self.segment_samples * 4
            est_gb = total_samples * bytes_per_sample / (1024 ** 3)
            print(f"Planned samples: {total_samples} ({segments_per_trial} segments/trial)")
            print(f"Estimated signal memory footprint: ~{est_gb:.2f} GB")

        write_idx = 0
        for p_idx, pid in enumerate(available_participants, start=1):
            if verbose:
                print(f"Processing participant {pid} ({p_idx}/{len(available_participants)})...")

            data, labels = self.load_participant(pid)

            for trial_idx in range(DEAP_NUM_TRIALS):
                trial_data = data[trial_idx]      # (40, 8064)
                trial_labels = labels[trial_idx]  # (4,)

                processed = self.preprocess_trial(trial_data, trial_labels)
                if processed is None:
                    continue

                n_segments = processed['n_segments']
                end_idx = write_idx + n_segments
                if end_idx > total_samples:
                    raise RuntimeError(
                        "Generated segments exceed preallocated size. "
                        "Please check segmentation parameters."
                    )

                all_data['eeg'][write_idx:end_idx] = processed['eeg']
                all_data['eog'][write_idx:end_idx] = processed['eog']
                all_data['emg'][write_idx:end_idx] = processed['emg']

                all_data['valence'][write_idx:end_idx] = processed['valence']
                all_data['arousal'][write_idx:end_idx] = processed['arousal']
                all_data['dominance'][write_idx:end_idx] = processed['dominance']
                all_data['liking'][write_idx:end_idx] = processed['liking']

                all_data['valid_valence'][write_idx:end_idx] = processed['valid_valence']
                all_data['valid_arousal'][write_idx:end_idx] = processed['valid_arousal']
                all_data['valid_dominance'][write_idx:end_idx] = processed['valid_dominance']
                all_data['valid_liking'][write_idx:end_idx] = processed['valid_liking']

                all_data['participant_id'][write_idx:end_idx] = pid
                all_data['trial_id'][write_idx:end_idx] = trial_idx
                write_idx = end_idx

        if write_idx < total_samples:
            all_data = {key: value[:write_idx].copy() for key, value in all_data.items()}
            
        if verbose:
            print(f"\nPreprocessing complete!")
            print(f"Total samples: {len(all_data['eeg'])}")
            print(f"EEG shape: {all_data['eeg'].shape}")
            print(f"EOG shape: {all_data['eog'].shape}")
            print(f"EMG shape: {all_data['emg'].shape}")
            # Report valid label counts
            for dim in ['valence', 'arousal', 'dominance']:
                valid_key = f'valid_{dim}'
                n_valid = all_data[valid_key].sum()
                n_total = len(all_data[valid_key])
                print(f"{dim.capitalize()}: {n_valid}/{n_total} valid labels "
                      f"({n_valid/n_total*100:.1f}%), "
                      f"{n_total - n_valid} ambiguous excluded")
            
        if save_path:
            np.savez_compressed(save_path, **all_data)
            if verbose:
                print(f"Saved to: {save_path}")
                
        return all_data


class DEFeatureExtractor:
    """
    Extract Differential Entropy (DE) features from EEG signals.
    DE is one of the most effective features for EEG emotion recognition.
    
    Reference: Zheng & Lu (2015), Investigating Critical Frequency Bands and
    Channels for EEG-based Emotion Recognition with Deep Neural Networks.
    """
    def __init__(self, fs: int = DEAP_SAMPLING_RATE):
        self.fs = fs
        self.freq_bands = DE_FREQ_BANDS
    
    def extract(self, eeg_segment: np.ndarray) -> np.ndarray:
        """
        Extract DE features for each channel and frequency band.
        
        Args:
            eeg_segment: EEG data of shape (channels, time)
            
        Returns:
            DE features of shape (channels, n_bands=5)
        """
        n_channels = eeg_segment.shape[0]
        n_bands = len(self.freq_bands)
        de_features = np.zeros((n_channels, n_bands))
        
        for i, (band_name, (low, high)) in enumerate(self.freq_bands.items()):
            # Bandpass filter for this frequency band
            nyquist = self.fs / 2
            low_norm = max(low / nyquist, 0.001)
            high_norm = min(high / nyquist, 0.999)
            
            try:
                b, a = signal.butter(4, [low_norm, high_norm], btype='band')
                filtered = signal.filtfilt(b, a, eeg_segment, axis=-1)
                # DE = 0.5 * log(2 * pi * e * variance)
                variance = np.var(filtered, axis=-1)
                de = 0.5 * np.log(2 * np.pi * np.e * variance + 1e-12)
                de_features[:, i] = de
            except Exception:
                de_features[:, i] = 0.0
        
        return de_features


class EEGAugmentation:
    """
    Data augmentation for EEG and physiological signals.
    
    Reduced-intensity augmentation to avoid destroying signal information.
    
    Args:
        noise_std: Standard deviation of Gaussian noise to add
        time_shift_max: Maximum time shift in samples
        channel_dropout_prob: Probability of dropping each channel
        amplitude_scale_range: Range for random amplitude scaling
        time_mask_max: Maximum length of time segments to mask
    """
    def __init__(
        self,
        noise_std: float = 0.05,
        time_shift_max: int = 10,
        channel_dropout_prob: float = 0.1,
        amplitude_scale_range: tuple = (0.9, 1.1),
        time_mask_max: int = 10
    ):
        self.noise_std = noise_std
        self.time_shift_max = time_shift_max
        self.channel_dropout_prob = channel_dropout_prob
        self.amplitude_scale_range = amplitude_scale_range
        self.time_mask_max = time_mask_max
    
    def __call__(self, eeg: torch.Tensor, eog: torch.Tensor, emg: torch.Tensor):
        """
        Apply augmentations to EEG, EOG, and EMG signals.
        
        Args:
            eeg: (1, 32, time)
            eog: (2, time)
            emg: (2, time)
            
        Returns:
            Augmented tensors with same shapes
        """
        # Gaussian noise injection (reduced intensity)
        if self.noise_std > 0:
            eeg = eeg + torch.randn_like(eeg) * self.noise_std
            eog = eog + torch.randn_like(eog) * self.noise_std * 0.5
            emg = emg + torch.randn_like(emg) * self.noise_std
        
        # Time shift (circular shift)
        if self.time_shift_max > 0:
            shift = torch.randint(-self.time_shift_max, self.time_shift_max + 1, (1,)).item()
            if shift != 0:
                eeg = torch.roll(eeg, shifts=shift, dims=-1)
                eog = torch.roll(eog, shifts=shift, dims=-1)
                emg = torch.roll(emg, shifts=shift, dims=-1)
        
        # Amplitude scaling
        if self.amplitude_scale_range[0] != 1.0 or self.amplitude_scale_range[1] != 1.0:
            scale = torch.empty(1).uniform_(
                self.amplitude_scale_range[0], self.amplitude_scale_range[1]
            ).item()
            eeg = eeg * scale
            eog = eog * scale
            emg = emg * scale
        
        # Time masking - randomly zero out a segment (20% chance, reduced from 30%)
        if self.time_mask_max > 0 and torch.rand(1).item() < 0.2:
            mask_len = torch.randint(1, self.time_mask_max + 1, (1,)).item()
            time_dim = eeg.shape[-1]
            mask_start = torch.randint(0, max(1, time_dim - mask_len), (1,)).item()
            eeg[..., mask_start:mask_start + mask_len] = 0
            eog[..., mask_start:mask_start + mask_len] = 0
            emg[..., mask_start:mask_start + mask_len] = 0
        
        # Channel dropout for EEG
        if self.channel_dropout_prob > 0:
            mask = torch.rand(eeg.shape[1]) > self.channel_dropout_prob
            mask = mask.float().unsqueeze(0).unsqueeze(-1)
            eeg = eeg * mask
        
        return eeg, eog, emg


class DEAPDataset(Dataset):
    """
    PyTorch Dataset for DEAP data with ambiguous label filtering.
    
    Args:
        data_dict: Dictionary containing preprocessed data
        label_type: Type of label to use ('valence', 'arousal', 'dominance', 'all')
        transform: Optional transform to apply to data
        filter_ambiguous: If True, exclude samples with ambiguous labels (label == -1)
    """
    def __init__(
        self,
        data_dict: Dict[str, np.ndarray],
        label_type: str = 'all',
        transform: Optional[callable] = None,
        filter_ambiguous: bool = True
    ):
        self.label_type = label_type
        self.transform = transform
        
        # Build valid index mask - filter out ambiguous labels
        n_total = len(data_dict['eeg'])
        
        if filter_ambiguous and 'valid_valence' in data_dict:
            if label_type == 'all':
                # For 'all' mode, require ALL three dimensions to be valid
                valid_mask = (
                    data_dict['valid_valence'].astype(bool) &
                    data_dict['valid_arousal'].astype(bool) &
                    data_dict['valid_dominance'].astype(bool)
                )
            elif label_type in ('valence', 'arousal', 'dominance'):
                valid_mask = data_dict[f'valid_{label_type}'].astype(bool)
            else:
                valid_mask = np.ones(n_total, dtype=bool)
            
            self.valid_indices = np.where(valid_mask)[0]
        else:
            # Fallback: filter by label value == -1
            if label_type == 'all':
                valid_mask = (
                    (data_dict['valence'] != -1) &
                    (data_dict['arousal'] != -1) &
                    (data_dict['dominance'] != -1)
                )
            elif label_type in ('valence', 'arousal', 'dominance'):
                valid_mask = data_dict[label_type] != -1
            else:
                valid_mask = np.ones(n_total, dtype=bool)
            self.valid_indices = np.where(valid_mask)[0]
        
        # Store references to data arrays
        self.eeg = data_dict['eeg']
        self.eog = data_dict['eog']
        self.emg = data_dict['emg']
        self.valence = data_dict['valence']
        self.arousal = data_dict['arousal']
        self.dominance = data_dict['dominance']
        
        self.participant_ids = data_dict.get('participant_id', None)
        self.trial_ids = data_dict.get('trial_id', None)
        
    def __len__(self) -> int:
        return len(self.valid_indices)
    
    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        """
        Get a single sample (using valid index mapping).
        """
        real_idx = self.valid_indices[idx]
        
        eeg = self.eeg[real_idx]
        eog = self.eog[real_idx]
        emg = self.emg[real_idx]
        
        # Ensure correct shape: EEG -> (1, 32, time)
        if eeg.ndim == 2:
            eeg = eeg[np.newaxis, :, :]
        else:
            eeg = eeg.reshape(1, -1, eeg.shape[-1])
        
        # EOG: (2, time), EMG: (2, time)
        if emg.ndim == 1:
            emg = emg[np.newaxis, :]
        
        # Convert to tensors
        eeg = torch.from_numpy(eeg).float()
        eog = torch.from_numpy(eog).float()
        emg = torch.from_numpy(emg).float()
        
        # Apply transforms
        if self.transform:
            eeg, eog, emg = self.transform(eeg, eog, emg)
            
        # Get labels
        if self.label_type == 'valence':
            labels = torch.tensor(self.valence[real_idx], dtype=torch.long)
        elif self.label_type == 'arousal':
            labels = torch.tensor(self.arousal[real_idx], dtype=torch.long)
        elif self.label_type == 'dominance':
            labels = torch.tensor(self.dominance[real_idx], dtype=torch.long)
        elif self.label_type == 'all':
            labels = {
                'valence': torch.tensor(self.valence[real_idx], dtype=torch.long),
                'arousal': torch.tensor(self.arousal[real_idx], dtype=torch.long),
                'dominance': torch.tensor(self.dominance[real_idx], dtype=torch.long)
            }
        else:
            raise ValueError(f"Unknown label_type: {self.label_type}")
            
        result = {
            'eeg': eeg,
            'eog': eog,
            'emg': emg,
            'labels': labels
        }
        
        if self.participant_ids is not None:
            # Participant IDs are 1-32, make them 0-31 for nn.CrossEntropyLoss
            result['participant_id'] = torch.tensor(self.participant_ids[real_idx] - 1, dtype=torch.long)
            
        return result


def create_deap_dataloaders(
    data_path: str,
    batch_size: int = 32,
    test_size: float = 0.2,
    val_size: float = 0.1,
    label_type: str = 'all',
    subject_independent: bool = False,
    test_subjects: Optional[List[int]] = None,
    random_state: int = 42,
    num_workers: int = 4,
    filter_ambiguous: bool = True
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """
    Create train, validation, and test dataloaders for DEAP dataset.
    
    Args:
        data_path: Path to preprocessed .npz file
        batch_size: Batch size for dataloaders
        test_size: Fraction of data for testing (subject-dependent mode)
        val_size: Fraction of training data for validation
        label_type: Type of label ('valence', 'arousal', 'dominance', 'all')
        subject_independent: If True, use leave-subjects-out evaluation
        test_subjects: List of subject IDs for testing (subject-independent mode)
        random_state: Random seed for reproducibility
        num_workers: Number of workers for data loading
        filter_ambiguous: If True, exclude ambiguous labels
        
    Returns:
        Tuple of (train_loader, val_loader, test_loader)
    """
    # Load preprocessed data
    data = np.load(data_path, allow_pickle=True)
    data_dict = {key: data[key] for key in data.files}
    
    if subject_independent:
        if test_subjects is None:
            test_subjects = [1, 2, 3]
            
        participant_ids = data_dict['participant_id']
        all_subjects = np.unique(participant_ids)
        remaining_subjects = [s for s in all_subjects if s not in test_subjects]
        
        n_val_subjects = max(1, int(len(remaining_subjects) * val_size))
        np.random.seed(random_state)
        np.random.shuffle(remaining_subjects)
        val_subjects = remaining_subjects[:n_val_subjects]
        train_subjects = remaining_subjects[n_val_subjects:]
        
        train_mask = np.isin(participant_ids, train_subjects)
        val_mask = np.isin(participant_ids, val_subjects)
        test_mask = np.isin(participant_ids, test_subjects)
        
        train_indices = np.where(train_mask)[0]
        val_indices = np.where(val_mask)[0]
        test_indices = np.where(test_mask)[0]
        
        print(f"Subject-independent split:")
        print(f"  Train subjects: {sorted(train_subjects)} ({len(train_subjects)} subjects)")
        print(f"  Val subjects:   {sorted(val_subjects)} ({len(val_subjects)} subjects)")
        print(f"  Test subjects:  {sorted(test_subjects)} ({len(test_subjects)} subjects)")
        
    else:
        n_samples = len(data_dict['eeg'])
        indices = np.arange(n_samples)
        train_val_indices, test_indices = train_test_split(
            indices, test_size=test_size, random_state=random_state
        )
        train_indices, val_indices = train_test_split(
            train_val_indices, test_size=val_size, random_state=random_state
        )
    
    # Create subset dictionaries
    def create_subset(indices):
        return {key: data_dict[key][indices] for key in data_dict}
    
    train_data = create_subset(train_indices)
    val_data = create_subset(val_indices)
    test_data = create_subset(test_indices)
    
    # Reduced-intensity augmentation for training
    train_transform = EEGAugmentation(
        noise_std=0.05,
        time_shift_max=10,
        channel_dropout_prob=0.2,   # Increased from 0.1 to combat overfitting
        amplitude_scale_range=(0.9, 1.1),
        time_mask_max=10
    )
    
    # Create datasets (augmentation only for training)
    train_dataset = DEAPDataset(
        train_data, label_type=label_type, 
        transform=train_transform, filter_ambiguous=filter_ambiguous
    )
    val_dataset = DEAPDataset(
        val_data, label_type=label_type, filter_ambiguous=filter_ambiguous
    )
    test_dataset = DEAPDataset(
        test_data, label_type=label_type, filter_ambiguous=filter_ambiguous
    )
    
    # Create dataloaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=True
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True
    )
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True
    )
    
    print(f"Dataset splits (after filtering ambiguous labels):")
    print(f"  Train: {len(train_dataset)} samples")
    print(f"  Val:   {len(val_dataset)} samples")
    print(f"  Test:  {len(test_dataset)} samples")
    
    return train_loader, val_loader, test_loader


def load_preprocessed_deap(
    data_path: str,
    label_type: str = 'all'
) -> DEAPDataset:
    """Load preprocessed DEAP data into a Dataset."""
    data = np.load(data_path, allow_pickle=True)
    data_dict = {key: data[key] for key in data.files}
    return DEAPDataset(data_dict, label_type=label_type)


# Usage example and preprocessing script
if __name__ == "__main__":
    SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
    PROJECT_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, "..", ".."))
    
    DEFAULT_DATA_DIR = os.path.join(PROJECT_ROOT, "data", "DEAP", "data_preprocessed_python")
    DEFAULT_OUTPUT_PATH = os.path.join(PROJECT_ROOT, "data", "DEAP", "deap_preprocessed.npz")
    DEFAULT_SEGMENT_LENGTH = 4.0
    DEFAULT_SEGMENT_OVERLAP = 2.0
    DEFAULT_BINARY_LABELS = True
    
    print("=" * 60)
    print("DEAP Dataset Preprocessing (Optimized)")
    print("=" * 60)
    print(f"Data directory: {DEFAULT_DATA_DIR}")
    print(f"Output path: {DEFAULT_OUTPUT_PATH}")
    print(f"Segment length: {DEFAULT_SEGMENT_LENGTH}s")
    print(f"Segment overlap: {DEFAULT_SEGMENT_OVERLAP}s")
    print(f"Binary labels: {DEFAULT_BINARY_LABELS}")
    print(f"Label thresholds: low < 4.0, high >= 6.0 (ambiguous excluded)")
    print(f"EEG: NO re-filtering (already 4-45Hz)")
    print(f"EOG: 1-45Hz bandpass")
    print(f"EMG: 10-45Hz bandpass")
    print(f"Normalization: trial-level z-score")
    print("=" * 60)
    
    if not os.path.exists(DEFAULT_DATA_DIR):
        print(f"\n错误: 数据目录不存在: {DEFAULT_DATA_DIR}")
        print("请确保 DEAP 数据集已放置在正确的位置。")
        exit(1)
    
    output_dir = os.path.dirname(DEFAULT_OUTPUT_PATH)
    if output_dir and not os.path.exists(output_dir):
        os.makedirs(output_dir)
        print(f"创建输出目录: {output_dir}")
    
    preprocessor = DEAPPreprocessor(
        data_dir=DEFAULT_DATA_DIR,
        segment_length=DEFAULT_SEGMENT_LENGTH,
        segment_overlap=DEFAULT_SEGMENT_OVERLAP,
        binary_labels=DEFAULT_BINARY_LABELS,
        label_threshold_low=4.0,
        label_threshold_high=6.0
    )
    
    data = preprocessor.preprocess_all(save_path=DEFAULT_OUTPUT_PATH)
    
    print("\n" + "=" * 60)
    print("Preprocessing complete!")
    print("=" * 60)
    print(f"EEG shape: {data['eeg'].shape}")
    print(f"EOG shape: {data['eog'].shape}")
    print(f"EMG shape: {data['emg'].shape}")
    
    # Report label distribution (only valid labels)
    for dim in ['valence', 'arousal', 'dominance']:
        valid = data[f'valid_{dim}'].astype(bool)
        labels = data[dim][valid]
        if len(labels) > 0:
            counts = np.bincount(labels, minlength=2)
            print(f"{dim.capitalize()} distribution (valid only): {counts}")
    
    print(f"\n预处理数据已保存至: {DEFAULT_OUTPUT_PATH}")
