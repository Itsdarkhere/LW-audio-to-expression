"""
PyTorch Dataset for audio-to-blendshape training
"""

import numpy as np
import torch
from torch.utils.data import Dataset
from pathlib import Path
from typing import List, Dict, Optional
import logging

logger = logging.getLogger(__name__)


class Audio2BlendshapeDataset(Dataset):
    """
    Dataset for loading audio features and corresponding blendshape targets
    """

    def __init__(
        self,
        audio_dir: str,
        blendshape_dir: str,
        file_ids: List[str],
        max_length: Optional[int] = None,
        augment: bool = False,
    ):
        """
        Initialize dataset

        Args:
            audio_dir: Directory containing mel spectrogram .npy files
            blendshape_dir: Directory containing blendshape .npy files from Audio2Face
            file_ids: List of file IDs (without extension)
            max_length: Optional max sequence length (for padding/truncation)
            augment: Whether to apply data augmentation
        """
        self.audio_dir = Path(audio_dir)
        self.blendshape_dir = Path(blendshape_dir)
        self.file_ids = file_ids
        self.max_length = max_length
        self.augment = augment

        # Validate files exist
        self._validate_files()

    def _validate_files(self):
        """Check that all files exist"""
        missing = []
        for file_id in self.file_ids:
            audio_path = self.audio_dir / f"{file_id}.npy"
            blend_path = self.blendshape_dir / f"{file_id}.npy"

            if not audio_path.exists():
                missing.append(str(audio_path))
            if not blend_path.exists():
                missing.append(str(blend_path))

        if missing:
            logger.warning(f"Missing {len(missing)} files: {missing[:5]}")

    def __len__(self) -> int:
        return len(self.file_ids)

    def _augment_audio(self, audio_features: np.ndarray) -> np.ndarray:
        """
        Apply data augmentation to audio features

        Args:
            audio_features: Mel spectrogram features

        Returns:
            Augmented features
        """
        # Random volume scaling
        if np.random.rand() < 0.5:
            scale = np.random.uniform(0.8, 1.2)
            audio_features = audio_features * scale

        # Random time shift (small)
        if np.random.rand() < 0.3:
            shift = np.random.randint(-5, 5)
            if shift > 0:
                audio_features = np.pad(audio_features, ((shift, 0), (0, 0)), mode='edge')[:-shift]
            elif shift < 0:
                audio_features = np.pad(audio_features, ((0, -shift), (0, 0)), mode='edge')[-shift:]

        # Add small noise
        if np.random.rand() < 0.3:
            noise = np.random.normal(0, 0.01, audio_features.shape)
            audio_features = audio_features + noise

        return audio_features

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        """
        Get a single sample

        Args:
            idx: Sample index

        Returns:
            Dictionary with 'audio', 'blendshapes', and 'length' tensors
        """
        file_id = self.file_ids[idx]

        # Load audio features
        audio_path = self.audio_dir / f"{file_id}.npy"
        audio_features = np.load(audio_path).astype(np.float32)

        # Load blendshape targets
        blend_path = self.blendshape_dir / f"{file_id}.npy"
        blendshapes = np.load(blend_path).astype(np.float32)

        # Ensure same length (handle any misalignment)
        min_len = min(len(audio_features), len(blendshapes))
        audio_features = audio_features[:min_len]
        blendshapes = blendshapes[:min_len]

        # Apply augmentation if enabled
        if self.augment:
            audio_features = self._augment_audio(audio_features)

        # Handle max length (truncate or pad)
        seq_length = len(audio_features)
        if self.max_length:
            if seq_length > self.max_length:
                # Random crop for training
                if self.augment:
                    start = np.random.randint(0, seq_length - self.max_length)
                else:
                    start = 0
                audio_features = audio_features[start:start + self.max_length]
                blendshapes = blendshapes[start:start + self.max_length]
                seq_length = self.max_length
            elif seq_length < self.max_length:
                # Pad
                pad_len = self.max_length - seq_length
                audio_features = np.pad(audio_features, ((0, pad_len), (0, 0)), mode='constant')
                blendshapes = np.pad(blendshapes, ((0, pad_len), (0, 0)), mode='constant')

        return {
            'audio': torch.from_numpy(audio_features),
            'blendshapes': torch.from_numpy(blendshapes),
            'length': torch.tensor(seq_length, dtype=torch.long),
            'file_id': file_id,
        }


def collate_fn(batch: List[Dict]) -> Dict[str, torch.Tensor]:
    """
    Custom collate function to handle variable-length sequences

    Args:
        batch: List of samples from dataset

    Returns:
        Batched tensors with padding
    """
    from torch.nn.utils.rnn import pad_sequence

    # Separate components
    audios = [item['audio'] for item in batch]
    blendshapes = [item['blendshapes'] for item in batch]
    lengths = torch.stack([item['length'] for item in batch])
    file_ids = [item['file_id'] for item in batch]

    # Pad sequences to max length in batch
    audios_padded = pad_sequence(audios, batch_first=True, padding_value=0.0)
    blendshapes_padded = pad_sequence(blendshapes, batch_first=True, padding_value=0.0)

    return {
        'audio': audios_padded,
        'blendshapes': blendshapes_padded,
        'lengths': lengths,
        'file_ids': file_ids,
    }


if __name__ == "__main__":
    # Example usage
    dataset = Audio2BlendshapeDataset(
        audio_dir="data/processed/audio",
        blendshape_dir="data/audio2face_outputs",
        file_ids=["sample_001", "sample_002"],
        augment=True
    )

    print(f"Dataset size: {len(dataset)}")
    sample = dataset[0]
    print(f"Audio shape: {sample['audio'].shape}")
    print(f"Blendshapes shape: {sample['blendshapes'].shape}")
