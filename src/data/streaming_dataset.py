"""
Streaming-aware dataset for training on variable-length chunks
Simulates real-world streaming scenarios (word-by-word audio)
"""

import numpy as np
import torch
from torch.utils.data import Dataset
from pathlib import Path
from typing import List, Dict, Optional, Literal
import logging

logger = logging.getLogger(__name__)


class StreamingAudio2BlendshapeDataset(Dataset):
    """
    Dataset for streaming audio-to-blendshape training

    Returns variable-length chunks to match production (OpenAI Realtime API)
    Mixes full sentences, word-level chunks, and random sub-sequences
    """

    def __init__(
        self,
        audio_dir: str,
        blendshape_dir: str,
        file_ids: List[str],
        chunk_mode: Literal['full', 'word', 'variable', 'mixed'] = 'mixed',
        min_chunk_size: int = 10,
        max_chunk_size: int = 200,
        word_chunk_distribution: Optional[Dict[str, float]] = None,
        augment: bool = False,
    ):
        """
        Initialize streaming dataset

        Args:
            audio_dir: Directory containing mel spectrogram .npy files
            blendshape_dir: Directory containing blendshape .npy files
            file_ids: List of file IDs (without extension)
            chunk_mode: How to chunk sequences
                'full' - use entire sequence (baseline)
                'word' - word-sized chunks (20-80 frames)
                'variable' - random chunk sizes
                'mixed' - mix of all modes (recommended)
            min_chunk_size: Minimum chunk length in frames
            max_chunk_size: Maximum chunk length in frames
            word_chunk_distribution: Distribution of word lengths (frames)
                Default: {short: 15-30, medium: 30-60, long: 60-100}
            augment: Whether to apply data augmentation
        """
        self.audio_dir = Path(audio_dir)
        self.blendshape_dir = Path(blendshape_dir)
        self.file_ids = file_ids
        self.chunk_mode = chunk_mode
        self.min_chunk_size = min_chunk_size
        self.max_chunk_size = max_chunk_size
        self.augment = augment

        # Word length distribution (in frames at 100fps)
        # short words: ~0.15-0.3s, medium: ~0.3-0.6s, long: ~0.6-1.0s
        self.word_dist = word_chunk_distribution or {
            'short': (15, 30),    # "hi", "go", "yes"
            'medium': (30, 60),   # "hello", "thank", "please"
            'long': (60, 100),    # "wonderful", "absolutely"
        }

        # Mode mixing probabilities (if chunk_mode='mixed')
        self.mode_probs = {
            'full': 0.2,      # 20% full sentences
            'word': 0.5,      # 50% word-sized chunks
            'variable': 0.3,  # 30% random chunks
        }

        self._validate_files()

    def _validate_files(self):
        """Check that files exist"""
        missing = []
        for file_id in self.file_ids[:10]:  # Check first 10
            audio_path = self.audio_dir / f"{file_id}.npy"
            blend_path = self.blendshape_dir / f"{file_id}.npy"

            if not audio_path.exists():
                missing.append(str(audio_path))
            if not blend_path.exists():
                missing.append(str(blend_path))

        if missing:
            logger.warning(f"Missing files (showing first 5): {missing[:5]}")

    def __len__(self) -> int:
        return len(self.file_ids)

    def _get_chunk_size(self, mode: str, seq_length: int) -> tuple:
        """
        Determine chunk size and position based on mode

        Args:
            mode: Chunk mode
            seq_length: Total sequence length

        Returns:
            (chunk_start, chunk_end) indices
        """
        if mode == 'full':
            # Use entire sequence
            return 0, seq_length

        elif mode == 'word':
            # Sample a word-sized chunk
            word_type = np.random.choice(['short', 'medium', 'long'], p=[0.3, 0.5, 0.2])
            min_len, max_len = self.word_dist[word_type]
            chunk_size = np.random.randint(min_len, max_len + 1)

        elif mode == 'variable':
            # Random chunk size
            chunk_size = np.random.randint(self.min_chunk_size, self.max_chunk_size + 1)

        else:
            raise ValueError(f"Unknown mode: {mode}")

        # Ensure chunk fits in sequence
        chunk_size = min(chunk_size, seq_length)

        # Random starting position
        if seq_length > chunk_size:
            start = np.random.randint(0, seq_length - chunk_size)
        else:
            start = 0

        return start, start + chunk_size

    def _augment_audio(self, audio_features: np.ndarray) -> np.ndarray:
        """Apply data augmentation"""
        # Random volume scaling
        if np.random.rand() < 0.5:
            scale = np.random.uniform(0.8, 1.2)
            audio_features = audio_features * scale

        # Time stretching (slight)
        if np.random.rand() < 0.2:
            stretch_factor = np.random.uniform(0.95, 1.05)
            # Simple linear interpolation stretch
            new_length = int(len(audio_features) * stretch_factor)
            indices = np.linspace(0, len(audio_features) - 1, new_length)
            audio_features = np.array([
                audio_features[int(i)] for i in indices
            ])

        # Add small noise
        if np.random.rand() < 0.3:
            noise = np.random.normal(0, 0.01, audio_features.shape)
            audio_features = audio_features + noise

        return audio_features

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        """
        Get a single sample (potentially chunked)

        Returns:
            Dictionary with 'audio', 'blendshapes', 'length', 'file_id'
        """
        file_id = self.file_ids[idx]

        # Load full sequence
        audio_path = self.audio_dir / f"{file_id}.npy"
        blend_path = self.blendshape_dir / f"{file_id}.npy"

        audio_features = np.load(audio_path).astype(np.float32)
        blendshapes = np.load(blend_path).astype(np.float32)

        # Ensure same length
        min_len = min(len(audio_features), len(blendshapes))
        audio_features = audio_features[:min_len]
        blendshapes = blendshapes[:min_len]

        # Determine chunk mode for this sample
        if self.chunk_mode == 'mixed':
            mode = np.random.choice(
                list(self.mode_probs.keys()),
                p=list(self.mode_probs.values())
            )
        else:
            mode = self.chunk_mode

        # Get chunk
        start, end = self._get_chunk_size(mode, min_len)
        audio_features = audio_features[start:end]
        blendshapes = blendshapes[start:end]

        # Apply augmentation if enabled
        if self.augment:
            audio_features = self._augment_audio(audio_features)

        # Re-align after augmentation (time stretch can change audio length)
        min_len = min(len(audio_features), len(blendshapes))
        audio_features = audio_features[:min_len]
        blendshapes = blendshapes[:min_len]

        seq_length = len(audio_features)

        return {
            'audio': torch.from_numpy(audio_features),
            'blendshapes': torch.from_numpy(blendshapes),
            'length': torch.tensor(seq_length, dtype=torch.long),
            'file_id': file_id,
            'chunk_mode': mode,
        }


def streaming_collate_fn(batch: List[Dict]) -> Dict[str, torch.Tensor]:
    """
    Custom collate function for streaming dataset
    Handles variable-length sequences with padding

    Args:
        batch: List of samples from dataset

    Returns:
        Batched tensors with padding
    """
    from torch.nn.utils.rnn import pad_sequence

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
    # Test streaming dataset
    dataset = StreamingAudio2BlendshapeDataset(
        audio_dir="data/processed/audio",
        blendshape_dir="data/audio2face_outputs",
        file_ids=["sample_001", "sample_002"],
        chunk_mode='mixed',
        augment=True
    )

    print(f"Dataset size: {len(dataset)}")

    # Sample a few items to see chunk distribution
    chunk_sizes = []
    modes = []

    for i in range(20):
        sample = dataset[i % len(dataset)]
        chunk_sizes.append(sample['length'].item())
        modes.append(sample['chunk_mode'])

    print(f"\nChunk size distribution:")
    print(f"  Mean: {np.mean(chunk_sizes):.1f} frames")
    print(f"  Min: {np.min(chunk_sizes)} frames")
    print(f"  Max: {np.max(chunk_sizes)} frames")
    print(f"\nChunk modes sampled:")
    for mode in ['full', 'word', 'variable']:
        count = modes.count(mode)
        print(f"  {mode}: {count}/20 ({count/20*100:.0f}%)")
