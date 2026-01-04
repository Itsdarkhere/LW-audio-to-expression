"""
Production inference engine for OpenAI Realtime API
Handles word-by-word audio streaming with state management
"""

import torch
import numpy as np
import librosa
from typing import Optional, Union
import logging

logger = logging.getLogger(__name__)


class RealtimeLipSyncEngine:
    """
    Production-ready inference engine for streaming audio

    Optimized for OpenAI Realtime API (word-by-word audio chunks)
    Maintains state across chunks for smooth animations
    """

    def __init__(
        self,
        model,
        device: str = 'cpu',
        sample_rate: int = 16000,
        n_mels: int = 80,
        hop_length: int = 160,
        smoothing_frames: int = 3,
    ):
        """
        Initialize realtime engine

        Args:
            model: Trained StreamingAudio2Face model (or CoreML model)
            device: Device for inference ('cpu', 'cuda', 'mps')
            sample_rate: Audio sample rate (Hz)
            n_mels: Number of mel bands
            hop_length: Hop length for STFT (samples)
            smoothing_frames: Frames to smooth at chunk boundaries
        """
        self.model = model
        self.device = device
        self.sample_rate = sample_rate
        self.n_mels = n_mels
        self.hop_length = hop_length
        self.smoothing_frames = smoothing_frames

        # Move model to device
        if hasattr(model, 'to'):
            self.model = model.to(device)
        self.model.eval()

        # State management
        self.hidden_state = None
        self.last_frames = None

        # Performance tracking
        self.chunk_count = 0
        self.total_inference_time = 0

    def reset(self):
        """Reset state for new conversation"""
        self.hidden_state = None
        self.last_frames = None
        self.chunk_count = 0
        self.total_inference_time = 0
        logger.info("Engine reset - ready for new conversation")

    def audio_to_mel(self, audio: np.ndarray) -> np.ndarray:
        """
        Convert audio waveform to mel spectrogram

        Args:
            audio: Audio waveform (1D numpy array)

        Returns:
            Mel spectrogram (time_frames, n_mels)
        """
        # Compute mel spectrogram
        mel_spec = librosa.feature.melspectrogram(
            y=audio,
            sr=self.sample_rate,
            n_mels=self.n_mels,
            hop_length=self.hop_length,
            n_fft=1024,
            win_length=400,
            fmin=0,
            fmax=8000,
        )

        # Convert to log scale
        log_mel = librosa.power_to_db(mel_spec, ref=np.max)

        # Normalize
        log_mel = (log_mel - log_mel.min()) / (log_mel.max() - log_mel.min() + 1e-8)

        # Transpose to (time, features)
        return log_mel.T

    @torch.no_grad()
    def process_audio_chunk(
        self,
        audio_chunk: Union[np.ndarray, bytes],
        smooth: bool = True
    ) -> np.ndarray:
        """
        Process a single audio chunk from Realtime API

        Args:
            audio_chunk: Audio data (numpy array or bytes)
                        Typically 0.2-0.5 seconds per word
            smooth: Apply boundary smoothing

        Returns:
            blendshapes: Predicted blendshapes (time_frames, 52)
        """
        import time
        start_time = time.time()

        # Convert bytes to numpy if needed
        if isinstance(audio_chunk, bytes):
            audio_chunk = np.frombuffer(audio_chunk, dtype=np.float32)

        # Ensure audio is 1D
        if audio_chunk.ndim > 1:
            audio_chunk = audio_chunk.flatten()

        # Convert to mel spectrogram
        mel_features = self.audio_to_mel(audio_chunk)

        # Convert to tensor
        mel_tensor = torch.from_numpy(mel_features).float()
        mel_tensor = mel_tensor.unsqueeze(0)  # Add batch dimension

        # Move to device
        mel_tensor = mel_tensor.to(self.device)

        # Forward pass with state
        if hasattr(self.model, 'forward') and 'hidden_state' in self.model.forward.__code__.co_varnames:
            # PyTorch streaming model
            blendshapes, self.hidden_state = self.model(mel_tensor, self.hidden_state)
        else:
            # Standard model or CoreML
            blendshapes = self.model(mel_tensor)
            if isinstance(blendshapes, tuple):
                blendshapes = blendshapes[0]

        # Convert to numpy
        if isinstance(blendshapes, torch.Tensor):
            blendshapes = blendshapes.cpu().numpy()

        blendshapes = blendshapes.squeeze(0)  # Remove batch dimension

        # Apply boundary smoothing
        if smooth and self.last_frames is not None:
            blendshapes = self._smooth_transition(blendshapes)

        # Store last frames for next chunk
        frames_to_store = min(self.smoothing_frames, len(blendshapes))
        self.last_frames = blendshapes[-frames_to_store:].copy()

        # Track performance
        inference_time = time.time() - start_time
        self.total_inference_time += inference_time
        self.chunk_count += 1

        # Log performance periodically
        if self.chunk_count % 10 == 0:
            avg_time = self.total_inference_time / self.chunk_count * 1000
            logger.debug(f"Avg inference time: {avg_time:.2f}ms per chunk")

        return blendshapes

    def _smooth_transition(self, blendshapes: np.ndarray) -> np.ndarray:
        """
        Smooth transition between chunks

        Args:
            blendshapes: Current chunk predictions (time, 52)

        Returns:
            Smoothed blendshapes
        """
        frames = min(self.smoothing_frames, len(blendshapes))

        # Create blend weights (linear fade)
        weights = np.linspace(0, 1, frames).reshape(-1, 1)

        # Get last frame from previous chunk
        last_frame = self.last_frames[-1:, :]

        # Blend first few frames
        blendshapes[:frames, :] = (
            (1 - weights) * last_frame +
            weights * blendshapes[:frames, :]
        )

        return blendshapes

    def process_audio_stream(self, audio_stream):
        """
        Process continuous audio stream

        Args:
            audio_stream: Iterator yielding audio chunks

        Yields:
            blendshapes: Blendshape predictions for each chunk
        """
        self.reset()

        for audio_chunk in audio_stream:
            blendshapes = self.process_audio_chunk(audio_chunk)
            yield blendshapes

    def get_performance_stats(self) -> dict:
        """Get performance statistics"""
        if self.chunk_count == 0:
            return {'avg_inference_ms': 0, 'chunk_count': 0}

        avg_time_ms = (self.total_inference_time / self.chunk_count) * 1000

        return {
            'avg_inference_ms': avg_time_ms,
            'chunk_count': self.chunk_count,
            'total_time_s': self.total_inference_time,
        }


class CoreMLRealtimeEngine:
    """
    CoreML-specific engine for iOS/macOS deployment

    Similar to RealtimeLipSyncEngine but optimized for CoreML
    """

    def __init__(
        self,
        model_path: str,
        sample_rate: int = 16000,
        n_mels: int = 80,
        smoothing_frames: int = 3,
    ):
        """
        Initialize CoreML engine

        Args:
            model_path: Path to .mlpackage or .mlmodel file
            sample_rate: Audio sample rate
            n_mels: Number of mel bands
            smoothing_frames: Boundary smoothing frames
        """
        import coremltools as ct

        self.model = ct.models.MLModel(model_path)
        self.sample_rate = sample_rate
        self.n_mels = n_mels
        self.smoothing_frames = smoothing_frames

        self.last_frames = None

        logger.info(f"Loaded CoreML model from {model_path}")

    def reset(self):
        """Reset state"""
        self.last_frames = None

    def audio_to_mel(self, audio: np.ndarray) -> np.ndarray:
        """Convert audio to mel spectrogram (same as PyTorch version)"""
        mel_spec = librosa.feature.melspectrogram(
            y=audio,
            sr=self.sample_rate,
            n_mels=self.n_mels,
            hop_length=160,
            n_fft=1024,
            win_length=400,
            fmin=0,
            fmax=8000,
        )

        log_mel = librosa.power_to_db(mel_spec, ref=np.max)
        log_mel = (log_mel - log_mel.min()) / (log_mel.max() - log_mel.min() + 1e-8)

        return log_mel.T

    def process_audio_chunk(self, audio_chunk: np.ndarray) -> np.ndarray:
        """
        Process audio chunk with CoreML

        Args:
            audio_chunk: Audio waveform

        Returns:
            blendshapes: Predicted blendshapes (time, 52)
        """
        # Convert to mel
        mel_features = self.audio_to_mel(audio_chunk)

        # CoreML prediction
        input_dict = {'audio_features': mel_features.astype(np.float32)}
        output = self.model.predict(input_dict)

        blendshapes = output['blendshapes']

        # Apply smoothing
        if self.last_frames is not None:
            frames = min(self.smoothing_frames, len(blendshapes))
            weights = np.linspace(0, 1, frames).reshape(-1, 1)
            last_frame = self.last_frames[-1:, :]
            blendshapes[:frames, :] = (
                (1 - weights) * last_frame +
                weights * blendshapes[:frames, :]
            )

        # Store for next chunk
        self.last_frames = blendshapes[-self.smoothing_frames:].copy()

        return blendshapes


if __name__ == "__main__":
    print("Realtime inference engine")
    print("Import and use with your trained model")
    print("\nExample:")
    print("  from src.inference import RealtimeLipSyncEngine")
    print("  engine = RealtimeLipSyncEngine(model)")
    print("  blendshapes = engine.process_audio_chunk(audio_data)")
