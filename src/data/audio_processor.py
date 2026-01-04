"""
Audio preprocessing utilities for converting audio to mel spectrograms
"""

import librosa
import numpy as np
import soundfile as sf
from pathlib import Path
from typing import Optional, Tuple
import logging

logger = logging.getLogger(__name__)


class AudioProcessor:
    """Process audio files into mel spectrogram features"""

    def __init__(
        self,
        sample_rate: int = 16000,
        n_mels: int = 80,
        n_fft: int = 1024,
        hop_length: int = 160,
        win_length: int = 400,
        fmin: float = 0,
        fmax: float = 8000,
    ):
        """
        Initialize audio processor

        Args:
            sample_rate: Target sample rate (Hz)
            n_mels: Number of mel bands
            n_fft: FFT window size
            hop_length: Number of samples between successive frames (10ms at 16kHz)
            win_length: Window length
            fmin: Minimum frequency
            fmax: Maximum frequency
        """
        self.sample_rate = sample_rate
        self.n_mels = n_mels
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.win_length = win_length
        self.fmin = fmin
        self.fmax = fmax

    def load_audio(
        self,
        audio_path: str,
        duration: Optional[float] = None
    ) -> Tuple[np.ndarray, int]:
        """
        Load audio file

        Args:
            audio_path: Path to audio file
            duration: Optional duration to load (seconds)

        Returns:
            Tuple of (audio_array, sample_rate)
        """
        audio, sr = librosa.load(
            audio_path,
            sr=self.sample_rate,
            duration=duration
        )
        return audio, sr

    def audio_to_mel(self, audio: np.ndarray) -> np.ndarray:
        """
        Convert audio waveform to mel spectrogram

        Args:
            audio: Audio waveform array

        Returns:
            Mel spectrogram (time_frames, n_mels)
        """
        # Compute mel spectrogram
        mel_spec = librosa.feature.melspectrogram(
            y=audio,
            sr=self.sample_rate,
            n_mels=self.n_mels,
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            win_length=self.win_length,
            fmin=self.fmin,
            fmax=self.fmax,
        )

        # Convert to log scale (dB)
        log_mel = librosa.power_to_db(mel_spec, ref=np.max)

        # Normalize to [0, 1]
        log_mel = (log_mel - log_mel.min()) / (log_mel.max() - log_mel.min() + 1e-8)

        # Transpose to (time, features)
        return log_mel.T

    def process_file(
        self,
        audio_path: str,
        output_path: Optional[str] = None
    ) -> np.ndarray:
        """
        Process single audio file to mel spectrogram

        Args:
            audio_path: Input audio file path
            output_path: Optional path to save processed features

        Returns:
            Mel spectrogram features
        """
        # Load audio
        audio, _ = self.load_audio(audio_path)

        # Convert to mel spectrogram
        mel_features = self.audio_to_mel(audio)

        # Save if output path provided
        if output_path:
            np.save(output_path, mel_features)
            logger.info(f"Saved features to {output_path}")

        return mel_features

    def process_directory(
        self,
        input_dir: str,
        output_dir: str,
        extension: str = ".wav"
    ):
        """
        Process all audio files in a directory

        Args:
            input_dir: Directory containing audio files
            output_dir: Directory to save processed features
            extension: Audio file extension to process
        """
        input_path = Path(input_dir)
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)

        audio_files = list(input_path.glob(f"*{extension}"))
        logger.info(f"Found {len(audio_files)} audio files to process")

        for audio_file in audio_files:
            try:
                output_file = output_path / f"{audio_file.stem}.npy"
                self.process_file(str(audio_file), str(output_file))
            except Exception as e:
                logger.error(f"Error processing {audio_file}: {e}")

    def get_frame_rate(self) -> float:
        """
        Get frame rate (fps) based on hop length

        Returns:
            Frame rate in Hz
        """
        return self.sample_rate / self.hop_length

    def frames_to_seconds(self, num_frames: int) -> float:
        """Convert number of frames to seconds"""
        return num_frames * self.hop_length / self.sample_rate

    def seconds_to_frames(self, seconds: float) -> int:
        """Convert seconds to number of frames"""
        return int(seconds * self.sample_rate / self.hop_length)


if __name__ == "__main__":
    # Example usage
    processor = AudioProcessor()
    print(f"Frame rate: {processor.get_frame_rate()} Hz")
    print(f"Frame duration: {processor.frames_to_seconds(1)*1000:.1f} ms")
