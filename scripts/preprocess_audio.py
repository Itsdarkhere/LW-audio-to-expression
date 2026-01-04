#!/usr/bin/env python3
"""
Preprocess audio files to mel spectrograms
"""

import sys
from pathlib import Path
import argparse
import yaml
import logging

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.data.audio_processor import AudioProcessor

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser(description="Preprocess audio to mel spectrograms")
    parser.add_argument("--config", default="configs/config.yaml", help="Config file")
    parser.add_argument("--input-dir", help="Input audio directory (overrides config)")
    parser.add_argument("--output-dir", help="Output directory (overrides config)")
    args = parser.parse_args()

    # Load config
    with open(args.config) as f:
        config = yaml.safe_load(f)

    # Get audio config
    audio_config = config['audio']

    # Initialize processor
    processor = AudioProcessor(
        sample_rate=audio_config['sample_rate'],
        n_mels=audio_config['n_mels'],
        n_fft=audio_config['n_fft'],
        hop_length=audio_config['hop_length'],
        win_length=audio_config['win_length'],
        fmin=audio_config['fmin'],
        fmax=audio_config['fmax'],
    )

    logger.info(f"Audio processor initialized:")
    logger.info(f"  Sample rate: {processor.sample_rate} Hz")
    logger.info(f"  Frame rate: {processor.get_frame_rate()} Hz")
    logger.info(f"  Mel bands: {processor.n_mels}")

    # Get directories
    input_dir = args.input_dir or config['data']['raw_audio_dir']
    output_dir = args.output_dir or config['data']['processed_dir']

    input_path = Path(input_dir)
    output_path = Path(output_dir) / "audio"
    output_path.mkdir(parents=True, exist_ok=True)

    # Process all audio files recursively
    audio_files = []
    for ext in ['.wav', '.mp3', '.flac']:
        audio_files.extend(input_path.rglob(f"*{ext}"))

    logger.info(f"Found {len(audio_files)} audio files")

    for audio_file in audio_files:
        # Create relative output path
        rel_path = audio_file.relative_to(input_path)
        output_file = output_path / rel_path.with_suffix('.npy')
        output_file.parent.mkdir(parents=True, exist_ok=True)

        try:
            processor.process_file(str(audio_file), str(output_file))
        except Exception as e:
            logger.error(f"Error processing {audio_file}: {e}")

    logger.info(f"Preprocessing complete! Saved to {output_path}")


if __name__ == "__main__":
    main()
