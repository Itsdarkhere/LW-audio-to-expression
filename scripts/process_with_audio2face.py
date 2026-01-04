#!/usr/bin/env python3
"""
Process audio files through NVIDIA Audio2Face-3D API
Generates blendshape sequences for training
"""

import os
import sys
from pathlib import Path
import requests
import numpy as np
from tqdm import tqdm
import time
import argparse
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def process_audio_file(
    audio_path: Path,
    api_key: str,
    api_url: str = "https://integrate.api.nvidia.com/v1/audio/nvidia/audio2face-3d",
    output_fps: int = 100,
) -> np.ndarray:
    """
    Send audio to Audio2Face-3D API and get blendshapes

    Args:
        audio_path: Path to audio file (.wav)
        api_key: NVIDIA API key
        api_url: API endpoint
        output_fps: Target frame rate for blendshapes

    Returns:
        blendshapes: Array of shape (time_frames, 52)
    """
    # Read audio file
    with open(audio_path, 'rb') as f:
        audio_data = f.read()

    # Prepare request
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Accept": "application/json",
    }

    # API typically expects multipart/form-data
    files = {
        'audio': (audio_path.name, audio_data, 'audio/wav')
    }

    # Optional parameters
    data = {
        'fps': output_fps,  # Frame rate
        'model_version': 'v3.0',  # or 'v2.3' for regression model
    }

    try:
        # Send request
        response = requests.post(
            api_url,
            headers=headers,
            files=files,
            data=data,
            timeout=120  # 2 minute timeout
        )

        response.raise_for_status()

        # Parse response
        result = response.json()

        # Extract blendshapes
        # Format depends on API response structure
        # Common formats:
        if 'blendshapes' in result:
            blendshapes = np.array(result['blendshapes'])
        elif 'predictions' in result:
            blendshapes = np.array(result['predictions'])
        elif 'data' in result and 'blendshapes' in result['data']:
            blendshapes = np.array(result['data']['blendshapes'])
        else:
            raise ValueError(f"Unexpected response format: {result.keys()}")

        # Validate shape
        if blendshapes.ndim != 2:
            raise ValueError(f"Expected 2D array, got shape {blendshapes.shape}")

        if blendshapes.shape[1] != 52:
            logger.warning(f"Expected 52 blendshapes, got {blendshapes.shape[1]}")

        return blendshapes

    except requests.exceptions.HTTPError as e:
        logger.error(f"HTTP error: {e}")
        logger.error(f"Response: {e.response.text}")
        raise
    except Exception as e:
        logger.error(f"Error processing {audio_path}: {e}")
        raise


def process_directory(
    input_dir: str,
    output_dir: str,
    api_key: str,
    api_url: str,
    batch_delay: float = 0.5,
    skip_existing: bool = True,
):
    """
    Process all audio files in a directory

    Args:
        input_dir: Directory with audio files
        output_dir: Directory to save blendshapes
        api_key: NVIDIA API key
        api_url: API endpoint
        batch_delay: Delay between requests (seconds)
        skip_existing: Skip files that already have outputs
    """
    input_path = Path(input_dir)
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    # Find all audio files
    audio_files = []
    for ext in ['.wav', '.mp3', '.flac']:
        audio_files.extend(input_path.rglob(f"*{ext}"))

    logger.info(f"Found {len(audio_files)} audio files")

    # Process each file
    processed = 0
    skipped = 0
    failed = 0

    for audio_file in tqdm(audio_files, desc="Processing audio"):
        # Create matching output path
        rel_path = audio_file.relative_to(input_path)
        output_file = output_path / rel_path.with_suffix('.npy')
        output_file.parent.mkdir(parents=True, exist_ok=True)

        # Skip if exists
        if skip_existing and output_file.exists():
            skipped += 1
            continue

        try:
            # Process audio
            blendshapes = process_audio_file(
                audio_file,
                api_key,
                api_url
            )

            # Save blendshapes
            np.save(output_file, blendshapes)

            processed += 1

            # Rate limiting
            time.sleep(batch_delay)

        except Exception as e:
            logger.error(f"Failed to process {audio_file}: {e}")
            failed += 1
            continue

    logger.info(f"\nProcessing complete!")
    logger.info(f"  Processed: {processed}")
    logger.info(f"  Skipped: {skipped}")
    logger.info(f"  Failed: {failed}")


def main():
    parser = argparse.ArgumentParser(description="Process audio with Audio2Face-3D")
    parser.add_argument("--input-dir", default="data/raw/audio", help="Input audio directory")
    parser.add_argument("--output-dir", default="data/audio2face_outputs", help="Output directory")
    parser.add_argument("--api-key", help="NVIDIA API key (or set NVIDIA_API_KEY env var)")
    parser.add_argument("--api-url",
                       default="https://integrate.api.nvidia.com/v1/audio/nvidia/audio2face-3d",
                       help="API endpoint")
    parser.add_argument("--batch-delay", type=float, default=0.5, help="Delay between requests")
    parser.add_argument("--skip-existing", action="store_true", default=True, help="Skip existing outputs")
    args = parser.parse_args()

    # Get API key
    api_key = args.api_key or os.getenv('NVIDIA_API_KEY')
    if not api_key:
        logger.error("Please provide API key via --api-key or NVIDIA_API_KEY env var")
        logger.error("Get your API key from: https://build.nvidia.com/nvidia/audio2face-3d")
        sys.exit(1)

    logger.info("Processing audio files with Audio2Face-3D")
    logger.info(f"Input: {args.input_dir}")
    logger.info(f"Output: {args.output_dir}")

    # Process
    process_directory(
        input_dir=args.input_dir,
        output_dir=args.output_dir,
        api_key=api_key,
        api_url=args.api_url,
        batch_delay=args.batch_delay,
        skip_existing=args.skip_existing,
    )


if __name__ == "__main__":
    main()
