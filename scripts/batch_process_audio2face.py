#!/usr/bin/env python3
"""
Batch process audio files through NVIDIA Audio2Face-3D using their gRPC client
"""

import os
import sys
from pathlib import Path
import subprocess
import argparse
from tqdm import tqdm
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


# Function IDs for different models (with tongue animation)
MODELS = {
    'mark': '8efc55f5-6f00-424e-afe9-26212cd2c630',
    'claire': '0961a6da-fb9e-4f2e-8491-247e5fd7bf8d',
    'james': '9327c39f-a361-4e02-bd72-e11b4c9b7b5e',
}


def process_single_audio(
    audio_path: Path,
    output_dir: Path,
    api_key: str,
    model: str = 'claire',
    client_script: str = 'Audio2Face-3D-Samples/scripts/audio2face_3d_api_client/nim_a2f_3d_client.py',
    config_file: str = None,
):
    """
    Process a single audio file using NVIDIA's client

    Args:
        audio_path: Path to audio file
        output_dir: Where to save output
        api_key: NVIDIA API key
        model: Model name (mark, claire, or james)
        client_script: Path to nim_a2f_3d_client.py
        config_file: Path to config yaml (optional)
    """
    # Get function ID
    function_id = MODELS.get(model.lower())
    if not function_id:
        raise ValueError(f"Unknown model: {model}. Use: {list(MODELS.keys())}")

    # Default config file
    if config_file is None:
        config_base = Path(client_script).parent / 'config'
        config_file = config_base / f'config_{model.lower()}.yml'

    # Create output directory
    output_dir.mkdir(parents=True, exist_ok=True)

    # Convert to absolute paths
    client_script_abs = Path(client_script).resolve()
    audio_path_abs = Path(audio_path).resolve()
    config_file_abs = Path(config_file).resolve()

    # Build command with absolute paths
    cmd = [
        'python3',
        str(client_script_abs),
        str(audio_path_abs),
        str(config_file_abs),
        '--apikey', api_key,
        '--function-id', function_id,
    ]

    # Run client from its directory (it saves output files there)
    result = subprocess.run(
        cmd,
        cwd=str(client_script_abs.parent),
        capture_output=True,
        text=True,
    )

    if result.returncode != 0:
        raise RuntimeError(f"Client failed: {result.stderr}")

    # The client saves files in timestamped directories
    # Find the most recent directory (just created)
    client_dir = Path(client_script).parent

    # Find all timestamped directories
    timestamp_dirs = sorted([d for d in client_dir.glob('????????_??????_*') if d.is_dir()],
                           key=lambda x: x.stat().st_mtime, reverse=True)

    if not timestamp_dirs:
        raise RuntimeError(f"No output directory generated for {audio_path}")

    # Get the most recent directory
    output_timestamp_dir = timestamp_dirs[0]
    csv_file = output_timestamp_dir / 'animation_frames.csv'

    if csv_file.exists():
        # Parse CSV and convert to numpy (for training)
        import pandas as pd
        import numpy as np

        df = pd.read_csv(csv_file)

        # Extract blendshape columns (exclude timeCode and index)
        # The CSV has structure: index, timeCode, blendShapes.{name1}, blendShapes.{name2}, ...
        blendshape_cols = [col for col in df.columns if col.startswith('blendShapes.')]
        blendshapes = df[blendshape_cols].values

        # Save as .npy for training
        output_name = audio_path.stem
        npy_file = output_dir / f"{output_name}.npy"
        np.save(npy_file, blendshapes)

        # Clean up the timestamp directory
        import shutil
        shutil.rmtree(output_timestamp_dir)

        return npy_file
    else:
        raise RuntimeError(f"No animation_frames.csv found in {output_timestamp_dir}")


def batch_process(
    input_dir: str,
    output_dir: str,
    api_key: str,
    model: str = 'claire',
    skip_existing: bool = True,
):
    """
    Batch process all audio files

    Args:
        input_dir: Directory with audio files
        output_dir: Directory to save outputs
        api_key: NVIDIA API key
        model: Model to use (mark, claire, james)
        skip_existing: Skip already processed files
    """
    input_path = Path(input_dir)
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    # Find all audio files
    audio_files = []
    for ext in ['.wav', '.mp3']:
        audio_files.extend(input_path.rglob(f"*{ext}"))

    logger.info(f"Found {len(audio_files)} audio files")

    # Check client exists
    client_script = 'Audio2Face-3D-Samples/scripts/audio2face_3d_api_client/nim_a2f_3d_client.py'
    if not Path(client_script).exists():
        logger.error(f"Client not found at {client_script}")
        logger.error("Run: bash scripts/setup_audio2face_client.sh")
        sys.exit(1)

    # Process each file
    processed = 0
    skipped = 0
    failed = 0

    for audio_file in tqdm(audio_files, desc=f"Processing with {model}"):
        # Create matching output path
        rel_path = audio_file.relative_to(input_path)
        file_output_dir = output_path / rel_path.parent
        output_file = file_output_dir / f"{audio_file.stem}.npy"

        # Skip if exists
        if skip_existing and output_file.exists():
            skipped += 1
            continue

        try:
            process_single_audio(
                audio_file,
                file_output_dir,
                api_key,
                model,
                client_script
            )
            processed += 1

        except Exception as e:
            logger.error(f"Failed to process {audio_file}: {e}")
            failed += 1
            continue

    logger.info(f"\nProcessing complete!")
    logger.info(f"  Processed: {processed}")
    logger.info(f"  Skipped: {skipped}")
    logger.info(f"  Failed: {failed}")


def main():
    parser = argparse.ArgumentParser(description="Batch process with Audio2Face-3D")
    parser.add_argument("--input-dir", default="data/raw/audio", help="Input audio directory")
    parser.add_argument("--output-dir", default="data/audio2face_outputs", help="Output directory")
    parser.add_argument("--api-key", help="NVIDIA API key (or set NVIDIA_API_KEY)")
    parser.add_argument("--model", default="claire", choices=['mark', 'claire', 'james'],
                       help="Model to use")
    parser.add_argument("--skip-existing", action="store_true", default=True)
    args = parser.parse_args()

    # Get API key
    api_key = args.api_key or os.getenv('NVIDIA_API_KEY')
    if not api_key:
        logger.error("Please provide API key via --api-key or NVIDIA_API_KEY env var")
        sys.exit(1)

    logger.info(f"Using model: {args.model}")
    logger.info(f"Function ID: {MODELS[args.model]}")

    batch_process(
        input_dir=args.input_dir,
        output_dir=args.output_dir,
        api_key=api_key,
        model=args.model,
        skip_existing=args.skip_existing,
    )


if __name__ == "__main__":
    main()
