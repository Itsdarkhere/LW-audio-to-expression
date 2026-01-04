#!/usr/bin/env python3
"""
Convert 71-blendshape Audio2Face data to 52-blendshape ARKit format
Removes the extra 19 blendshapes (advanced tongue/head controls)
"""

import numpy as np
from pathlib import Path
from tqdm import tqdm
import argparse

# ARKit standard 52 blendshapes (first 52 from Audio2Face output)
# Everything after index 51 (TongueOut) is Audio2Face extensions
ARKIT_SLICE = slice(0, 52)


def convert_file(input_path: Path, output_path: Path):
    """Convert a single .npy file from 71 to 52 blendshapes"""
    # Load 71-blendshape data
    data = np.load(input_path)

    if data.shape[1] == 52:
        # Already 52, just copy
        np.save(output_path, data)
        return 'already_52'

    elif data.shape[1] == 71:
        # Slice to first 52 (ARKit standard)
        arkit_data = data[:, ARKIT_SLICE]
        output_path.parent.mkdir(parents=True, exist_ok=True)
        np.save(output_path, arkit_data)
        return 'converted'

    else:
        raise ValueError(f"Unexpected shape: {data.shape} (expected Nx71 or Nx52)")


def main():
    parser = argparse.ArgumentParser(description="Convert Audio2Face 71 to ARKit 52")
    parser.add_argument("--input-dir", default="data/audio2face_outputs",
                       help="Input directory with 71-blendshape .npy files")
    parser.add_argument("--output-dir", default="data/audio2face_outputs_arkit52",
                       help="Output directory for 52-blendshape .npy files")
    parser.add_argument("--overwrite", action="store_true",
                       help="Overwrite existing output files")
    args = parser.parse_args()

    input_dir = Path(args.input_dir)
    output_dir = Path(args.output_dir)

    # Find all .npy files
    npy_files = list(input_dir.rglob("*.npy"))
    print(f"Found {len(npy_files)} .npy files")

    converted = 0
    already_52 = 0
    skipped = 0

    for input_file in tqdm(npy_files, desc="Converting"):
        # Create matching output path
        rel_path = input_file.relative_to(input_dir)
        output_file = output_dir / rel_path

        # Skip if exists and not overwrite
        if output_file.exists() and not args.overwrite:
            skipped += 1
            continue

        try:
            result = convert_file(input_file, output_file)
            if result == 'converted':
                converted += 1
            elif result == 'already_52':
                already_52 += 1
        except Exception as e:
            print(f"\nError processing {input_file}: {e}")
            continue

    print(f"\nConversion complete!")
    print(f"  Converted (71→52): {converted}")
    print(f"  Already 52: {already_52}")
    print(f"  Skipped (exists): {skipped}")
    print(f"\nOutput saved to: {output_dir}")


if __name__ == "__main__":
    main()
