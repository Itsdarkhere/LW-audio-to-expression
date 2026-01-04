#!/usr/bin/env python3
"""
FIXED: Convert 71-blendshape Audio2Face data to 52-blendshape ARKit format
Properly maps Audio2Face blendshape names to ARKit indices
"""

import numpy as np
from pathlib import Path
from tqdm import tqdm
import argparse

# Audio2Face 71 blendshape order (from the CSV header)
AUDIO2FACE_NAMES = [
    "EyeBlinkLeft", "EyeLookDownLeft", "EyeLookInLeft", "EyeLookOutLeft", "EyeLookUpLeft",
    "EyeSquintLeft", "EyeWideLeft", "EyeBlinkRight", "EyeLookDownRight", "EyeLookInRight",
    "EyeLookOutRight", "EyeLookUpRight", "EyeSquintRight", "EyeWideRight",
    "JawForward", "JawLeft", "JawRight", "JawOpen",
    "MouthClose", "MouthFunnel", "MouthPucker", "MouthLeft", "MouthRight",
    "MouthSmileLeft", "MouthSmileRight", "MouthFrownLeft", "MouthFrownRight",
    "MouthDimpleLeft", "MouthDimpleRight", "MouthStretchLeft", "MouthStretchRight",
    "MouthRollLower", "MouthRollUpper", "MouthShrugLower", "MouthShrugUpper",
    "MouthPressLeft", "MouthPressRight", "MouthLowerDownLeft", "MouthLowerDownRight",
    "MouthUpperUpLeft", "MouthUpperUpRight",
    "BrowDownLeft", "BrowDownRight", "BrowInnerUp", "BrowOuterUpLeft", "BrowOuterUpRight",
    "CheekPuff", "CheekSquintLeft", "CheekSquintRight",
    "NoseSneerLeft", "NoseSneerRight", "TongueOut",
    # Extra 19 (not in ARKit):
    "HeadRoll", "HeadPitch", "HeadYaw",
    "TongueTipUp", "TongueTipDown", "TongueTipLeft", "TongueTipRight",
    "TongueRollUp", "TongueRollDown", "TongueRollLeft", "TongueRollRight",
    "TongueUp", "TongueDown", "TongueLeft", "TongueRight",
    "TongueIn", "TongueStretch", "TongueWide", "TongueNarrow"
]

# ARKit 52 blendshape order (Ready Player Me order)
ARKIT_NAMES = [
    "browDownLeft", "browDownRight", "browInnerUp", "browOuterUpLeft", "browOuterUpRight",
    "eyeSquintLeft", "eyeSquintRight", "eyeWideLeft", "eyeWideRight",
    "jawForward", "jawLeft", "jawRight",
    "mouthFrownLeft", "mouthFrownRight", "mouthPucker",
    "mouthShrugLower", "mouthShrugUpper",
    "noseSneerLeft", "noseSneerRight",
    "mouthLowerDownLeft", "mouthLowerDownRight",
    "mouthLeft", "mouthRight",
    "eyeLookDownLeft", "eyeLookDownRight",
    "eyeLookUpLeft", "eyeLookUpRight",
    "eyeLookInLeft", "eyeLookInRight",
    "eyeLookOutLeft", "eyeLookOutRight",
    "cheekPuff", "cheekSquintLeft", "cheekSquintRight",
    "jawOpen", "mouthClose", "mouthFunnel",
    "mouthDimpleLeft", "mouthDimpleRight",
    "mouthStretchLeft", "mouthStretchRight",
    "mouthRollLower", "mouthRollUpper",
    "mouthPressLeft", "mouthPressRight",
    "mouthUpperUpLeft", "mouthUpperUpRight",
    "mouthSmileLeft", "mouthSmileRight",
    "tongueOut",
    "eyeBlinkLeft", "eyeBlinkRight"
]

def create_mapping():
    """Create index mapping from Audio2Face to ARKit"""
    # Normalize names for matching (lowercase, no spaces)
    a2f_normalized = {name.lower().replace("_", ""): i for i, name in enumerate(AUDIO2FACE_NAMES)}

    mapping = []
    for arkit_name in ARKIT_NAMES:
        arkit_normalized = arkit_name.lower().replace("_", "")

        if arkit_normalized in a2f_normalized:
            a2f_index = a2f_normalized[arkit_normalized]
            mapping.append(a2f_index)
        else:
            print(f"⚠️ Warning: ARKit blendshape '{arkit_name}' not found in Audio2Face, will use zeros")
            mapping.append(-1)  # Mark as missing

    return mapping

def convert_file(input_path: Path, output_path: Path, mapping):
    """Convert a single .npy file from 71 to 52 blendshapes using proper mapping"""
    # Load 71-blendshape data
    data = np.load(input_path)

    if data.shape[1] == 52:
        # Already 52, just copy
        np.save(output_path, data)
        return 'already_52'

    elif data.shape[1] == 71:
        # Create output array
        num_frames = data.shape[0]
        arkit_data = np.zeros((num_frames, 52), dtype=data.dtype)

        # Map each ARKit blendshape to Audio2Face blendshape
        for arkit_idx, a2f_idx in enumerate(mapping):
            if a2f_idx >= 0:  # Valid mapping
                arkit_data[:, arkit_idx] = data[:, a2f_idx]
            # else: stays zero (missing blendshape)

        output_path.parent.mkdir(parents=True, exist_ok=True)
        np.save(output_path, arkit_data)
        return 'converted'

    else:
        raise ValueError(f"Unexpected shape: {data.shape} (expected Nx71 or Nx52)")


def main():
    parser = argparse.ArgumentParser(description="Convert Audio2Face 71 to ARKit 52 (FIXED mapping)")
    parser.add_argument("--input-dir", default="data/audio2face_outputs",
                       help="Input directory with 71-blendshape .npy files")
    parser.add_argument("--output-dir", default="data/audio2face_outputs_arkit52_fixed",
                       help="Output directory for 52-blendshape .npy files")
    parser.add_argument("--overwrite", action="store_true",
                       help="Overwrite existing output files")
    args = parser.parse_args()

    # Create mapping
    print("Creating Audio2Face → ARKit blendshape mapping...")
    mapping = create_mapping()

    print("\nMapping preview (first 10):")
    for i in range(10):
        a2f_idx = mapping[i]
        if a2f_idx >= 0:
            print(f"  ARKit[{i:2d}] {ARKIT_NAMES[i]:20s} ← A2F[{a2f_idx:2d}] {AUDIO2FACE_NAMES[a2f_idx]}")
        else:
            print(f"  ARKit[{i:2d}] {ARKIT_NAMES[i]:20s} ← MISSING (will be zero)")

    input_dir = Path(args.input_dir)
    output_dir = Path(args.output_dir)

    # Find all .npy files
    npy_files = list(input_dir.rglob("*.npy"))
    print(f"\nFound {len(npy_files)} .npy files")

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
            result = convert_file(input_file, output_file, mapping)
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
    print(f"\n✅ NOW RETRAIN YOUR MODEL using {output_dir} as training data!")


if __name__ == "__main__":
    main()
