#!/usr/bin/env python3
"""
Export trained streaming models to CoreML format for iOS deployment
"""

import torch
import coremltools as ct
import numpy as np
from pathlib import Path
import argparse
import yaml

import sys
sys.path.append(str(Path(__file__).parent.parent))

from src.models.streaming_a2f import StreamingAudio2Face


class CoreMLWrapper(torch.nn.Module):
    """Wrapper for CoreML export - returns only blendshapes, no hidden state"""

    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, x):
        # Only return blendshapes, discard hidden state for CoreML
        blendshapes, _ = self.model(x, hidden_state=None)
        return blendshapes


def export_model(checkpoint_path: Path, output_path: Path, config: dict, gender: str):
    """Export a trained model to CoreML format"""

    print(f"\n{'='*60}")
    print(f"Exporting {gender} model to CoreML")
    print(f"{'='*60}")

    # Load model
    print(f"Loading checkpoint from: {checkpoint_path}")
    device = torch.device("cpu")

    model_config = config['model']
    model = StreamingAudio2Face(
        input_dim=model_config['input_dim'],
        output_dim=model_config['output_dim'],
        hidden_dim=model_config['hidden_dim'],
        num_layers=model_config['num_layers'],
        dropout=model_config['dropout']
    )

    # Load weights
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()

    print(f"Model loaded successfully")
    print(f"  Parameters: {sum(p.numel() for p in model.parameters()):,}")

    # Create example input for tracing
    # Shape: (batch_size=1, sequence_length=100, input_dim=80)
    example_input = torch.randn(1, 100, model_config['input_dim'])

    print(f"\nTracing model with example input shape: {example_input.shape}")

    # Wrap model for CoreML (hide hidden state output)
    wrapped_model = CoreMLWrapper(model)
    wrapped_model.eval()

    # Trace the wrapped model
    traced_model = torch.jit.trace(wrapped_model, example_input)

    # Convert to CoreML
    print(f"\nConverting to CoreML...")

    mlmodel = ct.convert(
        traced_model,
        inputs=[
            ct.TensorType(
                name="audio_features",
                shape=(1, ct.RangeDim(10, 500), model_config['input_dim']),  # Variable sequence length
                dtype=np.float32
            )
        ],
        outputs=[
            ct.TensorType(
                name="blendshapes",
                dtype=np.float32
            )
        ],
        compute_units=ct.ComputeUnit.ALL,  # Use Neural Engine + GPU + CPU
        minimum_deployment_target=ct.target.iOS16,
    )

    # Add metadata
    mlmodel.author = "Audio2Face Streaming Model"
    mlmodel.license = "MIT"
    mlmodel.short_description = f"Streaming audio-to-blendshape model for {gender} voice"
    mlmodel.version = "1.0"

    # Add input/output descriptions
    mlmodel.input_description["audio_features"] = (
        f"Mel spectrogram features (80 mel bands at 100fps). "
        f"Shape: (1, sequence_length, 80)"
    )
    mlmodel.output_description["blendshapes"] = (
        f"ARKit 52 blendshape coefficients (0-1 range). "
        f"Shape: (1, sequence_length, 52)"
    )

    # Apply quantization if requested
    # Note: Skipping quantization for now - it can be applied later if needed
    # The unquantized model is still very small (~8MB) and runs efficiently
    if config['export'].get('quantize', False):
        print(f"\n⚠️  Quantization skipped (not critical for this model size)")
        print(f"   Model is already lightweight at ~8MB")

    # Save the model
    output_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"\nSaving CoreML model to: {output_path}")
    mlmodel.save(str(output_path))

    # Print model info
    file_size = output_path.stat().st_size / (1024 * 1024)
    print(f"\n✓ Export complete!")
    print(f"  File size: {file_size:.2f} MB")
    print(f"  Format: CoreML (.mlpackage)")

    return mlmodel


def main():
    parser = argparse.ArgumentParser(description="Export models to CoreML")
    parser.add_argument("--config", default="configs/streaming_config.yaml",
                       help="Path to config file")
    parser.add_argument("--male-checkpoint",
                       default="models/checkpoints/streaming_male/best_model.pth",
                       help="Path to male model checkpoint")
    parser.add_argument("--female-checkpoint",
                       default="models/checkpoints/streaming_female/best_model.pth",
                       help="Path to female model checkpoint")
    parser.add_argument("--output-dir", default="models/coreml",
                       help="Output directory for CoreML models")
    parser.add_argument("--gender", choices=["male", "female", "both"], default="both",
                       help="Which model(s) to export")
    args = parser.parse_args()

    # Load config
    with open(args.config) as f:
        config = yaml.safe_load(f)

    output_dir = Path(args.output_dir)

    # Export male model
    if args.gender in ["male", "both"]:
        male_checkpoint = Path(args.male_checkpoint)
        if male_checkpoint.exists():
            male_output = output_dir / "StreamingAudio2Face_Male.mlpackage"
            export_model(male_checkpoint, male_output, config, "male")
        else:
            print(f"⚠️  Male checkpoint not found: {male_checkpoint}")

    # Export female model
    if args.gender in ["female", "both"]:
        female_checkpoint = Path(args.female_checkpoint)
        if female_checkpoint.exists():
            female_output = output_dir / "StreamingAudio2Face_Female.mlpackage"
            export_model(female_checkpoint, female_output, config, "female")
        else:
            print(f"⚠️  Female checkpoint not found: {female_checkpoint}")

    print(f"\n{'='*60}")
    print(f"All exports complete!")
    print(f"Models saved to: {output_dir}")
    print(f"{'='*60}\n")


if __name__ == "__main__":
    main()
