"""
Convert PyTorch model to CoreML for deployment on Apple devices
"""

import torch
import coremltools as ct
from coremltools.models.neural_network import quantization_utils
from pathlib import Path
import logging
from typing import Optional, Tuple

logger = logging.getLogger(__name__)


def convert_to_coreml(
    model: torch.nn.Module,
    output_path: str,
    input_shape: Tuple[int, int, int] = (1, 100, 80),
    quantize: bool = True,
    quantization_bits: int = 8,
    minimum_deployment_target: str = "iOS16",
    compute_units: str = "ALL",
) -> str:
    """
    Convert PyTorch model to CoreML

    Args:
        model: Trained PyTorch model
        output_path: Path to save CoreML model (.mlpackage)
        input_shape: Input shape (batch, time, features)
        quantize: Whether to quantize the model
        quantization_bits: Quantization bits (8, 16)
        minimum_deployment_target: Target platform (iOS15, iOS16, macOS12, etc.)
        compute_units: Compute units (ALL, CPU_ONLY, CPU_AND_GPU, CPU_AND_NE)

    Returns:
        Path to saved CoreML model
    """
    logger.info("Converting model to CoreML...")

    # Set model to eval mode
    model.eval()

    # Create example input
    example_input = torch.randn(*input_shape)

    # Trace the model
    logger.info("Tracing model with JIT...")
    traced_model = torch.jit.trace(model, example_input)

    # Map compute units
    compute_units_map = {
        "ALL": ct.ComputeUnit.ALL,
        "CPU_ONLY": ct.ComputeUnit.CPU_ONLY,
        "CPU_AND_GPU": ct.ComputeUnit.CPU_AND_GPU,
        "CPU_AND_NE": ct.ComputeUnit.CPU_AND_NE,
    }
    ct_compute_units = compute_units_map.get(compute_units, ct.ComputeUnit.ALL)

    # Map deployment target
    target_map = {
        "iOS15": ct.target.iOS15,
        "iOS16": ct.target.iOS16,
        "iOS17": ct.target.iOS17,
        "macOS12": ct.target.macOS12,
        "macOS13": ct.target.macOS13,
    }
    ct_target = target_map.get(minimum_deployment_target, ct.target.iOS16)

    # Convert to CoreML
    logger.info("Converting to CoreML format...")
    coreml_model = ct.convert(
        traced_model,
        inputs=[
            ct.TensorType(
                name="audio_features",
                shape=(1, ct.RangeDim(1, 10000), 80),  # Variable length sequences
                dtype=float,
            )
        ],
        outputs=[
            ct.TensorType(
                name="blendshapes",
                dtype=float,
            )
        ],
        minimum_deployment_target=ct_target,
        compute_units=ct_compute_units,
    )

    # Add model metadata
    coreml_model.author = "Lightweight Audio-to-Expression"
    coreml_model.short_description = "Converts audio mel spectrograms to facial blendshapes"
    coreml_model.version = "1.0"

    # Add input/output descriptions
    coreml_model.input_description["audio_features"] = (
        "Mel spectrogram features (80 bands) from 16kHz audio"
    )
    coreml_model.output_description["blendshapes"] = (
        "52 ARKit blendshape coefficients (0-1 range)"
    )

    # Quantize if requested
    if quantize:
        logger.info(f"Quantizing model to {quantization_bits} bits...")

        if quantization_bits == 8:
            # Int8 quantization
            coreml_model = quantization_utils.quantize_weights(
                coreml_model,
                nbits=8,
                quantization_mode="linear"
            )
        elif quantization_bits == 16:
            # Float16 quantization
            coreml_model = quantization_utils.quantize_weights(
                coreml_model,
                nbits=16,
                quantization_mode="linear"
            )

    # Save model
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    logger.info(f"Saving CoreML model to {output_path}...")
    coreml_model.save(str(output_path))

    # Get model size
    if output_path.suffix == '.mlpackage':
        # For mlpackage, estimate from weights
        try:
            import os
            model_size = sum(
                os.path.getsize(os.path.join(dirpath, filename))
                for dirpath, _, filenames in os.walk(output_path)
                for filename in filenames
            )
            size_mb = model_size / (1024 * 1024)
            logger.info(f"Model size: {size_mb:.2f} MB")
        except:
            pass

    logger.info("CoreML conversion completed!")
    return str(output_path)


def test_coreml_model(model_path: str, test_input: Optional[torch.Tensor] = None):
    """
    Test CoreML model inference

    Args:
        model_path: Path to CoreML model
        test_input: Optional test input tensor
    """
    import coremltools as ct
    import numpy as np

    logger.info(f"Loading CoreML model from {model_path}...")
    model = ct.models.MLModel(model_path)

    # Print model info
    logger.info("Model specification:")
    logger.info(f"  Inputs: {model.input_description}")
    logger.info(f"  Outputs: {model.output_description}")

    # Create test input if not provided
    if test_input is None:
        test_input = np.random.randn(1, 100, 80).astype(np.float32)
    else:
        test_input = test_input.cpu().numpy()

    # Run prediction
    logger.info("Running test prediction...")
    output = model.predict({"audio_features": test_input})

    logger.info(f"Input shape: {test_input.shape}")
    logger.info(f"Output shape: {output['blendshapes'].shape}")
    logger.info(f"Output range: [{output['blendshapes'].min():.3f}, {output['blendshapes'].max():.3f}]")

    return output


if __name__ == "__main__":
    print("CoreML converter - use export_model.py script")
