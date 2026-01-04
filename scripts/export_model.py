#!/usr/bin/env python3
"""
Export trained model to CoreML
"""

import sys
from pathlib import Path
import argparse
import yaml
import logging
import torch

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.models import LightweightAudio2Face
from src.export import convert_to_coreml

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def load_model_from_checkpoint(checkpoint_path: str, config: dict) -> torch.nn.Module:
    """Load model from checkpoint"""
    model_config = config['model']

    model = LightweightAudio2Face(
        input_dim=model_config['input_dim'],
        output_dim=model_config['output_dim'],
        hidden_dim=model_config['hidden_dim'],
        num_layers=model_config['num_layers'],
        dropout=model_config['dropout'],
        bidirectional=model_config['bidirectional'],
    )

    checkpoint = torch.load(checkpoint_path, map_location='cpu')
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()

    logger.info(f"Loaded model from {checkpoint_path}")
    logger.info(f"Trained for {checkpoint['epoch']} epochs")
    logger.info(f"Best validation loss: {checkpoint['best_val_loss']:.6f}")

    return model


def main():
    parser = argparse.ArgumentParser(description="Export model to CoreML")
    parser.add_argument("--config", default="configs/config.yaml", help="Config file")
    parser.add_argument("--checkpoint", required=True, help="Model checkpoint path")
    parser.add_argument("--output", default="models/Audio2Face_lightweight.mlpackage",
                       help="Output CoreML model path")
    parser.add_argument("--test", action="store_true", help="Test exported model")
    args = parser.parse_args()

    # Load config
    with open(args.config) as f:
        config = yaml.safe_load(f)

    # Load model
    logger.info("Loading model...")
    model = load_model_from_checkpoint(args.checkpoint, config)
    logger.info(f"Model parameters: {model.count_parameters():,}")

    # Export config
    export_config = config['export']

    # Convert to CoreML
    logger.info("Converting to CoreML...")
    output_path = convert_to_coreml(
        model=model,
        output_path=args.output,
        quantize=export_config['quantize'],
        quantization_bits=export_config['quantization_bits'],
        minimum_deployment_target=export_config['target_platform'],
        compute_units=export_config['compute_units'],
    )

    logger.info(f"CoreML model saved to: {output_path}")

    # Test if requested
    if args.test:
        from src.export.coreml_converter import test_coreml_model
        logger.info("\nTesting CoreML model...")
        test_coreml_model(output_path)

    logger.info("\nExport complete!")


if __name__ == "__main__":
    main()
