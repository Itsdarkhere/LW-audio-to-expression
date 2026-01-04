#!/usr/bin/env python3
"""
Evaluate trained model
"""

import sys
from pathlib import Path
import argparse
import yaml
import logging
import torch
import numpy as np
from tqdm import tqdm

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.models import LightweightAudio2Face
from src.data import Audio2BlendshapeDataset
from src.utils.visualization import plot_blendshapes, plot_comparison

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def evaluate_model(model, dataset, device, num_samples=10):
    """Evaluate model on dataset"""
    model.eval()

    total_mse = 0
    total_mae = 0
    predictions = []
    targets = []

    with torch.no_grad():
        for idx in tqdm(range(len(dataset)), desc="Evaluating"):
            sample = dataset[idx]

            audio = sample['audio'].unsqueeze(0).to(device)
            target = sample['blendshapes'].unsqueeze(0).to(device)

            # Predict
            pred = model(audio)

            # Compute metrics
            mse = torch.mean((pred - target) ** 2).item()
            mae = torch.mean(torch.abs(pred - target)).item()

            total_mse += mse
            total_mae += mae

            # Save first N samples for visualization
            if idx < num_samples:
                predictions.append(pred.cpu().numpy()[0])
                targets.append(target.cpu().numpy()[0])

    avg_mse = total_mse / len(dataset)
    avg_mae = total_mae / len(dataset)

    logger.info(f"\nEvaluation Results:")
    logger.info(f"  MSE: {avg_mse:.6f}")
    logger.info(f"  MAE: {avg_mae:.6f}")
    logger.info(f"  RMSE: {np.sqrt(avg_mse):.6f}")

    return predictions, targets, avg_mse, avg_mae


def main():
    parser = argparse.ArgumentParser(description="Evaluate model")
    parser.add_argument("--config", default="configs/config.yaml")
    parser.add_argument("--checkpoint", required=True, help="Model checkpoint")
    parser.add_argument("--test-dir", help="Test data directory")
    parser.add_argument("--visualize", action="store_true", help="Create visualizations")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    # Load config
    with open(args.config) as f:
        config = yaml.safe_load(f)

    device = torch.device(args.device)

    # Load model
    logger.info("Loading model...")
    model_config = config['model']
    model = LightweightAudio2Face(
        input_dim=model_config['input_dim'],
        output_dim=model_config['output_dim'],
        hidden_dim=model_config['hidden_dim'],
        num_layers=model_config['num_layers'],
        dropout=model_config['dropout'],
        bidirectional=model_config['bidirectional'],
    )

    checkpoint = torch.load(args.checkpoint, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.to(device)
    model.eval()

    logger.info(f"Model parameters: {model.count_parameters():,}")

    # Load test data
    test_dir = args.test_dir or config['data']['processed_dir']
    audio_dir = Path(test_dir) / 'audio'

    # Get test file IDs
    audio_files = list(audio_dir.rglob('*.npy'))
    file_ids = [str(f.relative_to(audio_dir).with_suffix('')) for f in audio_files]

    logger.info(f"Found {len(file_ids)} test samples")

    # Create dataset
    dataset = Audio2BlendshapeDataset(
        audio_dir=str(audio_dir),
        blendshape_dir=config['data']['audio2face_outputs_dir'],
        file_ids=file_ids[:100],  # Limit for faster evaluation
        augment=False,
    )

    # Evaluate
    predictions, targets, mse, mae = evaluate_model(model, dataset, device, num_samples=5)

    # Visualize if requested
    if args.visualize:
        output_dir = Path("outputs/evaluation")
        output_dir.mkdir(parents=True, exist_ok=True)

        for idx, (pred, target) in enumerate(zip(predictions, targets)):
            plot_path = output_dir / f"sample_{idx}_comparison.png"
            plot_blendshapes(pred, target, save_path=str(plot_path), show_n=10)

        logger.info(f"Visualizations saved to {output_dir}")


if __name__ == "__main__":
    main()
