#!/usr/bin/env python3
"""
Train the lightweight audio-to-blendshape model
"""

import sys
from pathlib import Path
import argparse
import yaml
import logging
import torch
from torch.utils.data import DataLoader, random_split

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.models import LightweightAudio2Face
from src.data import Audio2BlendshapeDataset, collate_fn
from src.training import Trainer

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def prepare_datasets(config: dict):
    """Prepare train/val/test datasets"""
    data_config = config['data']

    # Get all file IDs
    audio_dir = Path(data_config['processed_dir']) / 'audio'
    audio_files = list(audio_dir.rglob('*.npy'))

    file_ids = []
    for audio_file in audio_files:
        rel_path = audio_file.relative_to(audio_dir)
        file_id = str(rel_path.with_suffix(''))
        file_ids.append(file_id)

    logger.info(f"Found {len(file_ids)} training samples")

    # Split data
    train_split = data_config['train_split']
    val_split = data_config['val_split']

    train_size = int(len(file_ids) * train_split)
    val_size = int(len(file_ids) * val_split)
    test_size = len(file_ids) - train_size - val_size

    train_ids, val_ids, test_ids = random_split(
        file_ids,
        [train_size, val_size, test_size],
        generator=torch.Generator().manual_seed(42)
    )

    logger.info(f"Split: {train_size} train, {val_size} val, {test_size} test")

    # Create datasets
    train_dataset = Audio2BlendshapeDataset(
        audio_dir=str(audio_dir),
        blendshape_dir=data_config['audio2face_outputs_dir'],
        file_ids=list(train_ids),
        augment=True,
    )

    val_dataset = Audio2BlendshapeDataset(
        audio_dir=str(audio_dir),
        blendshape_dir=data_config['audio2face_outputs_dir'],
        file_ids=list(val_ids),
        augment=False,
    )

    return train_dataset, val_dataset


def main():
    parser = argparse.ArgumentParser(description="Train lightweight audio2face model")
    parser.add_argument("--config", default="configs/config.yaml", help="Config file")
    parser.add_argument("--resume", help="Resume from checkpoint")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    # Load config
    with open(args.config) as f:
        config = yaml.safe_load(f)

    logger.info(f"Using device: {args.device}")

    # Prepare datasets
    logger.info("Preparing datasets...")
    train_dataset, val_dataset = prepare_datasets(config)

    # Create data loaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=config['training']['batch_size'],
        shuffle=True,
        num_workers=4,
        collate_fn=collate_fn,
        pin_memory=True if args.device == 'cuda' else False,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=config['training']['batch_size'],
        shuffle=False,
        num_workers=4,
        collate_fn=collate_fn,
        pin_memory=True if args.device == 'cuda' else False,
    )

    # Create model
    logger.info("Creating model...")
    model_config = config['model']
    model = LightweightAudio2Face(
        input_dim=model_config['input_dim'],
        output_dim=model_config['output_dim'],
        hidden_dim=model_config['hidden_dim'],
        num_layers=model_config['num_layers'],
        dropout=model_config['dropout'],
        bidirectional=model_config['bidirectional'],
    )

    logger.info(f"Model parameters: {model.count_parameters():,}")

    # Create trainer
    device = torch.device(args.device)
    trainer = Trainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        config=config,
        device=device,
    )

    # Resume from checkpoint if provided
    if args.resume:
        logger.info(f"Resuming from checkpoint: {args.resume}")
        trainer.load_checkpoint(args.resume)

    # Train
    logger.info("Starting training...")
    trainer.train()

    logger.info("Training complete!")


if __name__ == "__main__":
    main()
