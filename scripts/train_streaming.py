#!/usr/bin/env python3
"""
Train the streaming audio-to-blendshape model
Optimized for word-by-word inference (OpenAI Realtime API)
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

from src.models import StreamingAudio2Face
from src.data import StreamingAudio2BlendshapeDataset, streaming_collate_fn
from src.data.weighted_sampler import create_weighted_sampler
from src.training import Trainer

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def prepare_datasets(config: dict, gender_filter: str = None):
    """Prepare train/val/test datasets with streaming support

    Args:
        config: Configuration dictionary
        gender_filter: 'male' or 'female' to train on specific gender only
    """
    data_config = config['data']

    # Get all file IDs
    audio_dir = Path(data_config['processed_dir']) / 'audio'
    audio_files = list(audio_dir.rglob('*.npy'))

    file_ids = []
    for audio_file in audio_files:
        rel_path = audio_file.relative_to(audio_dir)
        file_id = str(rel_path.with_suffix(''))

        # Filter by gender if specified
        if gender_filter:
            if gender_filter.lower() not in str(rel_path).lower():
                continue

        file_ids.append(file_id)

    logger.info(f"Found {len(file_ids)} training samples" +
                (f" ({gender_filter} voice only)" if gender_filter else ""))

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

    # Get streaming config
    streaming_config = config.get('streaming', {})

    # Create streaming datasets
    train_dataset = StreamingAudio2BlendshapeDataset(
        audio_dir=str(audio_dir),
        blendshape_dir=data_config['audio2face_outputs_dir'],
        file_ids=list(train_ids),
        chunk_mode=streaming_config.get('chunk_mode', 'mixed'),
        min_chunk_size=streaming_config.get('min_chunk_size', 10),
        max_chunk_size=streaming_config.get('max_chunk_size', 200),
        augment=True,
    )

    val_dataset = StreamingAudio2BlendshapeDataset(
        audio_dir=str(audio_dir),
        blendshape_dir=data_config['audio2face_outputs_dir'],
        file_ids=list(val_ids),
        chunk_mode='mixed',  # Also test on mixed for validation
        min_chunk_size=streaming_config.get('min_chunk_size', 10),
        max_chunk_size=streaming_config.get('max_chunk_size', 200),
        augment=False,
    )

    return train_dataset, val_dataset


def main():
    parser = argparse.ArgumentParser(description="Train streaming audio2face model")
    parser.add_argument("--config", default="configs/streaming_config.yaml", help="Config file")
    parser.add_argument("--resume", help="Resume from checkpoint")
    parser.add_argument("--device",
                        default="cuda" if torch.cuda.is_available()
                        else ("mps" if torch.backends.mps.is_available() else "cpu"))
    parser.add_argument("--gender", choices=['male', 'female'], help="Train on specific gender only")
    parser.add_argument("--epochs", type=int, help="Override num_epochs from config")
    args = parser.parse_args()

    # Load config
    with open(args.config) as f:
        config = yaml.safe_load(f)

    # Override epochs if specified
    if args.epochs:
        config['training']['num_epochs'] = args.epochs
        logger.info(f"Overriding epochs to: {args.epochs}")

    logger.info(f"Using device: {args.device}")
    logger.info(f"Training mode: STREAMING (for word-by-word inference)")
    if args.gender:
        logger.info(f"Training on {args.gender} voice only")

    # Prepare datasets
    logger.info("Preparing streaming datasets...")
    train_dataset, val_dataset = prepare_datasets(config, gender_filter=args.gender)

    # Log dataset stats
    sample = train_dataset[0]
    logger.info(f"Sample chunk size: {sample['length'].item()} frames")
    logger.info(f"Sample mode: {sample['chunk_mode']}")

    # Create weighted sampler if enabled in config
    train_sampler = None
    use_weighted = config['training'].get('use_weighted_sampler', False)

    if use_weighted:
        logger.info("Creating weighted sampler to prioritize expressive samples...")
        sample_config = config['training'].get('sample_weighting', {})

        train_sampler = create_weighted_sampler(
            train_dataset,
            mode=sample_config.get('mode', 'magnitude'),
            temperature=sample_config.get('temperature', 2.0),
            min_weight=sample_config.get('min_weight', 0.1)
        )
        logger.info(f"Weighted sampling: mode={sample_config.get('mode', 'magnitude')}, "
                   f"temp={sample_config.get('temperature', 2.0)}")

    # Create data loaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=config['training']['batch_size'],
        shuffle=(train_sampler is None),  # Don't shuffle if using sampler
        sampler=train_sampler,
        num_workers=4,
        collate_fn=streaming_collate_fn,
        pin_memory=True if args.device == 'cuda' else False,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=config['training']['batch_size'],
        shuffle=False,
        num_workers=4,
        collate_fn=streaming_collate_fn,
        pin_memory=True if args.device == 'cuda' else False,
    )

    # Create streaming model
    logger.info("Creating streaming model...")
    model_config = config['model']
    model = StreamingAudio2Face(
        input_dim=model_config['input_dim'],
        output_dim=model_config['output_dim'],
        hidden_dim=model_config['hidden_dim'],
        num_layers=model_config['num_layers'],
        dropout=model_config['dropout'],
    )

    logger.info(f"Model parameters: {model.count_parameters():,}")
    logger.info(f"Model type: {model.get_model_info()['architecture']}")

    # Create trainer
    device = torch.device(args.device)

    # Set checkpoint/log dirs
    # Use config checkpoint_dir if specified, otherwise use gender-based default
    training_config = config.get('training', {})
    if 'checkpoint_dir' in training_config:
        checkpoint_dir = training_config['checkpoint_dir']
        log_dir = checkpoint_dir.replace('checkpoints', 'logs')
    else:
        gender_suffix = f"_{args.gender}" if args.gender else ""
        checkpoint_dir = f"models/checkpoints/streaming{gender_suffix}"
        log_dir = f"logs/streaming{gender_suffix}"

    trainer = Trainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        config=config,
        device=device,
        checkpoint_dir=checkpoint_dir,
        log_dir=log_dir,
    )

    # Resume from checkpoint if provided
    if args.resume:
        logger.info(f"Resuming from checkpoint: {args.resume}")
        trainer.load_checkpoint(args.resume)

    # Train
    logger.info("Starting training...")
    logger.info("Note: Model trained on variable-length chunks (10-200 frames)")
    logger.info("This matches OpenAI Realtime API word-by-word streaming!")
    trainer.train()

    logger.info("Training complete!")
    logger.info("Use scripts/export_streaming.py to export for production")


if __name__ == "__main__":
    main()
