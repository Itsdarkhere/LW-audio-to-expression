"""Configuration utilities"""

import yaml
from pathlib import Path
from typing import Dict, Any


def load_config(config_path: str) -> Dict[str, Any]:
    """
    Load configuration from YAML file

    Args:
        config_path: Path to config file

    Returns:
        Configuration dictionary
    """
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    return config


def save_config(config: Dict[str, Any], output_path: str):
    """
    Save configuration to YAML file

    Args:
        config: Configuration dictionary
        output_path: Path to save config
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, 'w') as f:
        yaml.dump(config, f, default_flow_style=False)


def get_default_config() -> Dict[str, Any]:
    """Get default configuration"""
    return {
        'data': {
            'raw_audio_dir': 'data/raw/audio',
            'audio2face_outputs_dir': 'data/audio2face_outputs',
            'processed_dir': 'data/processed',
            'train_split': 0.85,
            'val_split': 0.10,
            'test_split': 0.05,
        },
        'audio': {
            'sample_rate': 16000,
            'n_mels': 80,
            'n_fft': 1024,
            'hop_length': 160,
            'win_length': 400,
            'fmin': 0,
            'fmax': 8000,
        },
        'model': {
            'input_dim': 80,
            'output_dim': 52,
            'hidden_dim': 256,
            'num_layers': 4,
            'dropout': 0.2,
            'bidirectional': False,
        },
        'training': {
            'batch_size': 16,
            'num_epochs': 50,
            'learning_rate': 0.001,
            'weight_decay': 0.0001,
            'gradient_clip': 1.0,
            'mse_weight': 1.0,
            'velocity_weight': 0.1,
            'scheduler': {
                'mode': 'min',
                'factor': 0.5,
                'patience': 3,
                'min_lr': 0.00001,
            },
            'early_stopping': {
                'patience': 10,
                'min_delta': 0.0001,
            },
        },
        'export': {
            'quantize': True,
            'quantization_bits': 8,
            'target_platform': 'ios16',
            'compute_units': 'ALL',
        },
    }
