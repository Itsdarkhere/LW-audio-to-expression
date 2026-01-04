"""Visualization utilities"""

import matplotlib.pyplot as plt
import numpy as np
import torch
from pathlib import Path
from typing import Optional, List


def plot_blendshapes(
    pred: np.ndarray,
    target: Optional[np.ndarray] = None,
    blendshape_names: Optional[List[str]] = None,
    save_path: Optional[str] = None,
    show_n: int = 10,
):
    """
    Plot blendshape predictions vs targets

    Args:
        pred: Predicted blendshapes (time, n_blendshapes)
        target: Target blendshapes (time, n_blendshapes)
        blendshape_names: Names of blendshapes
        save_path: Path to save figure
        show_n: Number of blendshapes to show
    """
    n_blendshapes = pred.shape[1]
    show_n = min(show_n, n_blendshapes)

    fig, axes = plt.subplots(show_n, 1, figsize=(12, 2 * show_n))
    if show_n == 1:
        axes = [axes]

    for i in range(show_n):
        ax = axes[i]

        # Plot prediction
        ax.plot(pred[:, i], label='Predicted', linewidth=1.5, alpha=0.8)

        # Plot target if available
        if target is not None:
            ax.plot(target[:, i], label='Target', linewidth=1.5, alpha=0.8, linestyle='--')

        # Formatting
        if blendshape_names and i < len(blendshape_names):
            ax.set_ylabel(blendshape_names[i])
        else:
            ax.set_ylabel(f'Blendshape {i}')

        ax.set_ylim(-0.1, 1.1)
        ax.legend(loc='upper right')
        ax.grid(alpha=0.3)

    axes[-1].set_xlabel('Frame')
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved plot to {save_path}")

    plt.show()


def plot_training_curves(
    train_losses: List[float],
    val_losses: List[float],
    save_path: Optional[str] = None,
):
    """
    Plot training and validation loss curves

    Args:
        train_losses: List of training losses per epoch
        val_losses: List of validation losses per epoch
        save_path: Path to save figure
    """
    fig, ax = plt.subplots(figsize=(10, 6))

    epochs = range(1, len(train_losses) + 1)

    ax.plot(epochs, train_losses, label='Training Loss', linewidth=2)
    ax.plot(epochs, val_losses, label='Validation Loss', linewidth=2)

    ax.set_xlabel('Epoch', fontsize=12)
    ax.set_ylabel('Loss', fontsize=12)
    ax.set_title('Training and Validation Loss', fontsize=14)
    ax.legend(fontsize=11)
    ax.grid(alpha=0.3)

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved plot to {save_path}")

    plt.show()


def plot_comparison(
    audio_features: np.ndarray,
    pred_blendshapes: np.ndarray,
    target_blendshapes: np.ndarray,
    save_path: Optional[str] = None,
):
    """
    Plot audio features and blendshape comparison

    Args:
        audio_features: Mel spectrogram (time, n_mels)
        pred_blendshapes: Predicted blendshapes (time, n_blendshapes)
        target_blendshapes: Target blendshapes (time, n_blendshapes)
        save_path: Path to save figure
    """
    fig = plt.figure(figsize=(15, 10))

    # Audio features
    ax1 = plt.subplot(3, 1, 1)
    im = ax1.imshow(
        audio_features.T,
        aspect='auto',
        origin='lower',
        cmap='viridis',
        interpolation='nearest'
    )
    ax1.set_ylabel('Mel Band')
    ax1.set_title('Audio Features (Mel Spectrogram)')
    plt.colorbar(im, ax=ax1)

    # Predicted blendshapes
    ax2 = plt.subplot(3, 1, 2)
    im = ax2.imshow(
        pred_blendshapes.T,
        aspect='auto',
        origin='lower',
        cmap='coolwarm',
        vmin=0,
        vmax=1,
        interpolation='nearest'
    )
    ax2.set_ylabel('Blendshape')
    ax2.set_title('Predicted Blendshapes')
    plt.colorbar(im, ax=ax2)

    # Target blendshapes
    ax3 = plt.subplot(3, 1, 3)
    im = ax3.imshow(
        target_blendshapes.T,
        aspect='auto',
        origin='lower',
        cmap='coolwarm',
        vmin=0,
        vmax=1,
        interpolation='nearest'
    )
    ax3.set_xlabel('Frame')
    ax3.set_ylabel('Blendshape')
    ax3.set_title('Target Blendshapes (Audio2Face-3D)')
    plt.colorbar(im, ax=ax3)

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved plot to {save_path}")

    plt.show()


def visualize_attention_weights(
    attention_weights: np.ndarray,
    save_path: Optional[str] = None,
):
    """
    Visualize attention weights

    Args:
        attention_weights: Attention weights (n_heads, query_len, key_len)
        save_path: Path to save figure
    """
    n_heads = attention_weights.shape[0]

    fig, axes = plt.subplots(1, n_heads, figsize=(5 * n_heads, 5))
    if n_heads == 1:
        axes = [axes]

    for i, ax in enumerate(axes):
        im = ax.imshow(attention_weights[i], cmap='viridis', aspect='auto')
        ax.set_title(f'Head {i+1}')
        ax.set_xlabel('Key Position')
        ax.set_ylabel('Query Position')
        plt.colorbar(im, ax=ax)

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved plot to {save_path}")

    plt.show()


if __name__ == "__main__":
    # Example usage
    time_steps = 200
    n_blendshapes = 52

    pred = np.random.rand(time_steps, n_blendshapes)
    target = pred + np.random.randn(time_steps, n_blendshapes) * 0.1

    plot_blendshapes(pred, target, show_n=5)
