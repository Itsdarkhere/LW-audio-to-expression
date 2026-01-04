"""
Dynamic sample weighting for imbalanced facial expression data

The NVIDIA data is extremely sparse (mean=0.024, 99% near zero).
Standard training sees mostly near-zero samples, causing under-prediction.

Solution: Weight samples by their expressiveness during training.
Frames with high blendshape magnitudes get sampled more frequently.
"""

import torch
import numpy as np
from torch.utils.data import WeightedRandomSampler
from typing import List


def compute_sample_weights(
    blendshape_data: List[np.ndarray],
    mode: str = "magnitude",
    temperature: float = 2.0,
    min_weight: float = 0.1
) -> np.ndarray:
    """
    Compute sample weights based on blendshape expressiveness

    Args:
        blendshape_data: List of blendshape arrays (frames, 52)
        mode: Weighting strategy
            - "magnitude": Weight by max blendshape value per sample
            - "energy": Weight by total activation energy
            - "variance": Weight by temporal variance
        temperature: Higher = more aggressive weighting (default 2.0)
        min_weight: Minimum weight for any sample (prevents zero weights)

    Returns:
        Array of sample weights (num_samples,)
    """
    num_samples = len(blendshape_data)
    weights = np.zeros(num_samples)

    for i, blendshapes in enumerate(blendshape_data):
        if mode == "magnitude":
            # Weight by maximum activation in sample
            weights[i] = np.max(blendshapes)

        elif mode == "energy":
            # Weight by total activation energy
            weights[i] = np.mean(blendshapes ** 2)

        elif mode == "variance":
            # Weight by temporal variance (how much movement)
            if len(blendshapes) > 1:
                weights[i] = np.std(blendshapes)
            else:
                weights[i] = np.max(blendshapes)

        else:
            raise ValueError(f"Unknown mode: {mode}")

    # Apply temperature scaling (higher temp = more aggressive)
    # This makes high-value samples even more important
    weights = weights ** temperature

    # Ensure minimum weight (prevent zero weights)
    weights = np.maximum(weights, min_weight * np.max(weights))

    # Normalize to sum to 1
    weights = weights / weights.sum()

    return weights


def create_weighted_sampler(
    dataset,
    mode: str = "magnitude",
    temperature: float = 2.0,
    min_weight: float = 0.1,
    num_samples: int = None
) -> WeightedRandomSampler:
    """
    Create weighted sampler that prioritizes expressive samples

    Args:
        dataset: Dataset with blendshape data
        mode: Weighting strategy (see compute_sample_weights)
        temperature: Aggressiveness of weighting
        min_weight: Minimum relative weight
        num_samples: Number of samples to draw per epoch (default: len(dataset))

    Returns:
        WeightedRandomSampler instance
    """
    # Extract all blendshape arrays
    blendshape_data = [dataset[i]['blendshapes'].numpy() for i in range(len(dataset))]

    # Compute weights
    weights = compute_sample_weights(
        blendshape_data,
        mode=mode,
        temperature=temperature,
        min_weight=min_weight
    )

    # Create sampler
    if num_samples is None:
        num_samples = len(dataset)

    sampler = WeightedRandomSampler(
        weights=weights,
        num_samples=num_samples,
        replacement=True  # Allow sampling same item multiple times
    )

    return sampler


def analyze_sample_distribution(weights: np.ndarray, top_k: int = 10):
    """
    Analyze the sample weight distribution

    Args:
        weights: Sample weights array
        top_k: Number of top samples to show
    """
    print("\n=== Sample Weight Distribution ===")
    print(f"Total samples: {len(weights)}")
    print(f"Weight sum: {weights.sum():.4f} (should be 1.0)")
    print(f"\nWeight statistics:")
    print(f"  Min:    {weights.min():.6f}")
    print(f"  Max:    {weights.max():.6f}")
    print(f"  Mean:   {weights.mean():.6f}")
    print(f"  Median: {np.median(weights):.6f}")
    print(f"  Std:    {weights.std():.6f}")

    # Show concentration
    sorted_weights = np.sort(weights)[::-1]
    cumsum = np.cumsum(sorted_weights)

    print(f"\nConcentration:")
    for pct in [10, 25, 50]:
        samples_for_pct = np.searchsorted(cumsum, pct / 100.0) + 1
        print(f"  Top {samples_for_pct} samples ({samples_for_pct/len(weights)*100:.1f}%) "
              f"account for {pct}% of total weight")

    # Show top samples
    top_indices = np.argsort(weights)[::-1][:top_k]
    print(f"\nTop {top_k} samples:")
    for rank, idx in enumerate(top_indices, 1):
        print(f"  {rank}. Sample {idx}: weight={weights[idx]:.6f} "
              f"({weights[idx]/weights.mean():.1f}x average)")


if __name__ == "__main__":
    # Test with synthetic data mimicking NVIDIA sparsity
    print("Testing weighted sampler with synthetic sparse data...")

    # Create synthetic dataset
    # 90% samples with low values (mean=0.02)
    # 10% samples with high values (mean=0.3)
    np.random.seed(42)

    num_samples = 100
    num_frames = 50
    num_blendshapes = 52

    blendshape_data = []
    for i in range(num_samples):
        if i < 90:
            # Sparse sample (90% of data)
            data = np.random.exponential(0.02, (num_frames, num_blendshapes))
            data = np.clip(data, 0, 0.1)
        else:
            # Expressive sample (10% of data)
            data = np.random.exponential(0.15, (num_frames, num_blendshapes))
            data = np.clip(data, 0, 0.6)

        blendshape_data.append(data)

    # Test different modes and temperatures
    for mode in ["magnitude", "energy", "variance"]:
        for temp in [1.0, 2.0, 3.0]:
            print(f"\n{'='*60}")
            print(f"Mode: {mode}, Temperature: {temp}")
            print('='*60)

            weights = compute_sample_weights(
                blendshape_data,
                mode=mode,
                temperature=temp,
                min_weight=0.1
            )

            analyze_sample_distribution(weights, top_k=5)

            # Show avg weight for sparse vs expressive
            sparse_avg = np.mean(weights[:90])
            expressive_avg = np.mean(weights[90:])
            print(f"\nSparse samples (90%):     avg weight = {sparse_avg:.6f}")
            print(f"Expressive samples (10%): avg weight = {expressive_avg:.6f}")
            print(f"Ratio: {expressive_avg/sparse_avg:.1f}x more likely to be sampled")
