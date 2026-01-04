"""
Loss functions for training
"""

import torch
import torch.nn as nn


class DistillationLoss(nn.Module):
    """
    Combined loss for knowledge distillation from Audio2Face teacher model
    """

    def __init__(
        self,
        mse_weight: float = 1.0,
        velocity_weight: float = 0.1,
        magnitude_weight: float = 0.5,
        under_penalty: float = 5.0,
    ):
        """
        Initialize distillation loss

        Args:
            mse_weight: Weight for MSE loss on blendshapes
            velocity_weight: Weight for velocity (temporal smoothness) loss
            magnitude_weight: Weight for magnitude penalty (prevents under-prediction)
            under_penalty: Asymmetric penalty for under-prediction (default 5.0x)
        """
        super().__init__()
        self.mse_weight = mse_weight
        self.velocity_weight = velocity_weight
        self.magnitude_weight = magnitude_weight

        self.mse_loss = nn.MSELoss()
        self.velocity_loss = VelocityLoss()
        self.magnitude_loss = MagnitudePenaltyLoss(under_penalty=under_penalty)

    def forward(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
        mask: torch.Tensor = None
    ) -> dict:
        """
        Compute loss

        Args:
            pred: Predicted blendshapes (batch, time, features)
            target: Target blendshapes from teacher (batch, time, features)
            mask: Optional mask for variable-length sequences (batch, time)

        Returns:
            Dictionary with total loss and component losses
        """
        # MSE loss on blendshape values
        if mask is not None:
            # Apply mask
            pred_masked = pred * mask.unsqueeze(-1)
            target_masked = target * mask.unsqueeze(-1)
            mse = self.mse_loss(pred_masked, target_masked)
        else:
            mse = self.mse_loss(pred, target)

        # Velocity loss (temporal smoothness)
        vel = self.velocity_loss(pred, target, mask)

        # Magnitude penalty (penalizes under-prediction)
        mag = self.magnitude_loss(pred, target, mask)

        # Combined loss
        total = self.mse_weight * mse + self.velocity_weight * vel + self.magnitude_weight * mag

        return {
            'loss': total,
            'mse_loss': mse.item(),
            'velocity_loss': vel.item(),
            'magnitude_loss': mag.item(),
        }


class VelocityLoss(nn.Module):
    """
    Loss to encourage temporal smoothness (penalize jerky motion)
    """

    def __init__(self):
        super().__init__()
        self.mse = nn.MSELoss()

    def forward(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
        mask: torch.Tensor = None
    ) -> torch.Tensor:
        """
        Compute velocity loss

        Args:
            pred: Predicted sequence (batch, time, features)
            target: Target sequence (batch, time, features)
            mask: Optional mask (batch, time)

        Returns:
            Velocity loss scalar
        """
        # Compute first-order differences (velocity)
        pred_vel = pred[:, 1:] - pred[:, :-1]
        target_vel = target[:, 1:] - target[:, :-1]

        if mask is not None:
            # Apply mask (excluding last frame)
            vel_mask = mask[:, 1:]
            pred_vel = pred_vel * vel_mask.unsqueeze(-1)
            target_vel = target_vel * vel_mask.unsqueeze(-1)

        return self.mse(pred_vel, target_vel)


class MagnitudePenaltyLoss(nn.Module):
    """
    Asymmetric loss that penalizes under-prediction more than over-prediction
    Helps prevent the model from learning to output overly conservative values
    """

    def __init__(self, under_penalty: float = 5.0):
        """
        Initialize magnitude penalty loss

        Args:
            under_penalty: Penalty multiplier for under-prediction (target > pred)
                          Default 5.0 means under-prediction is penalized 5x more
        """
        super().__init__()
        self.under_penalty = under_penalty

    def forward(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
        mask: torch.Tensor = None
    ) -> torch.Tensor:
        """
        Compute asymmetric magnitude penalty

        Args:
            pred: Predicted blendshapes (batch, time, features)
            target: Target blendshapes (batch, time, features)
            mask: Optional mask (batch, time)

        Returns:
            Magnitude penalty loss scalar
        """
        # Compute difference
        diff = target - pred

        # Asymmetric penalty: higher for under-prediction
        loss = torch.where(
            diff > 0,  # Under-prediction (target > pred)
            self.under_penalty * (diff ** 2),
            diff ** 2  # Over-prediction (target < pred)
        )

        if mask is not None:
            # Apply mask
            loss = loss * mask.unsqueeze(-1)
            # Normalize by number of valid elements
            return loss.sum() / (mask.sum() * pred.shape[-1])
        else:
            return loss.mean()


class PerceptualLoss(nn.Module):
    """
    Optional: Perceptual loss based on important facial regions
    Weights certain blendshapes (mouth, eyes) more heavily
    """

    def __init__(self, blendshape_weights: torch.Tensor = None):
        """
        Initialize perceptual loss

        Args:
            blendshape_weights: Importance weights for each blendshape (52,)
                                Default: weights mouth movements more
        """
        super().__init__()

        if blendshape_weights is None:
            # Default weights (emphasize mouth for lip sync)
            weights = torch.ones(52)
            # Mouth blendshapes typically indices 0-25 (approximate)
            weights[:26] = 2.0  # Double weight for mouth
            blendshape_weights = weights

        self.register_buffer('weights', blendshape_weights)

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """
        Compute weighted MSE loss

        Args:
            pred: Predicted blendshapes (batch, time, 52)
            target: Target blendshapes (batch, time, 52)

        Returns:
            Weighted loss
        """
        diff = (pred - target) ** 2
        weighted_diff = diff * self.weights
        return weighted_diff.mean()


if __name__ == "__main__":
    # Test losses
    batch_size, seq_len, num_blendshapes = 4, 100, 52

    pred = torch.randn(batch_size, seq_len, num_blendshapes)
    target = torch.randn(batch_size, seq_len, num_blendshapes)
    mask = torch.ones(batch_size, seq_len)
    mask[:, 80:] = 0  # Simulate variable lengths

    # Test distillation loss
    loss_fn = DistillationLoss()
    losses = loss_fn(pred, target, mask)

    print("Loss components:")
    for key, value in losses.items():
        print(f"  {key}: {value}")
