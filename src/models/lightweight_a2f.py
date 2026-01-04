"""
Lightweight Audio-to-Face model architecture
Optimized for real-time inference on Apple devices
"""

import torch
import torch.nn as nn
from typing import Optional, Tuple


class LightweightAudio2Face(nn.Module):
    """
    Lightweight model for converting audio features to facial blendshapes

    Architecture:
        - Temporal Convolutional layers for local feature extraction
        - GRU for sequence modeling
        - Fully connected layers for blendshape prediction

    Designed for real-time performance on Apple Neural Engine
    """

    def __init__(
        self,
        input_dim: int = 80,
        output_dim: int = 52,
        hidden_dim: int = 256,
        num_layers: int = 4,
        dropout: float = 0.2,
        bidirectional: bool = False,
    ):
        """
        Initialize model

        Args:
            input_dim: Input feature dimension (mel bands)
            output_dim: Output dimension (number of blendshapes)
            hidden_dim: Hidden dimension for RNN
            num_layers: Number of RNN layers
            dropout: Dropout probability
            bidirectional: Whether to use bidirectional RNN (False for real-time/causal)
        """
        super().__init__()

        self.input_dim = input_dim
        self.output_dim = output_dim
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.bidirectional = bidirectional

        # Temporal convolutional layers
        # These extract local temporal patterns from mel spectrograms
        self.conv_layers = nn.Sequential(
            nn.Conv1d(input_dim, 128, kernel_size=5, padding=2),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(dropout * 0.5),

            nn.Conv1d(128, 256, kernel_size=5, padding=2),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(dropout * 0.5),

            nn.Conv1d(256, 256, kernel_size=3, padding=1),
            nn.BatchNorm1d(256),
            nn.ReLU(),
        )

        # Recurrent layers for sequence modeling
        self.rnn = nn.GRU(
            input_size=256,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0,
            bidirectional=bidirectional,
        )

        # Calculate RNN output dimension
        rnn_output_dim = hidden_dim * 2 if bidirectional else hidden_dim

        # Output layers
        self.output_layers = nn.Sequential(
            nn.Linear(rnn_output_dim, 256),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, output_dim),
            nn.Sigmoid(),  # Blendshapes are in [0, 1] range
        )

        # Initialize weights
        self._initialize_weights()

    def _initialize_weights(self):
        """Initialize model weights"""
        for module in self.modules():
            if isinstance(module, nn.Conv1d):
                nn.init.kaiming_normal_(module.weight, mode='fan_out', nonlinearity='relu')
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)
            elif isinstance(module, nn.Linear):
                nn.init.xavier_normal_(module.weight)
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)
            elif isinstance(module, nn.BatchNorm1d):
                nn.init.constant_(module.weight, 1)
                nn.init.constant_(module.bias, 0)

    def forward(
        self,
        x: torch.Tensor,
        lengths: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Forward pass

        Args:
            x: Input tensor of shape (batch, time, input_dim)
            lengths: Optional sequence lengths for packed sequences

        Returns:
            Output tensor of shape (batch, time, output_dim)
        """
        batch_size, seq_len, _ = x.shape

        # Convolutional layers expect (batch, channels, time)
        x = x.transpose(1, 2)
        x = self.conv_layers(x)
        x = x.transpose(1, 2)  # Back to (batch, time, features)

        # Pack sequences if lengths provided (for efficiency with variable lengths)
        if lengths is not None:
            x = nn.utils.rnn.pack_padded_sequence(
                x, lengths.cpu(), batch_first=True, enforce_sorted=False
            )

        # Recurrent layers
        x, _ = self.rnn(x)

        # Unpack if we packed
        if lengths is not None:
            x, _ = nn.utils.rnn.pad_packed_sequence(x, batch_first=True)

        # Output layers
        x = self.output_layers(x)

        return x

    def count_parameters(self) -> int:
        """Count trainable parameters"""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def get_model_info(self) -> dict:
        """Get model information"""
        return {
            'architecture': 'LightweightAudio2Face',
            'input_dim': self.input_dim,
            'output_dim': self.output_dim,
            'hidden_dim': self.hidden_dim,
            'num_layers': self.num_layers,
            'bidirectional': self.bidirectional,
            'total_parameters': self.count_parameters(),
        }


class CausalLightweightAudio2Face(LightweightAudio2Face):
    """
    Causal version of LightweightAudio2Face for real-time streaming
    Uses only past context (no look-ahead)
    """

    def __init__(self, *args, **kwargs):
        # Force unidirectional
        kwargs['bidirectional'] = False
        super().__init__(*args, **kwargs)

    def forward_streaming(
        self,
        x: torch.Tensor,
        hidden: Optional[Tuple[torch.Tensor, ...]] = None
    ) -> Tuple[torch.Tensor, Tuple[torch.Tensor, ...]]:
        """
        Forward pass for streaming (maintains hidden state)

        Args:
            x: Input tensor of shape (batch, time, input_dim)
            hidden: Previous hidden state

        Returns:
            Tuple of (output, new_hidden_state)
        """
        batch_size, seq_len, _ = x.shape

        # Conv layers
        x = x.transpose(1, 2)
        x = self.conv_layers(x)
        x = x.transpose(1, 2)

        # RNN with state
        x, hidden = self.rnn(x, hidden)

        # Output layers
        x = self.output_layers(x)

        return x, hidden


if __name__ == "__main__":
    # Test model
    model = LightweightAudio2Face(
        input_dim=80,
        output_dim=52,
        hidden_dim=256,
        num_layers=4,
        bidirectional=False
    )

    print("Model Info:")
    for key, value in model.get_model_info().items():
        print(f"  {key}: {value}")

    # Test forward pass
    batch_size = 2
    seq_len = 100
    x = torch.randn(batch_size, seq_len, 80)

    output = model(x)
    print(f"\nInput shape: {x.shape}")
    print(f"Output shape: {output.shape}")
    print(f"Output range: [{output.min():.3f}, {output.max():.3f}]")

    # Test causal version
    print("\n--- Causal Model ---")
    causal_model = CausalLightweightAudio2Face(
        input_dim=80,
        output_dim=52,
        hidden_dim=256,
        num_layers=4,
    )
    print(f"Parameters: {causal_model.count_parameters():,}")
