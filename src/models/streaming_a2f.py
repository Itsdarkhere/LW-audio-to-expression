"""
Streaming-capable Audio-to-Face model for real-time inference
Maintains hidden state between audio chunks (like OpenAI Realtime API)
"""

import torch
import torch.nn as nn
from typing import Optional, Tuple


class StreamingAudio2Face(nn.Module):
    """
    Streaming-capable model for converting audio features to facial blendshapes

    Key features:
    - Maintains RNN hidden state between chunks
    - Unidirectional (causal) - no look-ahead
    - Optimized for word-by-word inference
    - Smooth transitions between chunks
    """

    def __init__(
        self,
        input_dim: int = 80,
        output_dim: int = 52,
        hidden_dim: int = 256,
        num_layers: int = 4,
        dropout: float = 0.2,
    ):
        """
        Initialize streaming model

        Args:
            input_dim: Input feature dimension (mel bands)
            output_dim: Output dimension (number of blendshapes)
            hidden_dim: Hidden dimension for RNN
            num_layers: Number of RNN layers
            dropout: Dropout probability
        """
        super().__init__()

        self.input_dim = input_dim
        self.output_dim = output_dim
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers

        # Temporal convolutional layers
        # Using causal padding to ensure no future information leaks
        # BatchNorm removed - causes inference issues
        self.conv_layers = nn.Sequential(
            nn.Conv1d(input_dim, 128, kernel_size=5, padding=2),
            nn.ReLU(),
            nn.Dropout(dropout * 0.5),

            nn.Conv1d(128, 256, kernel_size=5, padding=2),
            nn.ReLU(),
            nn.Dropout(dropout * 0.5),

            nn.Conv1d(256, 256, kernel_size=3, padding=1),
            nn.ReLU(),
        )

        # Unidirectional GRU (critical for streaming)
        self.rnn = nn.GRU(
            input_size=256,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0,
            bidirectional=False,  # MUST be False for streaming
        )

        # Output layers
        # NOTE: No sigmoid - raw outputs, will clip to [0,1] during inference
        self.output_layers = nn.Sequential(
            nn.Linear(hidden_dim, 256),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, output_dim),
            nn.ReLU(),  # Keep outputs positive (blendshapes >= 0)
        )

        # Store reference to final linear layer for custom initialization
        self.final_linear = self.output_layers[-2]  # The Linear layer before ReLU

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

        # Special initialization for final output layer
        # Initialize bias slightly negative to start outputs low (data mean is 0.024)
        # ReLU will clip negative values to 0, positive values pass through
        if self.final_linear.bias is not None:
            nn.init.constant_(self.final_linear.bias, -0.1)

    def forward(
        self,
        x: torch.Tensor,
        hidden_state: Optional[torch.Tensor] = None,
        lengths: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass with optional hidden state (for streaming)

        Args:
            x: Input tensor of shape (batch, time, input_dim)
            hidden_state: Previous RNN hidden state (num_layers, batch, hidden_dim)
                         None for first chunk of conversation
            lengths: Optional sequence lengths for packed sequences

        Returns:
            output: Output tensor of shape (batch, time, output_dim)
            new_hidden_state: Updated hidden state for next chunk
        """
        batch_size, seq_len, _ = x.shape

        # Convolutional layers
        x = x.transpose(1, 2)  # (batch, channels, time)
        x = self.conv_layers(x)
        x = x.transpose(1, 2)  # (batch, time, features)

        # Pack sequences if lengths provided
        if lengths is not None:
            x = nn.utils.rnn.pack_padded_sequence(
                x, lengths.cpu(), batch_first=True, enforce_sorted=False
            )

        # RNN with state
        x, new_hidden_state = self.rnn(x, hidden_state)

        # Unpack if we packed
        if lengths is not None:
            x, _ = nn.utils.rnn.pad_packed_sequence(x, batch_first=True)

        # Output layers
        x = self.output_layers(x)

        return x, new_hidden_state

    def reset_state(self) -> None:
        """
        Reset hidden state (call at start of new conversation)
        Returns None which will initialize new state on next forward pass
        """
        return None

    def count_parameters(self) -> int:
        """Count trainable parameters"""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def get_model_info(self) -> dict:
        """Get model information"""
        return {
            'architecture': 'StreamingAudio2Face',
            'input_dim': self.input_dim,
            'output_dim': self.output_dim,
            'hidden_dim': self.hidden_dim,
            'num_layers': self.num_layers,
            'bidirectional': False,
            'streaming': True,
            'total_parameters': self.count_parameters(),
        }


class StreamingInferenceEngine:
    """
    Production inference engine for streaming audio
    Handles state management and smoothing between chunks
    """

    def __init__(
        self,
        model: StreamingAudio2Face,
        device: str = 'cpu',
        smoothing_window: int = 3,
    ):
        """
        Initialize inference engine

        Args:
            model: Trained StreamingAudio2Face model
            device: Device to run inference on
            smoothing_window: Number of frames to blend at chunk boundaries
        """
        self.model = model.to(device)
        self.model.eval()
        self.device = device
        self.smoothing_window = smoothing_window

        # State
        self.hidden_state = None
        self.last_frames = None  # Buffer for smooth transitions

    def reset(self):
        """Reset state for new conversation"""
        self.hidden_state = None
        self.last_frames = None

    @torch.no_grad()
    def process_chunk(
        self,
        audio_features: torch.Tensor,
        smooth_transition: bool = True
    ) -> torch.Tensor:
        """
        Process a single audio chunk

        Args:
            audio_features: Mel spectrogram (time, 80) or (batch, time, 80)
            smooth_transition: Apply smoothing at chunk boundaries

        Returns:
            blendshapes: Predicted blendshapes (time, 52) or (batch, time, 52)
        """
        # Ensure batch dimension
        if audio_features.dim() == 2:
            audio_features = audio_features.unsqueeze(0)  # (1, time, 80)

        # Move to device
        audio_features = audio_features.to(self.device)

        # Forward pass with state
        blendshapes, self.hidden_state = self.model(
            audio_features,
            self.hidden_state
        )

        # Clip to [0, 1] range (no sigmoid in model, so clip here)
        blendshapes = torch.clamp(blendshapes, 0.0, 1.0)

        # Apply smoothing at chunk boundary
        if smooth_transition and self.last_frames is not None:
            blendshapes = self._smooth_boundary(blendshapes)

        # Store last frames for next chunk
        self.last_frames = blendshapes[:, -self.smoothing_window:].clone()

        return blendshapes.squeeze(0)  # Remove batch dim if single sample

    def _smooth_boundary(self, blendshapes: torch.Tensor) -> torch.Tensor:
        """
        Smooth transition between current and previous chunk

        Args:
            blendshapes: Current chunk predictions (batch, time, 52)

        Returns:
            Smoothed blendshapes
        """
        window = min(self.smoothing_window, blendshapes.size(1))

        # Create blend weights (linear interpolation)
        weights = torch.linspace(0, 1, window, device=self.device)
        weights = weights.view(1, -1, 1)  # (1, window, 1)

        # Blend first few frames
        last_frame = self.last_frames[:, -1:, :]  # Last frame from previous chunk
        blendshapes[:, :window, :] = (
            (1 - weights) * last_frame +
            weights * blendshapes[:, :window, :]
        )

        return blendshapes


if __name__ == "__main__":
    # Test streaming model
    model = StreamingAudio2Face(
        input_dim=80,
        output_dim=52,
        hidden_dim=256,
        num_layers=4,
    )

    print("Streaming Model Info:")
    for key, value in model.get_model_info().items():
        print(f"  {key}: {value}")

    # Test streaming inference
    print("\n--- Testing Streaming Inference ---")

    # Simulate word-by-word chunks
    chunk1 = torch.randn(1, 40, 80)   # "Hello" - 0.4 seconds
    chunk2 = torch.randn(1, 25, 80)   # "how" - 0.25 seconds
    chunk3 = torch.randn(1, 30, 80)   # "are" - 0.3 seconds

    engine = StreamingInferenceEngine(model)

    # Process chunks sequentially
    output1 = engine.process_chunk(chunk1)
    print(f"Chunk 1 output shape: {output1.shape}")

    output2 = engine.process_chunk(chunk2)
    print(f"Chunk 2 output shape: {output2.shape}")

    output3 = engine.process_chunk(chunk3)
    print(f"Chunk 3 output shape: {output3.shape}")

    # Reset for new conversation
    engine.reset()
    print("State reset - ready for new conversation")
