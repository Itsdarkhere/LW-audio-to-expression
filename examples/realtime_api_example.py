"""
Example: Using the trained model with OpenAI Realtime API
Demonstrates word-by-word streaming inference
"""

import sys
from pathlib import Path
import torch
import numpy as np

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.models import StreamingAudio2Face
from src.inference import RealtimeLipSyncEngine


def load_trained_model(checkpoint_path: str, device: str = 'cpu'):
    """Load trained streaming model"""
    # Create model
    model = StreamingAudio2Face(
        input_dim=80,
        output_dim=52,
        hidden_dim=256,
        num_layers=4,
    )

    # Load weights
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()

    print(f"Loaded model from {checkpoint_path}")
    print(f"Trained for {checkpoint['epoch']} epochs")
    print(f"Best val loss: {checkpoint['best_val_loss']:.6f}")

    return model


def simulate_realtime_api_stream():
    """
    Simulate OpenAI Realtime API behavior
    In reality, this would be replaced with actual API calls
    """
    # Simulate word-by-word audio chunks
    # In production, these come from OpenAI Realtime API
    import librosa

    # Load a test audio file from raw training data
    # Get first available male audio file
    import glob
    audio_files = glob.glob("data/raw/audio/male/**/*.wav", recursive=True)
    if not audio_files:
        raise FileNotFoundError("No male audio files found in data/raw/audio/male/")

    test_audio_path = audio_files[0]
    print(f"Using test audio: {test_audio_path}")
    audio, sr = librosa.load(test_audio_path, sr=16000)

    # Split into word-sized chunks (simulating streaming)
    chunk_size = 0.3  # 300ms per "word"
    samples_per_chunk = int(sr * chunk_size)

    chunks = []
    for i in range(0, len(audio), samples_per_chunk):
        chunk = audio[i:i + samples_per_chunk]
        if len(chunk) > 0:
            chunks.append(chunk)

    return chunks


def main():
    print("=== Realtime Lip Sync with OpenAI Realtime API ===\n")

    # 1. Load trained model
    checkpoint_path = "models/checkpoints/streaming_male/best_model.pth"
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {device}\n")

    model = load_trained_model(checkpoint_path, device)

    # 2. Create inference engine
    engine = RealtimeLipSyncEngine(
        model=model,
        device=device,
        smoothing_frames=3,
    )

    print("Engine initialized\n")

    # 3. Simulate streaming audio (replace with actual Realtime API)
    print("Simulating OpenAI Realtime API stream...")
    audio_chunks = simulate_realtime_api_stream()
    print(f"Received {len(audio_chunks)} audio chunks (words)\n")

    # 4. Process stream
    print("Processing stream:")
    print("-" * 60)

    engine.reset()  # Start new conversation

    all_blendshapes = []
    for idx, audio_chunk in enumerate(audio_chunks):
        # Process chunk
        blendshapes = engine.process_audio_chunk(audio_chunk)

        # Apply to 3D character
        print(f"Chunk {idx + 1}: {len(blendshapes)} frames, shape {blendshapes.shape}")
        all_blendshapes.append(blendshapes)

        # In your app, you'd do:
        # for frame in blendshapes:
        #     apply_to_character(frame)
        #     render_frame()

    print("-" * 60)

    # Concatenate all blendshapes
    all_blendshapes = np.vstack(all_blendshapes)

    # Save to CSV
    output_path = "male_model_blendshapes_output.csv"
    np.savetxt(output_path, all_blendshapes, delimiter=',', fmt='%.6f')
    print(f"\n✓ Saved blendshapes to: {output_path}")
    print(f"  Total frames: {len(all_blendshapes)}")
    print(f"  Shape: {all_blendshapes.shape}")

    # Show sample output (first 3 frames, first 10 blendshapes)
    print(f"\nSample output (first 3 frames, first 10 blendshapes):")
    print(all_blendshapes[:3, :10])

    # 5. Performance stats
    stats = engine.get_performance_stats()
    print(f"\nPerformance:")
    print(f"  Average inference: {stats['avg_inference_ms']:.2f}ms per chunk")
    print(f"  Total chunks: {stats['chunk_count']}")
    print(f"  Total time: {stats['total_time_s']:.2f}s")

    # Check if real-time capable
    if stats['avg_inference_ms'] < 16:  # 60fps = 16.67ms per frame
        print("\n✓ Model is REAL-TIME capable at 60fps!")
    else:
        print(f"\n⚠ Model may struggle at 60fps (aim for <16ms)")


def example_with_actual_openai_api():
    """
    Example with actual OpenAI Realtime API (pseudo-code)

    In production, replace simulate_realtime_api_stream() with this
    """
    # PSEUDO-CODE - actual API integration

    from openai import OpenAI

    client = OpenAI()
    engine = RealtimeLipSyncEngine(model, device='cpu')

    # Connect to Realtime API
    async def handle_realtime_stream():
        engine.reset()

        # Stream from OpenAI Realtime API
        async for audio_chunk in client.realtime.stream():
            # audio_chunk is ~0.2-0.5s of audio per word

            # Get blendshapes
            blendshapes = engine.process_audio_chunk(audio_chunk)

            # Apply to character (60fps)
            for frame_blendshapes in blendshapes:
                apply_to_character(frame_blendshapes)
                await render_frame()  # 16ms per frame @ 60fps

    # Run
    # asyncio.run(handle_realtime_stream())


if __name__ == "__main__":
    main()

    print("\n" + "=" * 60)
    print("Next steps:")
    print("1. Replace simulate_realtime_api_stream() with actual API")
    print("2. Integrate apply_to_character() with your 3D engine")
    print("3. Deploy CoreML model for on-device inference")
    print("=" * 60)
