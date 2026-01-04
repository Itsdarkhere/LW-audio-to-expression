# Lightweight Audio-to-Expression

Train a lightweight, real-time neural network to convert audio to facial blendshapes for 3D character animation. This project uses **knowledge distillation** from NVIDIA's Audio2Face-3D model to create a compact model optimized for on-device inference on Apple Silicon.

## Overview

This pipeline enables:
- **Knowledge Distillation**: Train a small student model (~10-20M params) using Audio2Face-3D as teacher
- **Real-time Performance**: Optimized for 60fps on Apple devices (iPhone, Mac)
- **Minimal Training Data**: Works with 2 voices across 5 languages (~10 hours total audio)
- **OpenAI TTS Integration**: Generate training data programmatically
- **CoreML Export**: Deploy directly to iOS/macOS with Neural Engine acceleration

## Architecture

```
Audio (16kHz) → Mel Spectrogram (80 bands) → Student Model → 52 ARKit Blendshapes
```

**Student Model:**
- Temporal Convolutional layers (local feature extraction)
- GRU layers (sequence modeling)
- Fully connected output layers
- ~5-15M parameters, ~20-60MB after int8 quantization

**Training:**
- Teacher: Audio2Face-3D v3.0 (180M params, high quality)
- Student: Lightweight model (learns to mimic teacher)
- Loss: MSE + Velocity (temporal smoothness)

## Project Structure

```
lightweight-audio-to-expression/
├── configs/
│   └── config.yaml              # Main configuration
├── data/
│   ├── raw/audio/               # Raw audio files (TTS generated)
│   ├── audio2face_outputs/      # Blendshapes from Audio2Face-3D
│   └── processed/audio/         # Preprocessed mel spectrograms
├── models/
│   └── checkpoints/             # Training checkpoints
├── src/
│   ├── data/                    # Data processing
│   │   ├── audio_processor.py   # Audio → mel spectrogram
│   │   └── dataset.py           # PyTorch dataset
│   ├── models/                  # Model architectures
│   │   └── lightweight_a2f.py   # Student model
│   ├── training/                # Training utilities
│   │   ├── trainer.py           # Training loop
│   │   └── losses.py            # Loss functions
│   ├── export/                  # Model export
│   │   └── coreml_converter.py  # PyTorch → CoreML
│   └── utils/                   # Utilities
│       ├── config.py
│       └── visualization.py
└── scripts/                     # Executable scripts
    ├── generate_tts_data.py     # Generate training audio (OpenAI TTS)
    ├── preprocess_audio.py      # Audio → mel spectrograms
    ├── train.py                 # Train student model
    ├── export_model.py          # Export to CoreML
    └── evaluate.py              # Evaluate model
```

## Setup

### Requirements

- Python 3.9+
- PyTorch 2.0+
- CUDA (optional, for faster training)
- OpenAI API key (for TTS data generation)
- NVIDIA Audio2Face-3D access (NIM API or Docker)

### Installation

```bash
# Clone repository
git clone <your-repo>
cd lightweight-audio-to-expression

# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Set OpenAI API key
export OPENAI_API_KEY="your-api-key"
```

## Quick Start

### 1. Configure

Edit `configs/config.yaml`:

```yaml
openai:
  voices:
    male: "onyx"      # Choose: alloy, echo, fable, onyx, nova, shimmer
    female: "nova"
  languages:
    - "en"            # English
    - "es"            # Spanish
    - "fr"            # French
    - "de"            # German
    - "ja"            # Japanese
```

### 2. Generate Training Data

**Step 2a: Generate Audio (OpenAI TTS)**

```bash
python scripts/generate_tts_data.py \
    --config configs/config.yaml \
    --num-sentences 100 \
    --generate-scripts
```

This will:
- Generate phonetically balanced scripts for each language (using GPT-4)
- Synthesize audio using OpenAI TTS (~$75-90 for 10 hours)
- Save to `data/raw/audio/`

**Step 2b: Process with Audio2Face-3D**

You need to run your audio through Audio2Face-3D to get blendshape targets.

**Option A: Using NIM API**
```python
import requests

# Call Audio2Face-3D API
audio_file = "path/to/audio.wav"
response = requests.post(
    "https://build.nvidia.com/nvidia/audio2face-3d",
    headers={"Authorization": f"Bearer {API_KEY}"},
    files={"audio": open(audio_file, "rb")}
)

blendshapes = response.json()['blendshapes']
# Save blendshapes to data/audio2face_outputs/
```

**Option B: Using Docker/Local**
```bash
# Follow NVIDIA's Audio2Face-3D setup guide
# Process all audio files and save outputs to data/audio2face_outputs/
```

**Step 2c: Preprocess Audio**

```bash
python scripts/preprocess_audio.py --config configs/config.yaml
```

Converts audio to mel spectrograms (stored in `data/processed/audio/`)

### 3. Train Model

```bash
python scripts/train.py --config configs/config.yaml --device cuda
```

Training will:
- Load audio features and Audio2Face-3D blendshapes
- Train student model using knowledge distillation
- Save checkpoints to `models/checkpoints/`
- Log metrics to TensorBoard

**Monitor training:**
```bash
tensorboard --logdir logs/
```

Expected training time: **12-24 hours** on single GPU (V100/A100)

### 4. Export to CoreML

```bash
python scripts/export_model.py \
    --checkpoint models/checkpoints/best_model.pth \
    --output models/Audio2Face_lightweight.mlpackage \
    --test
```

Output:
- CoreML model (~10-20MB with int8 quantization)
- Optimized for Apple Neural Engine
- Ready for iOS/macOS deployment

### 5. Evaluate

```bash
python scripts/evaluate.py \
    --checkpoint models/checkpoints/best_model.pth \
    --visualize
```

Outputs:
- MSE, MAE, RMSE metrics
- Comparison visualizations in `outputs/evaluation/`

## Configuration

Key configuration options in `configs/config.yaml`:

```yaml
# Model size (affects quality vs speed)
model:
  hidden_dim: 256        # Increase for better quality (slower)
  num_layers: 4          # More layers = more capacity
  bidirectional: false   # true = better quality, false = real-time/causal

# Training
training:
  num_epochs: 50
  learning_rate: 0.001
  batch_size: 16
  mse_weight: 1.0        # Weight for blendshape MSE loss
  velocity_weight: 0.1   # Weight for temporal smoothness

# Export
export:
  quantize: true
  quantization_bits: 8   # 8 or 16
  target_platform: "ios16"
  compute_units: "ALL"   # ALL = CPU+GPU+Neural Engine
```

## Expected Results

### Quality Metrics

**Training:**
- MSE vs teacher: 0.001 - 0.005 (on 0-1 blendshape range)
- Perceptual similarity: 90-95%
- Users typically can't distinguish from teacher

**Performance:**
- iPhone 15 Pro / M2+: **2-5ms inference** → 60fps ✓
- iPhone 13 / M1: **5-10ms inference** → 60fps ✓
- Older devices: 10-15ms → may need 30fps

### Model Sizes

| Model | Parameters | Size (FP32) | Size (INT8) |
|-------|-----------|-------------|-------------|
| Audio2Face-3D v3.0 | 180M | ~720MB | ~180MB |
| Student (large) | 15M | ~60MB | ~15MB |
| Student (medium) | 10M | ~40MB | ~10MB |
| Student (small) | 5M | ~20MB | ~5MB |

## Cost Estimates

| Item | Cost |
|------|------|
| Script generation (GPT-4) | ~$5 |
| OpenAI TTS (10 hrs) | $75-90 |
| Audio2Face-3D processing | $50-100 (cloud GPU) |
| Model training | $50-200 (cloud GPU) |
| **Total** | **$180-395** |

## Deployment (iOS Example)

```swift
import CoreML

// Load model
let model = try Audio2Face_lightweight(configuration: MLModelConfiguration())

// Prepare input (mel spectrogram from audio)
let audioFeatures = preprocessAudio(audioBuffer)  // (time, 80) array

let input = Audio2Face_lightweightInput(audio_features: audioFeatures)

// Predict
let output = try model.prediction(input: input)
let blendshapes = output.blendshapes  // (time, 52) array

// Apply to ARKit face
applyBlendshapesToFace(blendshapes)
```

## Troubleshooting

**Model not training:**
- Check that audio and blendshape files are aligned (same filename)
- Verify data shapes: audio (time, 80), blendshapes (time, 52)
- Reduce learning rate if loss explodes

**CoreML export fails:**
- Ensure PyTorch model is in eval mode
- Check for unsupported operations (rare with GRU/Conv1d)
- Try exporting without quantization first

**Poor quality:**
- Increase model size (hidden_dim, num_layers)
- Train longer (more epochs)
- Check that Audio2Face-3D outputs are high quality
- Add more training data

## Advanced Usage

### Custom Blendshape Targets

If using custom facial rig (not ARKit 52 blendshapes):

1. Modify `output_dim` in config
2. Ensure Audio2Face outputs match your rig
3. Update `blendshape_names` in visualization

### Multi-Speaker Models

Train separate models per speaker:

```bash
# Train male model
python scripts/train.py --config configs/config_male.yaml

# Train female model
python scripts/train.py --config configs/config_female.yaml
```

Or use single model with speaker embedding (requires architecture modification).

### Fine-tuning

Fine-tune on specific voice:

```bash
python scripts/train.py \
    --config configs/config.yaml \
    --resume models/checkpoints/best_model.pth \
    --learning-rate 0.0001
```

## Citation

If you use this project, please cite:

```bibtex
@software{lightweight_audio2expression,
  title={Lightweight Audio-to-Expression Training Pipeline},
  author={Your Name},
  year={2024},
  url={https://github.com/yourusername/lightweight-audio-to-expression}
}
```

Based on NVIDIA Audio2Face-3D:
```bibtex
@article{audio2face3d2024,
  title={Audio2Face-3D: Audio-driven Realistic Facial Animation For Digital Avatars},
  author={NVIDIA},
  year={2024},
  journal={arXiv preprint arXiv:2508.16401}
}
```

## License

MIT License - see LICENSE file

## Contributing

Contributions welcome! Please open an issue or PR.

## Acknowledgments

- NVIDIA for Audio2Face-3D
- OpenAI for TTS API
- Apple for CoreML framework
