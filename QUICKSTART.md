# Quick Start Guide

Get up and running in 15 minutes (excluding training time).

## Prerequisites

- Python 3.9+
- OpenAI API key
- NVIDIA Audio2Face-3D access (for generating training targets)

## Step-by-Step Setup

### 1. Environment Setup (5 min)

```bash
# Clone and navigate to project
cd lightweight-audio-to-expression

# Create virtual environment
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate

# Install dependencies
make install
# or: pip install -r requirements.txt

# Set up directories
make setup

# Configure API keys
cp .env.example .env
# Edit .env and add your OPENAI_API_KEY
```

### 2. Configure Your Project (2 min)

Edit `configs/config.yaml`:

```yaml
openai:
  model: "tts-1-hd"
  voices:
    male: "onyx"      # or: alloy, echo, fable
    female: "nova"    # or: shimmer
  languages:
    - "en"
    # Add more: es, fr, de, ja, etc.
```

**For faster testing**, use just 1 language and reduce sentences:

```bash
# In config.yaml, set languages: ["en"]
# Then generate with fewer sentences:
python scripts/generate_tts_data.py --num-sentences 50
```

### 3. Generate Training Data (varies)

**a) Generate Audio (~10 min for 100 sentences)**

```bash
make generate-data
# or: python scripts/generate_tts_data.py --num-sentences 100
```

Output: Audio files in `data/raw/audio/`

**b) Process with Audio2Face-3D**

You need to get blendshape outputs from Audio2Face-3D:

**Quick Test (NIM API):**
```python
import requests

for audio_file in audio_files:
    response = requests.post(
        "https://build.nvidia.com/nvidia/audio2face-3d",
        headers={"Authorization": f"Bearer {NVIDIA_API_KEY}"},
        files={"audio": open(audio_file, "rb")}
    )
    blendshapes = response.json()['blendshapes']
    # Save to data/audio2face_outputs/{file_id}.npy
```

**c) Preprocess Audio (2 min)**

```bash
make preprocess
# or: python scripts/preprocess_audio.py
```

Output: Mel spectrograms in `data/processed/audio/`

### 4. Train Model (12-24 hours)

```bash
make train
# or: python scripts/train.py --device cuda

# Monitor progress
make tensorboard
# Open http://localhost:6006 in browser
```

**For quick testing** (lower quality but faster):
```yaml
# Edit config.yaml
training:
  num_epochs: 10  # Instead of 50
  batch_size: 32  # Larger batches

model:
  hidden_dim: 128  # Smaller model
  num_layers: 2
```

Then train - should complete in 2-4 hours.

### 5. Export to CoreML (1 min)

```bash
make export
# or: python scripts/export_model.py \
#       --checkpoint models/checkpoints/best_model.pth \
#       --output models/Audio2Face_lightweight.mlpackage
```

Output: `models/Audio2Face_lightweight.mlpackage` (~10-20MB)

### 6. Evaluate (2 min)

```bash
make evaluate
# or: python scripts/evaluate.py \
#       --checkpoint models/checkpoints/best_model.pth \
#       --visualize
```

Check `outputs/evaluation/` for comparison plots.

## Minimal Test Pipeline

To test the entire pipeline with minimal data:

```bash
# 1. Generate just 20 sentences in English
python scripts/generate_tts_data.py \
    --num-sentences 20 \
    --generate-scripts

# 2. Process with Audio2Face-3D (you implement)
# ... get blendshapes ...

# 3. Preprocess
python scripts/preprocess_audio.py

# 4. Train small model (fast)
# First edit config.yaml:
#   model: {hidden_dim: 128, num_layers: 2}
#   training: {num_epochs: 10, batch_size: 8}
python scripts/train.py

# 5. Export
python scripts/export_model.py \
    --checkpoint models/checkpoints/best_model.pth

# 6. Test
python scripts/evaluate.py \
    --checkpoint models/checkpoints/best_model.pth
```

This should complete in **2-4 hours total** and give you a working (but lower quality) model.

## Troubleshooting

### "No audio files found"
- Check `data/raw/audio/` has .wav files
- Make sure OpenAI API key is set correctly

### "No blendshape files found"
- You need to run audio through Audio2Face-3D first
- Files should be in `data/audio2face_outputs/`
- Filenames must match (e.g., `sample_001.npy` for audio and blendshapes)

### "CUDA out of memory"
- Reduce `batch_size` in config.yaml
- Or train on CPU: `python scripts/train.py --device cpu`

### "Model not converging"
- Check that audio and blendshapes are properly aligned
- Verify data quality (plot a few samples)
- Try reducing learning rate

### "CoreML export fails"
- Make sure model is small enough
- Try without quantization first: set `export.quantize: false`
- Update coremltools: `pip install -U coremltools`

## Next Steps

Once you have a working model:

1. **Improve quality**: Add more training data (more languages, more sentences)
2. **Optimize size**: Experiment with model architecture (fewer layers, smaller hidden_dim)
3. **Deploy**: Integrate CoreML model into your iOS/macOS app
4. **Fine-tune**: Train on specific voices or speaking styles

## Useful Commands

```bash
# Quick pipeline
make pipeline          # Run everything end-to-end

# Individual steps
make generate-data     # Generate TTS audio
make preprocess        # Convert to mel specs
make train             # Train model
make export            # Export to CoreML
make evaluate          # Evaluate quality

# Utilities
make tensorboard       # View training progress
make clean             # Clean up temporary files
make test              # Run unit tests
```

## Performance Targets

| Device | Expected Inference Time | Framerate |
|--------|------------------------|-----------|
| iPhone 15 Pro / M2+ | 2-5ms | 60fps ✓ |
| iPhone 13 / M1 | 5-10ms | 60fps ✓ |
| Older devices | 10-15ms | 30-60fps |

## Resource Requirements

### Training
- GPU: V100/A100 recommended (or Apple Silicon M1+)
- RAM: 16GB+ recommended
- Disk: ~10GB for data + checkpoints
- Time: 12-24 hours (full quality), 2-4 hours (quick test)

### Inference
- Model size: 10-60MB (depending on quantization)
- RAM: <100MB
- Latency: 2-15ms (device dependent)

## Support

- Check README.md for detailed documentation
- Open an issue for bugs or questions
- See examples in `notebooks/` (if available)

Happy training!
