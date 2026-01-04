# CoreML Model Export

## StreamingAudio2Face.mlpackage

This is the exported CoreML model for real-time audio-to-facial-animation inference on iOS devices.

### Model Specifications

| Property | Value |
|----------|-------|
| **Format** | ML Program (iOS 16+) |
| **Size** | 2.1 MB (int8 quantized) |
| **Parameters** | 2,096,692 |
| **Training Epoch** | 39 (best model) |
| **Validation Loss** | 0.001013 |
| **Performance Ratio** | 0.95x (within 5% of NVIDIA baseline) |
| **Frame Rate** | 30.02 fps |
| **Compute Units** | CPU + GPU + Neural Engine |

### Architecture

- **Input**: Mel spectrogram (80 mel bands @ 16kHz, hop_length=533)
- **Output**: 52 ARKit blendshapes [0, 1] (Ready Player Me compatible)
- **RNN Type**: Unidirectional GRU (4 layers, 256 hidden units)
- **Stateful**: Yes (maintains hidden state for streaming)

### Input/Output Specification

#### Inputs

1. **audio_features** `(1, time, 80)` - Float32
   - Mel spectrogram audio features
   - Batch size: 1
   - Time dimension: Flexible (1-500 frames, ~16 seconds max)
   - Features: 80 mel bands
   - Each frame: ~33ms of audio @ 30fps

2. **hidden_state** `(4, 1, 256)` - Float32
   - RNN hidden state from previous chunk
   - Layers: 4
   - Batch size: 1
   - Hidden units: 256
   - **First chunk**: Pass zeros
   - **Subsequent chunks**: Feed back `new_hidden_state` from previous inference

#### Outputs

1. **blendshapes** `(1, time, 52)` - Float32
   - 52 ARKit facial blendshape values
   - Range: [0, 1]
   - Ready Player Me compatible
   - Time dimension matches input

2. **new_hidden_state** `(4, 1, 256)` - Float32
   - Updated RNN hidden state
   - Pass this to next chunk for temporal continuity
   - Essential for maintaining smooth transitions

### ARKit 52 Blendshape Order

```
0:  eyeBlinkLeft          18: mouthClose           36: mouthPressRight
1:  eyeLookDownLeft       19: mouthFunnel          37: mouthLowerDownLeft
2:  eyeLookInLeft         20: mouthPucker          38: mouthLowerDownRight
3:  eyeLookOutLeft        21: mouthLeft            39: mouthUpperUpLeft
4:  eyeLookUpLeft         22: mouthRight           40: mouthUpperUpRight
5:  eyeSquintLeft         23: mouthSmileLeft       41: browDownLeft
6:  eyeWideLeft           24: mouthSmileRight      42: browDownRight
7:  eyeBlinkRight         25: mouthFrownLeft       43: browInnerUp
8:  eyeLookDownRight      26: mouthFrownRight      44: browOuterUpLeft
9:  eyeLookInRight        27: mouthDimpleLeft      45: browOuterUpRight
10: eyeLookOutRight       28: mouthDimpleRight     46: cheekPuff
11: eyeLookUpRight        29: mouthStretchLeft     47: cheekSquintLeft
12: eyeSquintRight        30: mouthStretchRight    48: cheekSquintRight
13: eyeWideRight          31: mouthRollLower       49: noseSneerLeft
14: jawForward            32: mouthRollUpper       50: noseSneerRight
15: jawLeft               33: mouthShrugLower      51: tongueOut
16: jawRight              34: mouthShrugUpper
17: jawOpen               35: mouthPressLeft
```

## iOS Integration

### Step 1: Add Model to Xcode Project

1. Drag `StreamingAudio2Face.mlpackage` into your Xcode project
2. Xcode will automatically generate Swift model class
3. Ensure "Target Membership" is checked for your app target

### Step 2: Import and Use

```swift
import CoreML

// Initialize model
let model = try StreamingAudio2Face(configuration: MLModelConfiguration())

// Create inputs
let audioFeatures: MLMultiArray = ... // Your mel spectrogram (1, time, 80)
let hiddenState = try MLMultiArray(shape: [4, 1, 256], dataType: .float32)

// Run inference
let input = StreamingAudio2FaceInput(
    audio_features: audioFeatures,
    hidden_state: hiddenState
)
let output = try model.prediction(input: input)

// Get results
let blendshapes = output.blendshapes        // (1, time, 52)
let newHiddenState = output.new_hidden_state // (4, 1, 256)

// Pass newHiddenState to next chunk for continuity
```

### Step 3: See Full Example

Refer to `ios_usage_example.swift` for:
- Complete inference engine
- Audio preprocessing pipeline
- Real-time microphone integration
- Ready Player Me avatar integration
- Performance optimization tips

## Performance

### Expected Inference Time

| Device | Inference Time per Frame | FPS |
|--------|--------------------------|-----|
| iPhone 15 Pro | ~0.3ms | 3,300+ |
| iPhone 14 | ~0.5ms | 2,000+ |
| iPhone 12 | ~1.0ms | 1,000+ |
| iPhone X | ~2.0ms | 500+ |

**Real-time capable**: All devices since iPhone X can run at 30fps with plenty of headroom.

### Memory Usage

- **Model size**: 2.1 MB
- **Runtime memory**: ~10-20 MB
- **Peak memory**: ~30 MB (during initialization)

### Battery Impact

- **Minimal**: Neural Engine is power-efficient
- **Typical power draw**: 50-100mW during inference
- **Hours of use**: 8+ hours continuous on typical devices

## Audio Preprocessing

### Required Format

- **Sample rate**: 16,000 Hz
- **Channels**: Mono
- **Format**: Float32 PCM
- **Hop length**: 533 samples (30.02 fps)
- **Frame length**: 1024 samples
- **Mel bands**: 80
- **Frequency range**: 0-8000 Hz

### Preprocessing Pipeline

1. **Resample audio** to 16kHz (if needed)
2. **Convert to mono** (if stereo)
3. **Compute STFT** (n_fft=1024, hop_length=533, window='hann')
4. **Convert to mel scale** (80 bands, 0-8000 Hz)
5. **Convert to MLMultiArray** (1, time, 80)

### Options

**Option 1**: Implement in Swift using Accelerate framework
- Pros: Lowest latency, no network calls
- Cons: Complex implementation

**Option 2**: Use server-side preprocessing
- Pros: Simpler client code
- Cons: Network latency, data costs

**Option 3**: Use TensorFlow Lite audio ops
- Pros: Battle-tested preprocessing
- Cons: Additional dependency

## State Management

### Streaming Inference Flow

```
┌─────────────────────────────────────────┐
│ 1. Initialize hidden state to zeros     │
│    hidden = zeros(4, 1, 256)             │
└─────────────┬───────────────────────────┘
              │
              ▼
┌─────────────────────────────────────────┐
│ 2. Process audio chunk 1                │
│    blendshapes1, hidden = model(audio1) │
└─────────────┬───────────────────────────┘
              │
              ▼
┌─────────────────────────────────────────┐
│ 3. Process audio chunk 2                │
│    blendshapes2, hidden = model(audio2) │  ← Use hidden from step 2
└─────────────┬───────────────────────────┘
              │
              ▼
┌─────────────────────────────────────────┐
│ 4. Continue for more chunks...          │
│    State maintains temporal coherence    │
└─────────────┬───────────────────────────┘
              │
              ▼
┌─────────────────────────────────────────┐
│ 5. New conversation? Reset state         │
│    hidden = zeros(4, 1, 256)             │
└─────────────────────────────────────────┘
```

### When to Reset State

- ✅ **New conversation** with different speaker
- ✅ **Long silence** (>5 seconds)
- ✅ **Context change** (different audio source)
- ❌ **Short pauses** in speech (maintain continuity)
- ❌ **Between words** (state is critical here!)

## Ready Player Me Integration

### Applying Blendshapes

```swift
import ReadyPlayerMeSDK

// Get blendshapes from model
let blendshapes: [Float] = ... // 52 values from model

// Convert to dictionary
let blendshapeDict = StreamingAudio2FaceEngine.blendshapesToDictionary(blendshapes)

// Apply to avatar (pseudo-code)
for (name, value) in blendshapeDict {
    avatarController.setBlendshape(name, value: value)
}

// Update at 30fps
Timer.scheduledTimer(withTimeInterval: 1.0/30.0, repeats: true) { _ in
    // Apply next frame blendshapes
}
```

## Troubleshooting

### Common Issues

**Issue**: Model not loading
- **Solution**: Ensure iOS deployment target >= iOS 16
- Check model is included in app bundle

**Issue**: Slow inference
- **Solution**: Verify Neural Engine is being used (check MLModelConfiguration)
- Reduce input sequence length

**Issue**: Blendshapes look wrong
- **Solution**: Check mel spectrogram preprocessing matches training config
- Verify audio is 16kHz mono

**Issue**: Temporal discontinuities
- **Solution**: Ensure hidden state is passed between chunks
- Don't reset state too frequently

## Export Details

### How to Re-export

```bash
# Activate virtual environment
source venv311/bin/activate

# Run export script
python3 export_coreml.py

# Output: models/StreamingAudio2Face.mlpackage
```

### Export Configuration

From `configs/exact_30fps_config.yaml`:

```yaml
export:
  quantize: true           # int8 quantization
  quantization_bits: 8
  target_platform: "ios16"
  compute_units: "ALL"     # CPU + GPU + Neural Engine
```

### Model Optimization

- ✅ **Quantized**: Weights compressed to int8 (4x smaller)
- ✅ **Neural Engine**: Optimized for ANE execution
- ✅ **Graph optimization**: Fused operations for speed
- ✅ **Memory layout**: Optimized tensor formats

## License

Model trained on OpenAI TTS + NVIDIA Audio2Face-3D data.
For commercial use, review licensing terms for:
- OpenAI TTS API
- NVIDIA Audio2Face-3D API
- Ready Player Me SDK (if used)

## Support

For issues or questions:
- Check `ios_usage_example.swift` for reference implementation
- Review `export_coreml.py` for export details
- See `EXPERIMENTS.md` for training history
