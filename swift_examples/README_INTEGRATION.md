# Blendshape Animation Player - Integration Guide

## What You Got

Two new Swift files that load and play CSV blendshape animation data:

1. **BlendshapeAnimationPlayer.swift** - Core animation player class
2. **AvatarAnimatedView.swift** - Updated view that uses the player

## Quick Start

### Step 1: Add Files to Your Xcode Project

1. Drag `BlendshapeAnimationPlayer.swift` into your Xcode project
2. Drag `AvatarAnimatedView.swift` into your Xcode project (optional, for reference)

### Step 2: Add CSV Data to Your Project

1. In Xcode, right-click your project in the navigator
2. Select "Add Files to [YourProject]..."
3. Navigate to: `/Users/valtteri/work/lightweight-audio-to-expression/male_model_blendshapes_output.csv`
4. Check "Copy items if needed"
5. Make sure your target is selected
6. Click "Add"

### Step 3: Use the Player in Your Existing View

Replace your existing `AvatarTestView` with code from `AvatarAnimatedView.swift`, or manually integrate:

```swift
import SwiftUI
import RealityKit

struct AvatarTestView: View {
    @State private var avatarEntity: Entity?
    @State private var blendShapeEntity: Entity?

    // ADD THIS:
    @StateObject private var animationPlayer = BlendshapeAnimationPlayer()

    var body: some View {
        ZStack {
            Color.black.ignoresSafeArea()

            RealityView { content in
                // Your existing avatar loading code...
                let rootEntity = try await Entity(contentsOf: url)
                avatarEntity = rootEntity
                setupBlendShapes(entity: rootEntity)

                // ADD THIS: Load animation after setup
                loadAnimationData()

                // Rest of your code...
            }

            // REPLACE your button controls with:
            VStack {
                Spacer()

                // Animation info
                Text("Frame: \\(animationPlayer.currentFrame) / \\(animationPlayer.totalFrames)")
                    .padding()
                    .background(.ultraThinMaterial)

                // Play/Pause button
                Button(action: {
                    if animationPlayer.isPlaying {
                        animationPlayer.pause()
                    } else {
                        animationPlayer.play(fps: 60.0)
                    }
                }) {
                    Text(animationPlayer.isPlaying ? "⏸ Pause" : "▶️ Play")
                }
                .padding()
                .background(.ultraThinMaterial)
            }
        }
    }

    // UPDATE your setupBlendShapes function:
    func setupBlendShapes(entity: Entity) {
        if let modelComponent = entity.components[ModelComponent.self] {
            let mesh = modelComponent.mesh
            let blendShapeMapping = BlendShapeWeightsMapping(meshResource: mesh)
            let blendComponent = BlendShapeWeightsComponent(weightsMapping: blendShapeMapping)
            entity.components.set(blendComponent)

            if blendShapeEntity == nil {
                blendShapeEntity = entity

                // ADD THIS: Set as animation target
                animationPlayer.setTargetEntity(entity)
            }
        }

        for child in entity.children {
            setupBlendShapes(entity: child)
        }
    }

    // ADD THIS: Load animation data
    func loadAnimationData() {
        _ = animationPlayer.loadCSV(named: "male_model_blendshapes_output")
    }
}
```

## Features

### Play Controls

```swift
// Play at 60fps
animationPlayer.play(fps: 60.0)

// Pause
animationPlayer.pause()

// Stop and reset
animationPlayer.stop()
```

### Frame Navigation

```swift
// Jump to specific frame
animationPlayer.seekToFrame(100)

// Get current frame data
if let weights = animationPlayer.getFrameData(currentFrame) {
    print("52 blendshape weights: \\(weights)")
}
```

### Progress Monitoring

```swift
// Current frame (published, auto-updates UI)
Text("Frame: \\(animationPlayer.currentFrame)")

// Progress (0.0 to 1.0)
ProgressView(value: animationPlayer.progress)

// Is playing?
if animationPlayer.isPlaying {
    // Show pause button
}
```

## Loading Different CSV Files

### From Bundle

```swift
// Load from bundle (file must be added to Xcode project)
animationPlayer.loadCSV(named: "male_model_blendshapes_output")
```

### From File URL

```swift
// Load from specific path
if let url = URL(string: "file:///path/to/your/animation.csv") {
    animationPlayer.loadCSV(from: url)
}
```

### From String

```swift
// Load from CSV string (useful for network loading)
let csvContent = """
0.1,0.2,0.3,...
0.15,0.22,0.31,...
"""
animationPlayer.loadCSVContent(csvContent)
```

## CSV Format Requirements

- Each row = 1 frame
- Each row must have exactly **52 values** (ARKit blendshapes)
- Values are comma-separated floats (0.0 to 1.0)
- No header row

Example:
```csv
0.000527,0.000269,0.000299,...,0.000491
0.000455,0.000219,0.000262,...,0.000456
```

## Testing Female Model

To test the female model output instead:

1. Add `female_model_blendshapes_output.csv` to your project
2. Change the load call:

```swift
func loadAnimationData() {
    animationPlayer.loadCSV(named: "female_model_blendshapes_output")
}
```

## Performance Notes

- **60fps**: Default, smooth animation
- **30fps**: Lower CPU usage
- **120fps**: Ultra-smooth (if device supports)

The male model inference runs at ~7ms per chunk, so 60fps playback should be buttery smooth!

## Troubleshooting

### CSV Not Found

If you see "❌ CSV file not found":
1. Check the file is in your Xcode project navigator
2. Check the file is added to your target (click file → File Inspector → Target Membership)
3. Verify the filename matches exactly (case-sensitive)

### Wrong Number of Blendshapes

If you see "⚠️ Line X has N values, expected 52":
- Your CSV has the wrong number of columns
- Make sure you're using the output from the Python model (52 ARKit blendshapes)

### Animation Doesn't Update

If the avatar doesn't move:
1. Make sure you called `animationPlayer.setTargetEntity(entity)` after setup
2. Verify the entity has `BlendShapeWeightsComponent`
3. Check that `blendShapeEntity` is set correctly

## Next Steps

- Load female model CSV and compare outputs
- Adjust FPS based on your device performance
- Add audio sync (sync animation frames with audio playback)
- Export to different formats (USD, FBX, etc.)

## Advanced: Real-time Inference

To use the CoreML model for real-time inference instead of pre-recorded CSV:

1. See `Audio2FaceInference.swift` for CoreML integration
2. Replace CSV loading with live audio → model → blendshapes pipeline
3. Use `BlendshapeAnimationPlayer` just for playback/recording features
