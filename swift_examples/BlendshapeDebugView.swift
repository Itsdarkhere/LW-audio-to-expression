import SwiftUI

/// Debug view to visualize which blendshapes are active
struct BlendshapeDebugView: View {
    @ObservedObject var player: BlendshapeAnimationPlayer
    let blendshapeNames: [String]

    var body: some View {
        VStack(spacing: 0) {
            Text("Active Blendshapes")
                .font(.headline)
                .padding(8)
                .frame(maxWidth: .infinity)
                .background(.ultraThinMaterial)

            ScrollView {
                VStack(spacing: 4) {
                    if let frameData = player.getFrameData(player.currentFrame) {
                        ForEach(Array(zip(frameData.indices, frameData)), id: \.0) { index, value in
                            let scaledValue = min(max(value * player.intensity, 0.0), 1.0)

                            if scaledValue > 0.01 { // Only show active ones
                                HStack(spacing: 8) {
                                    // Name
                                    Text(blendshapeNames.indices.contains(index) ? blendshapeNames[index] : "BS\(index)")
                                        .font(.caption2)
                                        .frame(width: 120, alignment: .leading)

                                    // Progress bar
                                    GeometryReader { geo in
                                        ZStack(alignment: .leading) {
                                            Rectangle()
                                                .fill(.gray.opacity(0.3))

                                            Rectangle()
                                                .fill(colorForValue(scaledValue))
                                                .frame(width: geo.size.width * CGFloat(scaledValue))
                                        }
                                    }
                                    .frame(height: 12)

                                    // Value
                                    Text(String(format: "%.3f", scaledValue))
                                        .font(.caption2)
                                        .monospacedDigit()
                                        .frame(width: 45, alignment: .trailing)
                                }
                                .padding(.horizontal, 8)
                                .padding(.vertical, 2)
                            }
                        }
                    }
                }
                .padding(.vertical, 8)
            }
        }
        .background(.black.opacity(0.8))
        .cornerRadius(12)
    }

    func colorForValue(_ value: Float) -> Color {
        if value > 0.7 {
            return .red
        } else if value > 0.4 {
            return .orange
        } else if value > 0.2 {
            return .yellow
        } else {
            return .green
        }
    }
}

// MARK: - Usage in your main view

extension AvatarAnimatedView {
    /// Add this to your view hierarchy to see debug info
    var withDebugOverlay: some View {
        ZStack {
            self

            // Debug panel on the right side
            HStack {
                Spacer()

                BlendshapeDebugView(
                    player: animationPlayer,
                    blendshapeNames: ARKitBlendshapeNames.standard52
                )
                .frame(width: 300)
                .padding(.trailing, 16)
            }
        }
    }
}

// MARK: - Standard ARKit Blendshape Names

struct ARKitBlendshapeNames {
    static let standard52: [String] = [
        "browDownLeft",         // 0
        "browDownRight",        // 1
        "browInnerUp",          // 2
        "browOuterUpLeft",      // 3
        "browOuterUpRight",     // 4
        "cheekPuff",            // 5
        "cheekSquintLeft",      // 6
        "cheekSquintRight",     // 7
        "eyeBlinkLeft",         // 8
        "eyeBlinkRight",        // 9
        "eyeLookDownLeft",      // 10
        "eyeLookDownRight",     // 11
        "eyeLookInLeft",        // 12
        "eyeLookInRight",       // 13
        "eyeLookOutLeft",       // 14
        "eyeLookOutRight",      // 15
        "eyeLookUpLeft",        // 16
        "eyeLookUpRight",       // 17
        "eyeSquintLeft",        // 18
        "eyeSquintRight",       // 19
        "eyeWideLeft",          // 20
        "eyeWideRight",         // 21
        "jawForward",           // 22
        "jawLeft",              // 23
        "jawOpen",              // 24
        "jawRight",             // 25
        "mouthClose",           // 26
        "mouthDimpleLeft",      // 27
        "mouthDimpleRight",     // 28
        "mouthFrownLeft",       // 29
        "mouthFrownRight",      // 30
        "mouthFunnel",          // 31
        "mouthLeft",            // 32
        "mouthLowerDownLeft",   // 33
        "mouthLowerDownRight",  // 34
        "mouthPressLeft",       // 35
        "mouthPressRight",      // 36
        "mouthPucker",          // 37
        "mouthRight",           // 38
        "mouthRollLower",       // 39
        "mouthRollUpper",       // 40
        "mouthShrugLower",      // 41
        "mouthShrugUpper",      // 42
        "mouthSmileLeft",       // 43
        "mouthSmileRight",      // 44
        "mouthStretchLeft",     // 45
        "mouthStretchRight",    // 46
        "mouthUpperUpLeft",     // 47
        "mouthUpperUpRight",    // 48
        "noseSneerLeft",        // 49
        "noseSneerRight",       // 50
        "tongueOut"             // 51
    ]
}
