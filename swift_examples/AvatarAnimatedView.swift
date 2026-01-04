import SwiftUI
import RealityKit

/// Updated AvatarTestView that plays CSV blendshape animation data
struct AvatarAnimatedView: View {
    @State private var avatarEntity: Entity?
    @State private var blendShapeEntity: Entity?
    @StateObject var animationPlayer = BlendshapeAnimationPlayer() // Changed from private
    @State private var showDebug = false // Toggle for debug view

    var body: some View {
        ZStack {
            Color.black.ignoresSafeArea()

            // 3D Avatar in background (this stays in the center/background)
            RealityView { content in
                do {
                    guard let url = Bundle.main.url(forResource: "talking_avatar5", withExtension: "usdc") else {
                        print("❌ File not found")
                        return
                    }

                    let rootEntity = try await Entity(contentsOf: url)
                    avatarEntity = rootEntity

                    // Setup blend shapes on entities with ModelComponent
                    setupBlendShapes(entity: rootEntity)

                    // Load animation data
                    loadAnimationData()

                    let anchor = AnchorEntity(world: .zero)
                    anchor.addChild(rootEntity)
                    content.add(anchor)

                } catch {
                    print("❌ Error loading avatar: \(error)")
                }
            }

            // Debug view overlay (right side)
            if showDebug {
                HStack {
                    Spacer()
                    BlendshapeDebugView(
                        player: animationPlayer,
                        blendshapeNames: ARKitBlendshapeNames.standard52
                    )
                    .frame(width: 300)
                    .padding(.trailing, 8)
                }
            }

            // Animation controls overlay - moved to bottom
            VStack(spacing: 0) {
                // Debug toggle button at top
                HStack {
                    Spacer()
                    Button(action: { showDebug.toggle() }) {
                        HStack {
                            Image(systemName: showDebug ? "eye.slash.fill" : "eye.fill")
                            Text(showDebug ? "Hide Debug" : "Show Debug")
                        }
                        .font(.caption)
                        .padding(8)
                        .background(.ultraThinMaterial)
                        .cornerRadius(8)
                    }
                    .padding(.top, 50)
                    .padding(.trailing, 16)
                }

                Spacer()

                VStack(spacing: 12) {
                    // Animation Info
                    VStack(spacing: 4) {
                        Text("Frame: \(animationPlayer.currentFrame) / \(animationPlayer.totalFrames)")
                            .font(.caption)
                            .padding(8)
                            .background(.ultraThinMaterial)
                            .cornerRadius(8)

                        // Progress bar
                        ProgressView(value: animationPlayer.progress)
                            .progressViewStyle(.linear)
                            .frame(width: 200)
                            .padding(8)
                            .background(.ultraThinMaterial)
                            .cornerRadius(8)
                    }

                    // Playback Controls
                    HStack(spacing: 16) {
                        Button(action: togglePlayback) {
                            HStack {
                                Image(systemName: animationPlayer.isPlaying ? "pause.fill" : "play.fill")
                                Text(animationPlayer.isPlaying ? "Pause" : "Play")
                            }
                        }
                        .padding(12)
                        .background(.ultraThinMaterial)
                        .cornerRadius(8)

                        Button("Stop") {
                            animationPlayer.stop()
                        }
                        .padding(12)
                        .background(.ultraThinMaterial)
                        .cornerRadius(8)

                        Button("Restart") {
                            animationPlayer.stop()
                            animationPlayer.play(fps: 60.0)
                        }
                        .padding(12)
                        .background(.ultraThinMaterial)
                        .cornerRadius(8)
                    }

                    // Frame Scrubbing
                    HStack(spacing: 12) {
                        Button("⏮ Start") {
                            animationPlayer.seekToFrame(0)
                        }
                        .font(.caption)
                        .padding(8)
                        .background(.ultraThinMaterial)
                        .cornerRadius(8)

                        Button("← -10") {
                            animationPlayer.seekToFrame(max(0, animationPlayer.currentFrame - 10))
                        }
                        .font(.caption)
                        .padding(8)
                        .background(.ultraThinMaterial)
                        .cornerRadius(8)

                        Button("+10 →") {
                            animationPlayer.seekToFrame(min(animationPlayer.totalFrames - 1, animationPlayer.currentFrame + 10))
                        }
                        .font(.caption)
                        .padding(8)
                        .background(.ultraThinMaterial)
                        .cornerRadius(8)

                        Button("⏭ End") {
                            animationPlayer.seekToFrame(animationPlayer.totalFrames - 1)
                        }
                        .font(.caption)
                        .padding(8)
                        .background(.ultraThinMaterial)
                        .cornerRadius(8)
                    }

                    // Intensity Control
                    VStack(spacing: 4) {
                        Text("Intensity: \(String(format: "%.1f", animationPlayer.intensity))x")
                            .font(.caption)

                        HStack(spacing: 8) {
                            Text("0.5x")
                                .font(.caption2)
                            Slider(value: Binding(
                                get: { Double(animationPlayer.intensity) },
                                set: { animationPlayer.intensity = Float($0) }
                            ), in: 0.5...10.0)
                            .frame(width: 150)
                            Text("10x")
                                .font(.caption2)
                        }

                        HStack(spacing: 8) {
                            ForEach([1.0, 3.0, 5.0, 8.0], id: \.self) { value in
                                Button("\(Int(value))x") {
                                    animationPlayer.intensity = Float(value)
                                }
                                .font(.caption2)
                                .padding(4)
                                .background(.ultraThinMaterial)
                                .cornerRadius(4)
                            }
                        }
                    }
                    .padding(8)
                    .background(.ultraThinMaterial)
                    .cornerRadius(8)

                    // FPS Control
                    HStack(spacing: 8) {
                        Text("Speed:")
                            .font(.caption)

                        ForEach([30, 60, 120], id: \.self) { fps in
                            Button("\(fps) fps") {
                                if animationPlayer.isPlaying {
                                    animationPlayer.pause()
                                    animationPlayer.play(fps: Double(fps))
                                }
                            }
                            .font(.caption2)
                            .padding(6)
                            .background(.ultraThinMaterial)
                            .cornerRadius(6)
                        }
                    }
                    .padding(8)
                    .background(.ultraThinMaterial)
                    .cornerRadius(8)
                }
                .padding()
                .padding(.bottom, 0)
            }
        }
        .ignoresSafeArea(.all, edges: .bottom)
    }

    // MARK: - Helper Functions

    func setupBlendShapes(entity: Entity) {
        // Find entities with ModelComponent and setup blend shapes
        if let modelComponent = entity.components[ModelComponent.self] {
            let mesh = modelComponent.mesh
            let blendShapeMapping = BlendShapeWeightsMapping(meshResource: mesh)
            let blendComponent = BlendShapeWeightsComponent(weightsMapping: blendShapeMapping)
            entity.components.set(blendComponent)

            if blendShapeEntity == nil {
                blendShapeEntity = entity

                // Set this entity as the animation target
                animationPlayer.setTargetEntity(entity)

                // Log blendshape info
                if let firstSet = blendComponent.weightSet.first {
                    let count = firstSet.weights.count
                    print("🔍 Found \(count) blendshapes in model")
                    print("✅ Blendshape entity set up for animation")
                }
            }
        }

        // Recursively process children
        for child in entity.children {
            setupBlendShapes(entity: child)
        }
    }

    func loadAnimationData() {
        // Try to load the male model output CSV
        // You can change this to load different CSV files

        // Option 1: Load from bundle (if you added the CSV to your Xcode project)
        let success = animationPlayer.loadCSV(named: "male_model_blendshapes_output")

        if !success {
            print("⚠️ Could not load CSV from bundle")
            print("💡 Add 'male_model_blendshapes_output.csv' to your Xcode project")
            print("💡 Or update the path in loadAnimationData()")
        }
    }

    func togglePlayback() {
        if animationPlayer.isPlaying {
            animationPlayer.pause()
        } else {
            animationPlayer.play(fps: 60.0)
        }
    }
}

// MARK: - Preview

#Preview {
    AvatarAnimatedView()
}
