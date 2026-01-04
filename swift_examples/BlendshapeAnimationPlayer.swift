import Foundation
import RealityKit
import Combine

/// Loads and plays blendshape animation data from CSV files
/// CSV format: Each row is a frame, each column is a blendshape weight (0.0 - 1.0)
class BlendshapeAnimationPlayer: ObservableObject {

    // MARK: - Published Properties
    @Published var isPlaying = false
    @Published var currentFrame = 0
    @Published var totalFrames = 0
    @Published var progress: Double = 0.0
    @Published var intensity: Float = 3.0 // Multiplier for blendshape values (adjustable)

    // MARK: - Private Properties
    private var blendshapeData: [[Float]] = [] // [frame][blendshape_index]
    private var timer: AnyCancellable?
    private weak var targetEntity: Entity?
    private var fps: Double = 60.0 // Default 60fps

    // MARK: - Public API

    /// Load blendshape data from a CSV file
    /// - Parameter filename: Name of CSV file in bundle (without extension)
    /// - Returns: True if loaded successfully
    func loadCSV(named filename: String) -> Bool {
        guard let url = Bundle.main.url(forResource: filename, withExtension: "csv") else {
            print("❌ CSV file not found: \(filename).csv")
            return false
        }

        return loadCSV(from: url)
    }

    /// Load blendshape data from a CSV file URL
    /// - Parameter url: URL to CSV file
    /// - Returns: True if loaded successfully
    func loadCSV(from url: URL) -> Bool {
        do {
            let csvString = try String(contentsOf: url)
            return parseCSV(csvString)
        } catch {
            print("❌ Error reading CSV: \(error)")
            return false
        }
    }

    /// Load blendshape data from CSV string content
    /// - Parameter csvContent: Raw CSV string data
    /// - Returns: True if parsed successfully
    func loadCSVContent(_ csvContent: String) -> Bool {
        return parseCSV(csvContent)
    }

    /// Set the target entity that has BlendShapeWeightsComponent
    /// - Parameter entity: Entity with blend shapes to animate
    func setTargetEntity(_ entity: Entity) {
        self.targetEntity = entity
    }

    /// Start playing the animation
    /// - Parameter fps: Frames per second (default: 60)
    func play(fps: Double = 60.0) {
        guard !blendshapeData.isEmpty else {
            print("⚠️ No animation data loaded")
            return
        }

        self.fps = fps
        isPlaying = true
        currentFrame = 0

        let interval = 1.0 / fps

        timer = Timer.publish(every: interval, on: .main, in: .common)
            .autoconnect()
            .sink { [weak self] _ in
                self?.tick()
            }

        print("▶️ Playing animation at \(fps) fps")
    }

    /// Pause the animation
    func pause() {
        isPlaying = false
        timer?.cancel()
        timer = nil
        print("⏸ Animation paused at frame \(currentFrame)")
    }

    /// Stop and reset the animation
    func stop() {
        pause()
        currentFrame = 0
        progress = 0.0
        print("⏹ Animation stopped")
    }

    /// Jump to a specific frame
    /// - Parameter frame: Target frame index
    func seekToFrame(_ frame: Int) {
        guard frame >= 0 && frame < totalFrames else { return }
        currentFrame = frame
        applyCurrentFrame()
        updateProgress()
    }

    /// Get the blendshape weights for a specific frame
    /// - Parameter frame: Frame index
    /// - Returns: Array of 52 blendshape weights, or nil if invalid
    func getFrameData(_ frame: Int) -> [Float]? {
        guard frame >= 0 && frame < blendshapeData.count else { return nil }
        return blendshapeData[frame]
    }

    // MARK: - Private Methods

    private func parseCSV(_ csvString: String) -> Bool {
        let lines = csvString.components(separatedBy: .newlines)
            .filter { !$0.trimmingCharacters(in: .whitespaces).isEmpty }

        guard !lines.isEmpty else {
            print("❌ CSV is empty")
            return false
        }

        blendshapeData.removeAll()

        for (lineIndex, line) in lines.enumerated() {
            let values = line.components(separatedBy: ",")
                .compactMap { Float($0.trimmingCharacters(in: .whitespaces)) }

            guard values.count == 52 else {
                print("⚠️ Line \(lineIndex + 1) has \(values.count) values, expected 52")
                continue
            }

            blendshapeData.append(values)
        }

        totalFrames = blendshapeData.count
        currentFrame = 0
        progress = 0.0

        print("✅ Loaded \(totalFrames) frames with 52 blendshapes each")

        if totalFrames > 0 {
            let duration = Double(totalFrames) / fps
            print("📊 Animation duration: \(String(format: "%.2f", duration))s at \(fps) fps")
        }

        return totalFrames > 0
    }

    private func tick() {
        guard isPlaying else { return }

        applyCurrentFrame()

        currentFrame += 1
        updateProgress()

        // Loop or stop at end
        if currentFrame >= totalFrames {
            currentFrame = 0 // Loop
            // Uncomment to stop instead:
            // stop()
        }
    }

    private func applyCurrentFrame() {
        guard currentFrame < blendshapeData.count,
              let entity = targetEntity,
              var blendComponent = entity.components[BlendShapeWeightsComponent.self] else {
            return
        }

        let frameWeights = blendshapeData[currentFrame]

        // Apply to all weight sets
        for setIndex in 0..<blendComponent.weightSet.count {
            var weights = blendComponent.weightSet[setIndex].weights

            // Ensure we don't exceed the available blendshapes
            let count = min(weights.count, frameWeights.count)

            for i in 0..<count {
                // Apply intensity multiplier and clamp to 0.0-1.0 range
                let scaledValue = frameWeights[i] * intensity
                weights[i] = min(max(scaledValue, 0.0), 1.0)
            }

            blendComponent.weightSet[setIndex].weights = weights
        }

        entity.components[BlendShapeWeightsComponent.self] = blendComponent
    }

    private func updateProgress() {
        guard totalFrames > 0 else {
            progress = 0.0
            return
        }
        progress = Double(currentFrame) / Double(totalFrames)
    }
}

// MARK: - Usage Example Extension

extension BlendshapeAnimationPlayer {
    /// Example: Load the male model output CSV
    static func loadMaleModelOutput() -> BlendshapeAnimationPlayer {
        let player = BlendshapeAnimationPlayer()

        // Try to load from bundle first
        if !player.loadCSV(named: "male_model_blendshapes_output") {
            print("⚠️ Could not load from bundle")
            print("💡 Make sure 'male_model_blendshapes_output.csv' is added to your Xcode project")

            #if DEBUG
            // In debug builds, try loading from documents directory as fallback
            if let documentsPath = FileManager.default.urls(for: .documentDirectory, in: .userDomainMask).first {
                let csvURL = documentsPath.appendingPathComponent("male_model_blendshapes_output.csv")
                if FileManager.default.fileExists(atPath: csvURL.path) {
                    _ = player.loadCSV(from: csvURL)
                }
            }
            #endif
        }

        return player
    }
}
