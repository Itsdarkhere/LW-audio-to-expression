import Foundation
import CoreML
import Accelerate

/// Real-time audio-to-face inference for iOS
/// Converts audio features to ARKit 52 blendshapes
class Audio2FaceInference {

    // MARK: - Properties

    private let model: MLModel
    private let gender: Gender

    // Audio preprocessing parameters (must match training config)
    private let sampleRate: Int = 16000
    private let nMels: Int = 80
    private let hopLength: Int = 160  // 10ms at 16kHz = 100fps
    private let nFFT: Int = 1024
    private let windowLength: Int = 400  // 25ms window

    enum Gender: String {
        case male = "StreamingAudio2Face_Male"
        case female = "StreamingAudio2Face_Female"
    }

    // MARK: - Initialization

    init(gender: Gender) throws {
        self.gender = gender

        // Load the CoreML model
        guard let modelURL = Bundle.main.url(forResource: gender.rawValue, withExtension: "mlpackage") else {
            throw InferenceError.modelNotFound(gender.rawValue)
        }

        let config = MLModelConfiguration()
        config.computeUnits = .all  // Use Neural Engine + GPU + CPU

        self.model = try MLModel(contentsOf: modelURL, configuration: config)

        print("✓ Loaded \(gender.rawValue) model")
    }

    // MARK: - Inference

    /// Process audio chunk and return blendshapes
    /// - Parameter audioBuffer: PCM audio samples (16kHz, mono, float32 in range [-1, 1])
    /// - Returns: ARKit 52 blendshapes (time_steps x 52) in range [0, 1]
    func processAudio(_ audioBuffer: [Float]) throws -> [[Float]] {

        // 1. Convert audio to mel spectrogram
        let melSpectrogram = try computeMelSpectrogram(audioBuffer)

        // 2. Create MLMultiArray input
        let inputArray = try createMLMultiArray(from: melSpectrogram)

        // 3. Run inference
        let input = try MLDictionaryFeatureProvider(dictionary: ["audio_features": inputArray])
        let output = try model.prediction(from: input)

        // 4. Extract blendshapes
        guard let outputArray = output.featureValue(for: "blendshapes")?.multiArrayValue else {
            throw InferenceError.invalidOutput
        }

        // 5. Convert to Swift array
        return try convertToArray(outputArray)
    }

    // MARK: - Audio Preprocessing

    private func computeMelSpectrogram(_ audioBuffer: [Float]) throws -> [[Float]] {
        // This is a simplified version - in production you'd use a proper
        // audio processing library like Accelerate or a custom STFT implementation

        let numFrames = (audioBuffer.count - windowLength) / hopLength + 1
        var melSpec = Array(repeating: Array(repeating: Float(0), count: nMels), count: numFrames)

        for frame in 0..<numFrames {
            let startIdx = frame * hopLength
            let endIdx = min(startIdx + windowLength, audioBuffer.count)
            let audioFrame = Array(audioBuffer[startIdx..<endIdx])

            // Compute STFT and convert to mel scale
            // (Simplified - use proper implementation in production)
            let melFeatures = simplifiedMelTransform(audioFrame)
            melSpec[frame] = melFeatures
        }

        return melSpec
    }

    private func simplifiedMelTransform(_ audioFrame: [Float]) -> [Float] {
        // Placeholder - implement proper mel filterbank
        // For production, use vDSP or a proper audio library
        return Array(repeating: 0.0, count: nMels)
    }

    // MARK: - Helper Methods

    private func createMLMultiArray(from melSpec: [[Float]]) throws -> MLMultiArray {
        let shape = [1, melSpec.count, nMels] as [NSNumber]  // (batch=1, time, mels)
        let array = try MLMultiArray(shape: shape, dataType: .float32)

        for t in 0..<melSpec.count {
            for m in 0..<nMels {
                let index = [0, t, m] as [NSNumber]
                array[index] = NSNumber(value: melSpec[t][m])
            }
        }

        return array
    }

    private func convertToArray(_ mlArray: MLMultiArray) throws -> [[Float]] {
        guard mlArray.shape.count == 3 else {
            throw InferenceError.invalidArrayShape
        }

        let timeSteps = mlArray.shape[1].intValue
        let numBlendshapes = mlArray.shape[2].intValue

        var result = Array(repeating: Array(repeating: Float(0), count: numBlendshapes), count: timeSteps)

        for t in 0..<timeSteps {
            for b in 0..<numBlendshapes {
                let index = [0, t, b] as [NSNumber]
                result[t][b] = mlArray[index].floatValue
            }
        }

        return result
    }

    // MARK: - Errors

    enum InferenceError: Error {
        case modelNotFound(String)
        case invalidInput
        case invalidOutput
        case invalidArrayShape
        case audioProcessingFailed
    }
}


// MARK: - ARKit Blendshape Names

extension Audio2FaceInference {

    /// ARKit 52 blendshape names (in order)
    static let blendshapeNames: [String] = [
        "eyeBlinkLeft",
        "eyeLookDownLeft",
        "eyeLookInLeft",
        "eyeLookOutLeft",
        "eyeLookUpLeft",
        "eyeSquintLeft",
        "eyeWideLeft",
        "eyeBlinkRight",
        "eyeLookDownRight",
        "eyeLookInRight",
        "eyeLookOutRight",
        "eyeLookUpRight",
        "eyeSquintRight",
        "eyeWideRight",
        "jawForward",
        "jawLeft",
        "jawRight",
        "jawOpen",
        "mouthClose",
        "mouthFunnel",
        "mouthPucker",
        "mouthLeft",
        "mouthRight",
        "mouthSmileLeft",
        "mouthSmileRight",
        "mouthFrownLeft",
        "mouthFrownRight",
        "mouthDimpleLeft",
        "mouthDimpleRight",
        "mouthStretchLeft",
        "mouthStretchRight",
        "mouthRollLower",
        "mouthRollUpper",
        "mouthShrugLower",
        "mouthShrugUpper",
        "mouthPressLeft",
        "mouthPressRight",
        "mouthLowerDownLeft",
        "mouthLowerDownRight",
        "mouthUpperUpLeft",
        "mouthUpperUpRight",
        "browDownLeft",
        "browDownRight",
        "browInnerUp",
        "browOuterUpLeft",
        "browOuterUpRight",
        "cheekPuff",
        "cheekSquintLeft",
        "cheekSquintRight",
        "noseSneerLeft",
        "noseSneerRight",
        "tongueOut"
    ]

    /// Convert blendshape array to dictionary
    static func toDictionary(_ blendshapes: [Float]) -> [String: Float] {
        var dict: [String: Float] = [:]
        for (index, name) in blendshapeNames.enumerated() {
            if index < blendshapes.count {
                dict[name] = blendshapes[index]
            }
        }
        return dict
    }
}


// MARK: - Usage Example

/*
 // Example Usage:

 // 1. Initialize the inference engine
 let maleInference = try Audio2FaceInference(gender: .male)
 let femaleInference = try Audio2FaceInference(gender: .female)

 // 2. Capture audio from microphone (16kHz, mono)
 let audioBuffer: [Float] = captureAudioFromMicrophone()  // Your audio capture code

 // 3. Run inference
 let blendshapes = try maleInference.processAudio(audioBuffer)
 // blendshapes is [[Float]] with shape (time_steps, 52)

 // 4. Use with ARKit
 for (frameIndex, frameBlendshapes) in blendshapes.enumerated() {
     // Convert to dictionary for easier use with ARKit
     let blendshapeDict = Audio2FaceInference.toDictionary(frameBlendshapes)

     // Apply to your ARKit character
     applyBlendshapesToCharacter(blendshapeDict, at: frameIndex)
 }

 // 5. Real-time streaming example
 func processRealtimeAudio() {
     let inference = try! Audio2FaceInference(gender: .male)

     // Capture audio in chunks (e.g., 0.1-0.5 seconds)
     while streaming {
         let chunk = captureAudioChunk()  // 0.2 second chunk
         let blendshapes = try! inference.processAudio(chunk)

         // Apply immediately to character
         for (frameIndex, frameBlendshapes) in blendshapes.enumerated() {
             animateCharacter(with: frameBlendshapes, at: currentTime + Double(frameIndex) * 0.01)
         }
     }
 }
 */
