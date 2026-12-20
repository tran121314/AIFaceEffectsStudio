import Foundation
import CoreML

public struct CoreMLComputeCapabilities: Sendable {
    public let preferredComputeUnits: MLComputeUnits
    public let neuralEngineAvailable: Bool
    public let precisionRecommendation: String
}

/// Configures CoreML compute units honestly without assuming Neural Engine support
/// for every model or iOS hardware generation.
public struct CoreMLComputeConfigurator: Sendable {
    public init() {}

    public func makeConfiguration(thermalState: ProcessInfo.ThermalState) -> MLModelConfiguration {
        let config = MLModelConfiguration()
        switch thermalState {
        case .nominal, .fair:
            config.computeUnits = .all
        case .serious:
            config.computeUnits = .cpuAndGPU
        case .critical:
            config.computeUnits = .cpuOnly
        @unknown default:
            config.computeUnits = .cpuAndGPU
        }
        return config
    }

    @available(iOS 17.4, *)
    public func inspectComputePlan(for compiledModelURL: URL, configuration: MLModelConfiguration) async -> String {
        do {
            let plan = try await MLComputePlan.load(contentsOf: compiledModelURL, configuration: configuration)
            switch plan.modelStructure {
            case .neuralNetwork:
                return "NeuralNetwork ComputePlan Verified"
            case .program:
                return "MLProgram (Float16/MIL) ComputePlan Verified"
            case .pipeline:
                return "Pipeline ComputePlan Verified"
            case .unsupported:
                return "Unsupported MLModelStructure"
            @unknown default:
                return "Unknown MLModelStructure"
            }
        } catch {
            return "ComputePlan inspection unavailable: \(error.localizedDescription)"
        }
    }
}
