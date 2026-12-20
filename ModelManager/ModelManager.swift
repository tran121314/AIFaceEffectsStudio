import Foundation
import CryptoKit
import CoreML

public struct ModelManifestRecord: Identifiable, Codable, Equatable, Sendable {
    public let id: String
    public let name: String
    public let developer: String
    public let license: String
    public let licenseApproved: Bool
    public let version: String
    public let inputShape: String
    public let outputShape: String
    public let inputNormalization: String
    public let precision: String
    public let supportedHardware: String
    public let memoryRequirementMB: Int
    public let sha256: String
    public let fileName: String
    public let testSummary: String
    public let isBuiltInProcedural: Bool
}

public enum ModelManagerError: Error, LocalizedError, Equatable {
    case unapprovedLicense(String)
    case checksumMismatch(expected: String, actual: String)
    case unsupportedFileFormat(String)
    case incompatibleModel(String)
    case fileNotFound(String)

    public var errorDescription: String? {
        switch self {
        case .unapprovedLicense(let name):
            return "Model '\(name)' rejected: missing or unapproved license."
        case .checksumMismatch(let expected, let actual):
            return "SHA-256 checksum mismatch (expected \(expected.prefix(12))..., got \(actual.prefix(12))...)."
        case .unsupportedFileFormat(let ext):
            return "Unsupported model format '.\(ext)'. Only verified .mlmodelc or .mlpackage files are permitted."
        case .incompatibleModel(let reason):
            return "Model is incompatible with this device: \(reason)"
        case .fileNotFound(let path):
            return "Model file not found at \(path)."
        }
    }
}

/// Manages bundled and user-imported Core ML models with strict SHA-256 verification,
/// license enforcement, and safe local caching. Never downloads models from unknown networks
/// and never executes arbitrary archive/ZIP contents.
public final class ModelManager: @unchecked Sendable {
    public static let shared = ModelManager()

    private let fileManager = FileManager.default
    private let modelsDirectory: URL
    private let lock = NSLock()
    private var registry: [ModelManifestRecord] = []

    public init(baseDirectory: URL? = nil) {
        let appSupport = baseDirectory ?? fileManager.urls(for: .applicationSupportDirectory, in: .userDomainMask).first!
        self.modelsDirectory = appSupport.appendingPathComponent("VerifiedModels", isDirectory: true)
        try? fileManager.createDirectory(at: modelsDirectory, withIntermediateDirectories: true)
        loadBundledManifest()
    }

    public func allModels() -> [ModelManifestRecord] {
        lock.lock()
        defer { lock.unlock() }
        return registry
    }

    public func computeSHA256(for fileURL: URL) throws -> String {
        guard fileManager.fileExists(atPath: fileURL.path) else {
            throw ModelManagerError.fileNotFound(fileURL.path)
        }
        let data = try Data(contentsOf: fileURL, options: .mappedIfSafe)
        let digest = SHA256.hash(data: data)
        return digest.map { String(format: "%02x", $0) }.joined()
    }

    /// Validates license, extension (rejecting .zip / executable bundles), and SHA-256 before loading.
    public func verifyModelFile(at url: URL, against record: ModelManifestRecord) throws {
        guard record.licenseApproved, !record.license.trimmingCharacters(in: .whitespaces).isEmpty else {
            throw ModelManagerError.unapprovedLicense(record.name)
        }

        let ext = url.pathExtension.lowercased()
        guard ext == "mlmodelc" || ext == "mlpackage" || ext == "mlmodel" else {
            throw ModelManagerError.unsupportedFileFormat(ext)
        }

        if !record.isBuiltInProcedural && !record.sha256.isEmpty {
            let actualHash = try computeSHA256(for: url)
            guard actualHash.lowercased() == record.sha256.lowercased() else {
                throw ModelManagerError.checksumMismatch(expected: record.sha256, actual: actualHash)
            }
        }
    }

    public func clearModelCache() throws {
        if fileManager.fileExists(atPath: modelsDirectory.path) {
            let contents = try fileManager.contentsOfDirectory(at: modelsDirectory, includingPropertiesForKeys: nil)
            for item in contents {
                try? fileManager.removeItem(at: item)
            }
        }
    }

    /// Resolves an active `.mlmodelc` directory, preferring user-compiled on-device models in
    /// Application Support (`VerifiedModels/`) before falling back to bundled app resources.
    public func resolveCompiledModelURL(resourceName: String) -> URL? {
        let overrideURL = modelsDirectory.appendingPathComponent("\(resourceName).mlmodelc", isDirectory: true)
        if fileManager.fileExists(atPath: overrideURL.path) {
            return overrideURL
        }
        return Bundle.main.url(forResource: resourceName, withExtension: "mlmodelc")
    }

    /// Compiles an uncompiled `.mlmodel` or `.mlpackage` directly on the user's iPhone using
    /// Apple's official `MLModel.compileModel(at:)` API and moves the compiled `.mlmodelc`
    /// from temporary storage into persistent `Application Support/VerifiedModels/`.
    public func compileAndPersistOnDeviceModel(at sourceURL: URL, targetName: String) async throws -> URL {
        let ext = sourceURL.pathExtension.lowercased()
        if ext == "mlmodelc" {
            let destURL = modelsDirectory.appendingPathComponent("\(targetName).mlmodelc", isDirectory: true)
            if fileManager.fileExists(atPath: destURL.path) {
                try fileManager.removeItem(at: destURL)
            }
            try fileManager.copyItem(at: sourceURL, to: destURL)
            return destURL
        }
        guard ext == "mlpackage" || ext == "mlmodel" else {
            throw ModelManagerError.unsupportedFileFormat(ext)
        }

        let tempCompiledURL = try await MLModel.compileModel(at: sourceURL)
        defer {
            try? fileManager.removeItem(at: tempCompiledURL)
        }

        try fileManager.createDirectory(at: modelsDirectory, withIntermediateDirectories: true)
        let permanentURL = modelsDirectory.appendingPathComponent("\(targetName).mlmodelc", isDirectory: true)
        if fileManager.fileExists(atPath: permanentURL.path) {
            try fileManager.removeItem(at: permanentURL)
        }
        try fileManager.moveItem(at: tempCompiledURL, to: permanentURL)
        return permanentURL
    }

    private func loadBundledManifest() {
        if let url = Bundle.main.url(forResource: "model_manifest", withExtension: "json"),
           let data = try? Data(contentsOf: url),
           let decoded = try? JSONDecoder().decode([ModelManifestRecord].self, from: data) {
            lock.lock()
            registry = decoded.filter { $0.licenseApproved }
            lock.unlock()
            return
        }

        // Built-in verified baseline descriptors (Apple Vision / ARKit / Metal NPR)
        lock.lock()
        registry = [
            ModelManifestRecord(
                id: "apple-vision-landmarks-v3",
                name: "Apple Vision Face Landmarks Rev3",
                developer: "Apple Inc. (System Framework)",
                license: "Apple iOS SDK License",
                licenseApproved: true,
                version: "3.0",
                inputShape: "Dynamic CVPixelBuffer (BGRA/420f)",
                outputShape: "76 Normalized 2D Facial Landmarks + Head Pose",
                inputNormalization: "System Managed",
                precision: "Float16 / ANE Managed",
                supportedHardware: "All iOS 16+ arm64 iPhones",
                memoryRequirementMB: 38,
                sha256: "system-framework-signed",
                fileName: "Vision.framework",
                testSummary: "Verified via VisionFaceTracker pipeline",
                isBuiltInProcedural: true
            ),
            ModelManifestRecord(
                id: "metal-npr-stylizer-v1",
                name: "Metal GPU NPR Stylization Shaders",
                developer: "AI Face Effects Studio",
                license: "MIT License",
                licenseApproved: true,
                version: "1.0.0",
                inputShape: "Dynamic BGRA8Unorm MTLTexture",
                outputShape: "Same-Resolution Stylized BGRA8Unorm MTLTexture",
                inputNormalization: "[0.0, 1.0] Linear/sRGB",
                precision: "Float32/Float16 GPU",
                supportedHardware: "All Metal-capable iOS Devices",
                memoryRequirementMB: 12,
                sha256: "compiled-metallib-bundle",
                fileName: "FaceEffectsShaders.metal",
                testSummary: "Zero-copy CVMetalTextureCache pipeline",
                isBuiltInProcedural: true
            )
        ]
        lock.unlock()
    }
}
