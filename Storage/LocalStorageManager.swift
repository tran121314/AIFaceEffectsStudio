import Foundation
import UIKit

/// Manages local sandboxed storage for custom character masks, presets, and temporary exports.
public final class LocalStorageManager: @unchecked Sendable {
    public static let shared = LocalStorageManager()

    private let fileManager = FileManager.default
    private let rootDirectory: URL
    private let customMasksDirectory: URL
    private let tempExportDirectory: URL
    private let metadataURL: URL

    public init(baseURL: URL? = nil) {
        let docs = baseURL ?? fileManager.urls(for: .documentDirectory, in: .userDomainMask).first!
        self.rootDirectory = docs.appendingPathComponent("AIFaceEffectsStudio", isDirectory: true)
        self.customMasksDirectory = rootDirectory.appendingPathComponent("CustomCharacterMasks", isDirectory: true)
        self.tempExportDirectory = fileManager.temporaryDirectory.appendingPathComponent("StudioExports", isDirectory: true)
        self.metadataURL = rootDirectory.appendingPathComponent("custom_masks_index.json")

        ensureDirectories()
    }

    private func ensureDirectories() {
        try? fileManager.createDirectory(at: rootDirectory, withIntermediateDirectories: true)
        try? fileManager.createDirectory(at: customMasksDirectory, withIntermediateDirectories: true)
        try? fileManager.createDirectory(at: tempExportDirectory, withIntermediateDirectories: true)
    }

    public func saveCustomMaskImage(_ image: UIImage, fileName: String) throws {
        ensureDirectories()
        guard let data = image.pngData() else {
            throw NSError(domain: "LocalStorageManager", code: -1, userInfo: [
                NSLocalizedDescriptionKey: "Unable to encode PNG data for mask."
            ])
        }
        let target = customMasksDirectory.appendingPathComponent(fileName)
        try data.write(to: target, options: .atomic)
    }

    public func loadCustomMaskImage(fileName: String) -> UIImage? {
        let target = customMasksDirectory.appendingPathComponent(fileName)
        guard let data = try? Data(contentsOf: target) else { return nil }
        return UIImage(data: data)
    }

    public func saveCustomMasksIndex(_ masks: [CustomCharacterMask]) throws {
        ensureDirectories()
        let data = try JSONEncoder().encode(masks)
        try data.write(to: metadataURL, options: .atomic)
    }

    public func loadCustomMasksIndex() -> [CustomCharacterMask] {
        guard let data = try? Data(contentsOf: metadataURL),
              let masks = try? JSONDecoder().decode([CustomCharacterMask].self, from: data) else {
            return []
        }
        return masks
    }

    public func makeTemporaryExportURL(extension ext: String) -> URL {
        ensureDirectories()
        return tempExportDirectory.appendingPathComponent("studio_export_\(UUID().uuidString).\(ext)")
    }

    public func cleanupTemporaryExports() {
        guard let items = try? fileManager.contentsOfDirectory(at: tempExportDirectory, includingPropertiesForKeys: nil) else { return }
        for url in items {
            try? fileManager.removeItem(at: url)
        }
    }

    public func totalStorageBytes() -> Int64 {
        directorySize(at: rootDirectory) + directorySize(at: tempExportDirectory)
    }

    public func deleteAllLocalData() throws {
        cleanupTemporaryExports()
        if fileManager.fileExists(atPath: rootDirectory.path) {
            try fileManager.removeItem(at: rootDirectory)
        }
        ensureDirectories()
    }

    private func directorySize(at url: URL) -> Int64 {
        guard let enumerator = fileManager.enumerator(at: url, includingPropertiesForKeys: [.fileSizeKey]) else {
            return 0
        }
        var total: Int64 = 0
        for case let fileURL as URL in enumerator {
            let size = (try? fileURL.resourceValues(forKeys: [.fileSizeKey]).fileSize) ?? 0
            total += Int64(size)
        }
        return total
    }
}
