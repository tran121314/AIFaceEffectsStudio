import Foundation

/// Orchestrates retention, post-export temporary file cleanup, and full user data erasure.
public final class DataLifecycleManager: @unchecked Sendable {
    private let storage: LocalStorageManager
    private let modelManager: ModelManager

    public init(
        storage: LocalStorageManager = .shared,
        modelManager: ModelManager = .shared
    ) {
        self.storage = storage
        self.modelManager = modelManager
    }

    public func performPostExportCleanup() {
        storage.cleanupTemporaryExports()
    }

    public func wipeAllUserData() throws {
        try storage.deleteAllLocalData()
        try modelManager.clearModelCache()
    }
}
