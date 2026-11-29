import CoreGraphics
import ImageIO
import UniformTypeIdentifiers
import XCTest
@testable import MLXStudioApp

/// NOTE: written against documented Foundation/XCTest APIs but not run —
/// this sandbox has no Swift toolchain (see ARCHITECTURE.md §6). Run with
/// `swift test` on macOS before relying on this passing.
final class HistoryStoreTests: XCTestCase {
    private var tempRoot: URL!
    private var store: HistoryStore!

    override func setUpWithError() throws {
        tempRoot = FileManager.default.temporaryDirectory
            .appendingPathComponent("mlxstudio-tests-\(UUID().uuidString)", isDirectory: true)
        store = try HistoryStore(rootDirectory: tempRoot)
    }

    override func tearDownWithError() throws {
        try? FileManager.default.removeItem(at: tempRoot)
    }

    private func makeSourceImage(named name: String = "\(UUID().uuidString).png") throws -> URL {
        let url = FileManager.default.temporaryDirectory.appendingPathComponent(name)
        try Data("fake-png".utf8).write(to: url)
        return url
    }

    private func makeEntry(imageFilename: String) -> HistoryEntry {
        HistoryEntry(
            id: UUID(),
            batchId: UUID(),
            createdAt: Date(),
            modelId: "flux2-klein-4b-4bit",
            modelDisplayName: "FLUX.2 [klein] 4B — Fast",
            prompt: "a cat wearing sunglasses",
            negativePrompt: "",
            parameters: GenerationParameters(
                steps: 4, guidanceScale: 1.0, width: 1024, height: 1024,
                batchSize: 1, seed: 42, seedLocked: true
            ),
            seedUsed: 42,
            imageFilename: imageFilename,
            generationSeconds: 3.2
        )
    }

    func testRecordMovesImageAndPersistsMetadata() throws {
        let source = try makeSourceImage()
        let entry = makeEntry(imageFilename: source.lastPathComponent)

        let saved = try store.record(entry, sourceImageURL: source)

        XCTAssertFalse(FileManager.default.fileExists(atPath: source.path), "source should be moved, not copied")
        XCTAssertTrue(FileManager.default.fileExists(atPath: store.imageURL(for: saved).path))
        XCTAssertEqual(store.all().count, 1)
        XCTAssertEqual(store.all().first?.prompt, "a cat wearing sunglasses")
    }

    func testAllReturnsNewestFirst() throws {
        let older = makeEntry(imageFilename: "older.png")
        let newer = makeEntry(imageFilename: "newer.png")
        var olderEntry = older
        olderEntry.createdAt = Date().addingTimeInterval(-3600)
        var newerEntry = newer
        newerEntry.createdAt = Date()

        _ = try store.record(olderEntry, sourceImageURL: makeSourceImage(named: "older.png"))
        _ = try store.record(newerEntry, sourceImageURL: makeSourceImage(named: "newer.png"))

        let all = store.all()
        XCTAssertEqual(all.count, 2)
        XCTAssertEqual(all.first?.imageFilename, "newer.png")
    }

    func testDeleteRemovesImageAndIndexEntry() throws {
        let source = try makeSourceImage()
        let entry = makeEntry(imageFilename: source.lastPathComponent)
        let saved = try store.record(entry, sourceImageURL: source)

        try store.delete(id: saved.id)

        XCTAssertTrue(store.all().isEmpty)
        XCTAssertFalse(FileManager.default.fileExists(atPath: store.imageURL(for: saved).path))
    }

    func testIndexSurvivesReload() throws {
        let source = try makeSourceImage()
        let entry = makeEntry(imageFilename: source.lastPathComponent)
        _ = try store.record(entry, sourceImageURL: source)

        let reloaded = try HistoryStore(rootDirectory: tempRoot)
        XCTAssertEqual(reloaded.all().count, 1)
        XCTAssertEqual(reloaded.all().first?.modelId, "flux2-klein-4b-4bit")
    }

    func testAsReusableRequestLocksSeedToTheOneActuallyUsed() throws {
        var entry = makeEntry(imageFilename: "x.png")
        entry.parameters.seed = 1
        entry.parameters.seedLocked = false
        entry.seedUsed = 999 // distinct from parameters.seed, as a batch member would have

        let request = entry.asReusableRequest()

        XCTAssertEqual(request.parameters.seed, 999)
        XCTAssertTrue(request.parameters.seedLocked)
        XCTAssertEqual(request.modelId, entry.modelId)
        XCTAssertEqual(request.prompt, entry.prompt)
    }

    // MARK: - Photos for editing

    /// Writes a real JPEG (the importer decodes it, so a fake won't do).
    private func makeJPEG(width: Int, height: Int) throws -> URL {
        let url = FileManager.default.temporaryDirectory.appendingPathComponent("\(UUID().uuidString).jpg")
        let context = try XCTUnwrap(CGContext(
            data: nil, width: width, height: height, bitsPerComponent: 8, bytesPerRow: 0,
            space: CGColorSpaceCreateDeviceRGB(), bitmapInfo: CGImageAlphaInfo.noneSkipLast.rawValue
        ))
        context.setFillColor(CGColor(red: 0.2, green: 0.5, blue: 0.8, alpha: 1))
        context.fill(CGRect(x: 0, y: 0, width: width, height: height))
        let image = try XCTUnwrap(context.makeImage())
        let destination = try XCTUnwrap(CGImageDestinationCreateWithURL(url as CFURL, UTType.jpeg.identifier as CFString, 1, nil))
        CGImageDestinationAddImage(destination, image, nil)
        XCTAssertTrue(CGImageDestinationFinalize(destination))
        return url
    }

    func testImportSourceImageWritesAPNGCopyAndCapsItsSize() throws {
        let jpeg = try makeJPEG(width: 4000, height: 3000)
        defer { try? FileManager.default.removeItem(at: jpeg) }

        let imported = try store.importSourceImage(from: jpeg)

        XCTAssertEqual(imported.url.deletingLastPathComponent().standardizedFileURL, store.sourcesDirectory.standardizedFileURL)
        XCTAssertEqual(imported.url.pathExtension, "png")
        XCTAssertEqual(max(imported.width, imported.height), SourceImageImporter.maxPixelSize)
        XCTAssertEqual(imported.width, 2048)
        XCTAssertEqual(imported.height, 1536)
        XCTAssertTrue(FileManager.default.fileExists(atPath: jpeg.path), "the original is copied, not moved")
    }

    func testImportRejectsFilesThatAreNotImages() throws {
        let notAnImage = try makeSourceImage(named: "\(UUID().uuidString).txt")
        XCTAssertThrowsError(try store.importSourceImage(from: notAnImage))
    }

    func testSourcePhotoIsKeptUntilTheLastEditUsingItIsDeleted() throws {
        let photo = try store.importSourceImage(from: try makeJPEG(width: 64, height: 48)).url
        var first = makeEntry(imageFilename: "a.png")
        first.sourceImageFilename = photo.lastPathComponent
        var second = makeEntry(imageFilename: "b.png")
        second.sourceImageFilename = photo.lastPathComponent
        let savedFirst = try store.record(first, sourceImageURL: makeSourceImage(named: "a.png"))
        let savedSecond = try store.record(second, sourceImageURL: makeSourceImage(named: "b.png"))

        XCTAssertEqual(store.sourceImageURL(for: savedFirst), photo)

        try store.delete(id: savedFirst.id)
        XCTAssertTrue(FileManager.default.fileExists(atPath: photo.path), "still used by the second edit")

        try store.delete(id: savedSecond.id)
        XCTAssertFalse(FileManager.default.fileExists(atPath: photo.path))
    }

    func testDiscardingAnUnusedImportDeletesIt() throws {
        let photo = try store.importSourceImage(from: try makeJPEG(width: 64, height: 48)).url
        store.discardSourceIfUnreferenced(photo)
        XCTAssertFalse(FileManager.default.fileExists(atPath: photo.path))
    }

    func testEntriesSavedBeforeEditingExistedStillDecode() throws {
        // history.json written by earlier versions has no sourceImageFilename key.
        let entry = makeEntry(imageFilename: "old.png")
        var json = try XCTUnwrap(JSONSerialization.jsonObject(with: JSONEncoder.mlxStudio.encode(entry)) as? [String: Any])
        json.removeValue(forKey: "sourceImageFilename")
        let decoded = try JSONDecoder.mlxStudio.decode(HistoryEntry.self, from: JSONSerialization.data(withJSONObject: json))
        XCTAssertNil(decoded.sourceImageFilename)
    }
}
