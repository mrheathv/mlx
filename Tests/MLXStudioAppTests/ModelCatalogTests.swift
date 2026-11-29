import XCTest
@testable import MLXStudioApp

/// Unverified in this sandbox — see note in HistoryStoreTests.swift. This
/// specifically guards against `Resources/models.json` and the Python
/// registry (`backend/mlxstudio_backend/models.py`) drifting apart, which
/// ARCHITECTURE.md §6 flags as a manual-sync risk.
final class ModelCatalogTests: XCTestCase {
    func testBundledCatalogLoadsAndHasThreeModels() throws {
        let catalog = try ModelCatalog.loadBundled()
        XCTAssertEqual(catalog.models.count, 3)
    }

    func testBundledCatalogIdsMatchPythonRegistry() throws {
        let catalog = try ModelCatalog.loadBundled()
        let ids = Set(catalog.models.map(\.id))
        XCTAssertEqual(ids, ["flux2-klein-4b-4bit", "flux2-klein-9b-4bit", "z-image-turbo-4bit"])
    }

    func testExactlyOneModelPerTier() throws {
        let catalog = try ModelCatalog.loadBundled()
        let tiers = catalog.models.map(\.tier)
        XCTAssertEqual(Set(tiers).count, 3, "expected one fast / one quality / one alternate model")
    }

    func testOnlyKleinModelsEditPhotos() throws {
        let catalog = try ModelCatalog.loadBundled()
        let editors = Set(catalog.models.filter(\.supportsEditing).map(\.id))
        XCTAssertEqual(editors, ["flux2-klein-4b-4bit", "flux2-klein-9b-4bit"])
    }

    func testDistilledModelsHideGuidanceAndNegativePrompt() throws {
        let catalog = try ModelCatalog.loadBundled()
        for model in catalog.models {
            XCTAssertFalse(model.supportsGuidanceScale, model.id)
            XCTAssertFalse(model.supportsNegativePrompt, model.id)
        }
    }
}
