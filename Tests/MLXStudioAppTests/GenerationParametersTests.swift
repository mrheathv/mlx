import XCTest
@testable import MLXStudioApp

/// Unverified in this sandbox — see note in HistoryStoreTests.swift.
final class GenerationParametersTests: XCTestCase {
    func testRerolledChangesSeedWhenUnlocked() {
        let params = GenerationParameters(
            steps: 4, guidanceScale: 1.0, width: 1024, height: 1024,
            batchSize: 1, seed: 1, seedLocked: false
        )
        let rerolled = params.rerolled()
        // Astronomically unlikely to collide; this isn't testing
        // randomness quality, just that a reroll happens when unlocked.
        XCTAssertNotEqual(params.seed, rerolled.seed)
    }

    func testRerolledKeepsSeedWhenLocked() {
        let params = GenerationParameters(
            steps: 4, guidanceScale: 1.0, width: 1024, height: 1024,
            batchSize: 1, seed: 12345, seedLocked: true
        )
        let rerolled = params.rerolled()
        XCTAssertEqual(rerolled.seed, 12345)
    }

    func testDefaultsForModelUsesModelDescriptorDefaults() {
        let model = ModelDescriptor(
            id: "flux2-klein-4b-4bit", displayName: "FLUX.2 [klein] 4B", tier: .fast,
            engine: .mflux, family: "flux2_klein", hfRepo: "x/y",
            approxDownloadGB: 4.8, approxRuntimeRAMGB: 8, supportsGuidanceScale: false,
            supportsNegativePrompt: false,
            defaultSteps: 4, maxRecommendedSteps: 8, defaultGuidance: 1.0,
            defaultWidth: 1024, defaultHeight: 1024
        )
        let params = GenerationParameters.defaults(for: model)
        XCTAssertEqual(params.steps, 4)
        XCTAssertEqual(params.guidanceScale, 1.0)
        XCTAssertEqual(params.width, 1024)
        XCTAssertEqual(params.height, 1024)
        XCTAssertEqual(params.batchSize, 1)
        XCTAssertFalse(params.seedLocked)
    }

    func testEverySizeIsAMultipleOf16() {
        for preset in AspectRatioPreset.allCases {
            for size in SizePreset.allCases {
                let dims = preset.dimensions(size)
                XCTAssertEqual(dims.width % 16, 0, "\(preset) \(size) width not aligned")
                XCTAssertEqual(dims.height % 16, 0, "\(preset) \(size) height not aligned")
            }
        }
    }

    func testStandardKeepsThePreviousDimensions() {
        // History entries saved before sizes existed must still map to a preset.
        XCTAssertTrue(AspectRatioPreset.square.dimensions(.standard) == (1024, 1024))
        XCTAssertTrue(AspectRatioPreset.portrait.dimensions(.standard) == (896, 1152))
        XCTAssertTrue(AspectRatioPreset.landscape.dimensions(.standard) == (1152, 896))
        XCTAssertTrue(AspectRatioPreset.widescreen.dimensions(.standard) == (1280, 720))
    }

    func testDraftAndLargeDimensions() {
        XCTAssertTrue(AspectRatioPreset.square.dimensions(.draft) == (768, 768))
        XCTAssertTrue(AspectRatioPreset.widescreen.dimensions(.draft) == (960, 544))
        XCTAssertTrue(AspectRatioPreset.square.dimensions(.large) == (1536, 1536))
        XCTAssertTrue(AspectRatioPreset.portrait.dimensions(.large) == (1344, 1728))
        XCTAssertTrue(AspectRatioPreset.widescreen.dimensions(.large) == (1920, 1088))
    }

    func testDimensionsMapBackToExactlyOnePreset() {
        for preset in AspectRatioPreset.allCases {
            for size in SizePreset.allCases {
                let dims = preset.dimensions(size)
                let match = AspectRatioPreset.preset(width: dims.width, height: dims.height)
                XCTAssertEqual(match?.0, preset)
                XCTAssertEqual(match?.1, size)
            }
        }
        XCTAssertNil(AspectRatioPreset.preset(width: 1000, height: 1000))
    }

    func testMemoryEstimateGrowsOnlyAboveOneMegapixel() {
        let model = ModelDescriptor(
            id: "m", displayName: "m", tier: .fast, engine: .mflux, family: "flux2_klein", hfRepo: "x/y",
            approxDownloadGB: 4.8, approxRuntimeRAMGB: 8, supportsGuidanceScale: false,
            supportsNegativePrompt: false, defaultSteps: 4, maxRecommendedSteps: 8, defaultGuidance: 1.0,
            defaultWidth: 1024, defaultHeight: 1024
        )
        XCTAssertEqual(MemoryGuard.estimatedRuntimeGB(model: model, width: 768, height: 768), 8)
        let large = MemoryGuard.estimatedRuntimeGB(model: model, width: 1536, height: 1536)
        XCTAssertEqual(large, 8 + (1536.0 * 1536 / 1_000_000 - 1) * MemoryGuard.gbPerExtraMegapixel, accuracy: 0.001)
        XCTAssertGreaterThan(large, 9.4)
    }
}
