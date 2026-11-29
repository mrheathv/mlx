import Foundation

/// User-tunable generation settings, independent of which model they're
/// applied to (defaults for a given model come from `ModelDescriptor`).
struct GenerationParameters: Codable, Hashable {
    var steps: Int
    var guidanceScale: Double
    var width: Int
    var height: Int
    var batchSize: Int
    var seed: UInt32
    var seedLocked: Bool

    static func defaults(for model: ModelDescriptor) -> GenerationParameters {
        GenerationParameters(
            steps: model.defaultSteps,
            guidanceScale: model.defaultGuidance,
            width: model.defaultWidth,
            height: model.defaultHeight,
            batchSize: 1,
            seed: UInt32.random(in: 0...UInt32.max),
            seedLocked: false
        )
    }

    /// Returns a copy with a freshly randomized seed, unless the seed is locked.
    func rerolled() -> GenerationParameters {
        guard !seedLocked else { return self }
        var copy = self
        copy.seed = UInt32.random(in: 0...UInt32.max)
        return copy
    }
}

enum AspectRatioPreset: String, CaseIterable, Identifiable {
    case square = "1:1"
    case portrait = "3:4"
    case landscape = "4:3"
    case photoPortrait = "2:3"
    case photoLandscape = "3:2"
    case tall = "9:16"
    case widescreen = "16:9"

    var id: String { rawValue }

    /// The shape closest to a photo's aspect ratio, compared on a log scale
    /// so that e.g. 2:1 and 1:2 are equally far from square. Used to give an
    /// edited image the shape of the photo it came from.
    static func nearest(width: Int, height: Int) -> AspectRatioPreset {
        let target = log(Double(width) / Double(height))
        return allCases.min { a, b in
            let da = a.dimensions(), db = b.dimensions()
            return abs(log(Double(da.width) / Double(da.height)) - target)
                < abs(log(Double(db.width) / Double(db.height)) - target)
        } ?? .square
    }

    /// (width, height) for this shape at `size`. Standard is ~1 megapixel,
    /// the resolution these models are tuned for; other sizes scale both
    /// edges and round to a multiple of 16, which the models' latent
    /// packing requires.
    func dimensions(_ size: SizePreset = .standard) -> (width: Int, height: Int) {
        let standard: (width: Int, height: Int)
        switch self {
        case .square: standard = (1024, 1024)
        case .portrait: standard = (896, 1152)
        case .landscape: standard = (1152, 896)
        case .photoPortrait: standard = (832, 1248)
        case .photoLandscape: standard = (1248, 832)
        case .tall: standard = (720, 1280)
        case .widescreen: standard = (1280, 720)
        }
        func scaled(_ edge: Int) -> Int {
            Int((Double(edge) * size.scale / 16).rounded()) * 16
        }
        return (scaled(standard.width), scaled(standard.height))
    }

    /// The (shape, size) pair that produces exactly these dimensions, if any.
    /// History entries from before sizes existed are all Standard, so they
    /// still match.
    static func preset(width: Int, height: Int) -> (AspectRatioPreset, SizePreset)? {
        for aspect in allCases {
            for size in SizePreset.allCases {
                let dims = aspect.dimensions(size)
                if dims.width == width && dims.height == height {
                    return (aspect, size)
                }
            }
        }
        return nil
    }
}

enum SizePreset: String, CaseIterable, Identifiable {
    case draft = "Draft"
    case standard = "Standard"
    case large = "Large"

    var id: String { rawValue }

    /// Edge-length multiplier relative to Standard. Pixel count, and so
    /// roughly generation time, scales with its square: Draft ~0.56×,
    /// Large ~2.25× (more in practice, since attention cost grows faster
    /// than pixel count).
    var scale: Double {
        switch self {
        case .draft: return 0.75
        case .standard: return 1.0
        case .large: return 1.5
        }
    }
}
