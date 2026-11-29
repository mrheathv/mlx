import Foundation
import ImageIO
import UniformTypeIdentifiers

/// Turns a photo the user picked into a PNG the backend can read.
///
/// mflux opens images with Pillow, which can't read HEIC (the iPhone's
/// default photo format) without an extra plugin. Decoding with ImageIO
/// handles every format macOS can open, applies the EXIF orientation so
/// the pixels are upright, and caps the size: mflux downscales references
/// to about a megapixel anyway, so keeping a 48 MP original would only cost
/// disk space in the edit history.
enum SourceImageImporter {
    enum ImportError: LocalizedError {
        case unreadable(URL)
        case writeFailed(URL)

        var errorDescription: String? {
            switch self {
            case let .unreadable(url):
                return "\(url.lastPathComponent) couldn't be opened as an image."
            case let .writeFailed(url):
                return "Couldn't save a copy of the photo to \(url.deletingLastPathComponent().path)."
            }
        }
    }

    /// Longest edge kept, in pixels.
    static let maxPixelSize = 2048

    /// Returns the pixel size of the PNG written to `destination`.
    static func importImage(at source: URL, to destination: URL) throws -> (width: Int, height: Int) {
        guard let imageSource = CGImageSourceCreateWithURL(source as CFURL, nil) else {
            throw ImportError.unreadable(source)
        }
        // A "thumbnail" at up to maxPixelSize is the documented ImageIO way
        // to get a downscaled, orientation-corrected image in one step; it
        // never upscales smaller photos.
        let options: [CFString: Any] = [
            kCGImageSourceCreateThumbnailFromImageAlways: true,
            kCGImageSourceCreateThumbnailWithTransform: true,
            kCGImageSourceThumbnailMaxPixelSize: maxPixelSize,
        ]
        guard let image = CGImageSourceCreateThumbnailAtIndex(imageSource, 0, options as CFDictionary) else {
            throw ImportError.unreadable(source)
        }
        guard let output = CGImageDestinationCreateWithURL(
            destination as CFURL, UTType.png.identifier as CFString, 1, nil
        ) else {
            throw ImportError.writeFailed(destination)
        }
        CGImageDestinationAddImage(output, image, nil)
        guard CGImageDestinationFinalize(output) else {
            throw ImportError.writeFailed(destination)
        }
        return (image.width, image.height)
    }
}
