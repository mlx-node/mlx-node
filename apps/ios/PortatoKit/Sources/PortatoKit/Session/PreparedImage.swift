import CoreGraphics
import Foundation
import ImageIO
import UniformTypeIdentifiers

/// A picture that fits the host's limits (`packages/dashboard/src/chat/attachment-rule.ts`).
public struct PreparedImage: Sendable, Equatable, Identifiable {
  /// Pictures one message holds at most.
  public static let maxPerMessage = 4
  static let maxBytes = 1_000_000
  static let maxSide = 2_000.0
  static let maxPixels = 2_400_000.0

  public let id = UUID()
  public let jpeg: Data

  public enum Problem: Error, Sendable { case unreadable, tooSmall, tooLarge }

  /// Decodes any picture the system can read, makes it smaller when needed, and stores it as JPEG without metadata.
  @concurrent
  public static func prepare(_ data: Data) async throws(Problem) -> PreparedImage {
    guard let source = CGImageSourceCreateWithData(data as CFData, nil),
      let properties = CGImageSourceCopyPropertiesAtIndex(source, 0, nil) as? [CFString: Any],
      let width = (properties[kCGImagePropertyPixelWidth] as? NSNumber)?.doubleValue,
      let height = (properties[kCGImagePropertyPixelHeight] as? NSNumber)?.doubleValue
    else { throw .unreadable }
    guard min(width, height) >= 8, width * height >= 512 else { throw .tooSmall }
    var scale = min(1, maxSide / max(width, height), (maxPixels / (width * height)).squareRoot())
    for _ in 0..<4 {
      let options: [CFString: Any] = [
        kCGImageSourceCreateThumbnailFromImageAlways: true,
        kCGImageSourceCreateThumbnailWithTransform: true,
        kCGImageSourceThumbnailMaxPixelSize: Int(max(width, height) * scale),
      ]
      guard let image = CGImageSourceCreateThumbnailAtIndex(source, 0, options as CFDictionary) else {
        throw .unreadable
      }
      for quality in [0.85, 0.7, 0.5] {
        if let jpeg = encode(image, quality: quality), jpeg.count <= maxBytes { return PreparedImage(jpeg: jpeg) }
      }
      scale *= 0.7
    }
    throw .tooLarge
  }

  private static func encode(_ image: CGImage, quality: Double) -> Data? {
    let data = NSMutableData()
    guard
      let target = CGImageDestinationCreateWithData(data, UTType.jpeg.identifier as CFString, 1, nil)
    else { return nil }
    CGImageDestinationAddImage(target, image, [kCGImageDestinationLossyCompressionQuality: quality] as CFDictionary)
    return CGImageDestinationFinalize(target) ? data as Data : nil
  }

  var json: JSON { ["kind": "image", "mediaType": "image/jpeg", "data": .string(jpeg.base64EncodedString())] }
}
