import CoreGraphics
import Foundation
import ImageIO
import PDFKit
import Testing

@testable import PortatoKit

@Suite struct PdfTests {
  /// A page of 200 x 100 whose crop box starts at (50, 20). Red is at its bottom left, blue at its top right. A black
  /// annotation covers the green part in the middle.
  private func sample(rotation: Int) throws -> Data {
    let data = NSMutableData()
    var media = CGRect(x: 0, y: 0, width: 300, height: 200)
    let consumer = try #require(CGDataConsumer(data: data))
    let context = try #require(CGContext(consumer: consumer, mediaBox: &media, nil))
    context.beginPDFPage(nil)
    context.setFillColor(red: 1, green: 0, blue: 0, alpha: 1)
    context.fill(CGRect(x: 50, y: 20, width: 40, height: 40))
    context.setFillColor(red: 0, green: 0, blue: 1, alpha: 1)
    context.fill(CGRect(x: 210, y: 80, width: 40, height: 40))
    context.setFillColor(red: 0, green: 1, blue: 0, alpha: 1)
    context.fill(CGRect(x: 130, y: 50, width: 40, height: 40))
    context.endPDFPage()
    context.closePDF()
    let document = try #require(PDFDocument(data: data as Data))
    let page = try #require(document.page(at: 0))
    page.setBounds(CGRect(x: 50, y: 20, width: 200, height: 100), for: .cropBox)
    page.rotation = rotation
    let cover = PDFAnnotation(bounds: CGRect(x: 120, y: 40, width: 60, height: 60), forType: .square, withProperties: nil)
    (cover.color, cover.interiorColor) = (.black, .black)
    page.addAnnotation(cover)
    return try #require(document.dataRepresentation())
  }

  /// The color at a place in the picture, from its top left, as parts of its size.
  private func color(_ jpeg: Data, _ x: Double, _ y: Double) throws -> [Int] {
    let source = try #require(CGImageSourceCreateWithData(jpeg as CFData, nil))
    let image = try #require(CGImageSourceCreateImageAtIndex(source, 0, nil))
    var pixel = [UInt8](repeating: 0, count: 4)
    let size = CGSize(width: image.width, height: image.height)
    let context = try #require(
      CGContext(
        data: &pixel, width: 1, height: 1, bitsPerComponent: 8, bytesPerRow: 4, space: CGColorSpaceCreateDeviceRGB(),
        bitmapInfo: CGImageAlphaInfo.noneSkipLast.rawValue))
    context.draw(
      image, in: CGRect(origin: CGPoint(x: -x * size.width, y: -(1 - y) * size.height), size: size))
    return pixel.prefix(3).map { $0 > 128 ? 1 : 0 }
  }

  @Test func aPageKeepsItsCover() async throws {
    let read = try await PortatoKit.Attachment.fit(try sample(rotation: 0), name: "a.pdf", seesImages: true)
    guard case .inside(.pdf(_, let pages)) = read else { throw CancellationError() }
    #expect(try color(pages[0], 0.5, 0.5) == [0, 0, 0])
    #expect(try color(pages[0], 0.1, 0.8) == [1, 0, 0])
    #expect(try color(pages[0], 0.9, 0.2) == [0, 0, 1])
    #expect(try color(pages[0], 0.1, 0.2) == [1, 1, 1])
  }

  @Test func aTurnedPageIsUpright() async throws {
    let read = try await PortatoKit.Attachment.fit(try sample(rotation: 90), name: "a.pdf", seesImages: true)
    guard case .inside(.pdf(_, let pages)) = read else { throw CancellationError() }
    #expect(try color(pages[0], 0.5, 0.5) == [0, 0, 0])
    #expect(try color(pages[0], 0.2, 0.1) == [1, 0, 0])
    #expect(try color(pages[0], 0.8, 0.9) == [0, 0, 1])
  }
}
