// The app icons and the sign of the menu bar. All have the mark of `Shared/LegatoMark.swift`.
//
//   swift scripts/make-icon.swift Legato/Assets.xcassets/AppIcon.appiconset/AppIcon.png    for the iPhone
//   swift scripts/make-icon.swift mac LegatoMac/Assets.xcassets                            for the Mac and its menu bar
import AppKit
import SwiftUI

let ground = CGColor(red: 0.078, green: 0.078, blue: 0.078, alpha: 1)
let ink = CGColor(red: 0.95, green: 0.95, blue: 0.95, alpha: 1)

/// Draws the mark in its box of 24 by 24 units, with `side` for the box. The context has its origin at the top left.
func drawMark(_ c: CGContext, at origin: CGPoint, side: Double, color: CGColor) {
  c.saveGState()
  c.translateBy(x: origin.x, y: origin.y)
  c.scaleBy(x: side / 24, y: side / 24)
  c.setStrokeColor(color)
  c.setFillColor(color)
  c.setLineWidth(1.1)
  c.setLineCap(.round)
  c.setLineJoin(.round)
  c.move(to: CGPoint(x: 2.6, y: 12.6))
  c.addQuadCurve(to: CGPoint(x: 21.4, y: 12.6), control: CGPoint(x: 12, y: 25.4))
  c.addQuadCurve(to: CGPoint(x: 2.6, y: 12.6), control: CGPoint(x: 12, y: 20.2))
  c.closePath()
  c.drawPath(using: .fillStroke)
  for x in [7.0, 17.0] { c.fillEllipse(in: CGRect(x: x - 2.5, y: 4.6, width: 5, height: 5)) }
  c.restoreGState()
}

func png(_ image: CGImage) -> Data { NSBitmapImageRep(cgImage: image).representation(using: .png, properties: [:])! }

func iPhoneIcon(to file: String) throws {
  let side = 1024.0
  let rep = NSBitmapImageRep(
    bitmapDataPlanes: nil, pixelsWide: 1024, pixelsHigh: 1024, bitsPerSample: 8, samplesPerPixel: 4, hasAlpha: true,
    isPlanar: false, colorSpaceName: .deviceRGB, bytesPerRow: 0, bitsPerPixel: 0)!
  let c = NSGraphicsContext(bitmapImageRep: rep)!.cgContext
  c.setFillColor(ground)
  c.fill(CGRect(x: 0, y: 0, width: side, height: side))
  c.translateBy(x: 0, y: side)
  c.scaleBy(x: 1, y: -1)
  drawMark(c, at: CGPoint(x: (side - 620) / 2, y: (side - 620) / 2 + 8), side: 620, color: ink)
  // The App Store takes no icon with an alpha channel.
  let out = CGContext(
    data: nil, width: 1024, height: 1024, bitsPerComponent: 8, bytesPerRow: 0,
    space: CGColorSpace(name: CGColorSpace.sRGB)!, bitmapInfo: CGImageAlphaInfo.noneSkipLast.rawValue)!
  out.draw(rep.cgImage!, in: CGRect(x: 0, y: 0, width: side, height: side))
  try png(out.makeImage()!).write(to: URL(fileURLWithPath: file))
}

/// A plate of 824 in 1024 with the corners of the Mac icons. macOS puts an icon with another shape on a gray plate.
func macIcon(pixels: Int) -> CGImage {
  let c = CGContext(
    data: nil, width: pixels, height: pixels, bitsPerComponent: 8, bytesPerRow: 0,
    space: CGColorSpace(name: CGColorSpace.sRGB)!, bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue)!
  let scale = Double(pixels) / 1024
  c.translateBy(x: 0, y: Double(pixels))
  c.scaleBy(x: scale, y: -scale)
  let plate = CGRect(x: 100, y: 100, width: 824, height: 824)
  let shape = RoundedRectangle(cornerRadius: 185.4, style: .continuous).path(in: plate).cgPath
  c.saveGState()
  // A shadow does not follow the scale of the context.
  c.setShadow(
    offset: CGSize(width: 0, height: -12 * scale), blur: 28 * scale, color: CGColor(gray: 0, alpha: 0.4))
  c.setFillColor(ground)
  c.addPath(shape)
  c.fillPath()
  c.restoreGState()
  let side = 824.0 * 620 / 1024
  drawMark(c, at: CGPoint(x: 512 - side / 2, y: 512 - side / 2 + 6), side: side, color: ink)
  return c.makeImage()!
}

func macIcons(in assets: String) throws {
  let folder = URL(fileURLWithPath: assets)
  for pixels in [16, 32, 64, 128, 256, 512, 1024] {
    try png(macIcon(pixels: pixels)).write(to: folder.appending(path: "AppIcon.appiconset/AppIcon-\(pixels).png"))
  }
  // The menu bar takes the shape and gives it its own color.
  var box = CGRect(x: 0, y: 0, width: 18, height: 18)
  let c = CGContext(folder.appending(path: "MenuMark.imageset/MenuMark.pdf") as CFURL, mediaBox: &box, nil)!
  c.beginPDFPage(nil)
  c.translateBy(x: 0, y: 18)
  c.scaleBy(x: 1, y: -1)
  drawMark(c, at: .zero, side: 18, color: CGColor(gray: 0, alpha: 1))
  c.endPDFPage()
  c.closePDF()
}

let arguments = CommandLine.arguments
if arguments.count == 3, arguments[1] == "mac" {
  try macIcons(in: arguments[2])
} else if arguments.count == 2 {
  try iPhoneIcon(to: arguments[1])
} else {
  print("make-icon.swift <file.png> | mac <Assets.xcassets>")
  exit(64)
}
