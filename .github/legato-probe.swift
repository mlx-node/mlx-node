import AppKit
import CoreML
import Metal
import Vision
import VisionKit

func picture(_ text: String, size: CGFloat) -> CGImage {
  let words = NSAttributedString(string: text, attributes: [.font: NSFont.systemFont(ofSize: size)])
  let context = CGContext(
    data: nil, width: 1200, height: 240, bitsPerComponent: 8, bytesPerRow: 0,
    space: CGColorSpace(name: CGColorSpace.sRGB)!, bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue)!
  context.setFillColor(.white)
  context.fill(CGRect(x: 0, y: 0, width: 1200, height: 240))
  NSGraphicsContext.current = NSGraphicsContext(cgContext: context, flipped: false)
  words.draw(with: CGRect(x: 20, y: 20, width: 1160, height: 200), options: .usesLineFragmentOrigin)
  return context.makeImage()!
}

func vision(_ image: CGImage, _ level: VNRequestTextRecognitionLevel) -> String {
  let request = VNRecognizeTextRequest()
  request.recognitionLevel = level
  do {
    try VNImageRequestHandler(cgImage: image).perform([request])
    return (request.results ?? []).compactMap { $0.topCandidates(1).first?.string }.joined(separator: " | ")
  } catch { return "error: \(error)" }
}

var virtual: Int32 = -1
var length = MemoryLayout<Int32>.size
sysctlbyname("kern.hv_vmm_present", &virtual, &length, nil, 0)
print("system:", ProcessInfo.processInfo.operatingSystemVersionString, "virtual:", virtual)
print("compute:", MLComputeDevice.allComputeDevices, "metal:", MTLCreateSystemDefaultDevice()?.name ?? "none")
print("analyzer supported:", ImageAnalyzer.isSupported)
for size in [20.0, 44.0] {
  let image = picture("The ferry leaves at nine", size: size)
  do {
    let result = try await ImageAnalyzer().analyze(image, orientation: .up, configuration: .init([.text]))
    print("size \(size) analyzer:", [result.transcript], "has text:", result.hasResults(for: .text))
  } catch { print("size \(size) analyzer error:", error) }
  print("size \(size) vision fast:", [vision(image, .fast)])
  print("size \(size) vision accurate:", [vision(image, .accurate)])
}
