import AppKit
import CoreML
import Vision
import VisionKit

func picture(_ text: String) -> CGImage {
  let words = NSAttributedString(string: text, attributes: [.font: NSFont.systemFont(ofSize: 44)])
  let context = CGContext(
    data: nil, width: 1200, height: 240, bitsPerComponent: 8, bytesPerRow: 0,
    space: CGColorSpace(name: CGColorSpace.sRGB)!, bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue)!
  context.setFillColor(.white)
  context.fill(CGRect(x: 0, y: 0, width: 1200, height: 240))
  NSGraphicsContext.current = NSGraphicsContext(cgContext: context, flipped: false)
  words.draw(with: CGRect(x: 20, y: 20, width: 1160, height: 200), options: .usesLineFragmentOrigin)
  return context.makeImage()!
}

func accurate(_ name: String, _ change: (VNRecognizeTextRequest) throws -> Void) {
  let request = VNRecognizeTextRequest()
  request.recognitionLevel = .accurate
  do {
    try change(request)
    try VNImageRequestHandler(cgImage: image).perform([request])
    print("\(name):", (request.results ?? []).compactMap { $0.topCandidates(1).first?.string })
  } catch { print("\(name) error:", String(reflecting: error)) }
}

let image = picture("The ferry leaves at nine")
print("system:", ProcessInfo.processInfo.operatingSystemVersionString)
do {
  let stages = try VNRecognizeTextRequest().supportedComputeStageDevices
  for (stage, devices) in stages {
    print("stage \(stage.rawValue):", devices)
    for device in devices {
      accurate("accurate, \(stage.rawValue) on \(device)") { $0.setComputeDevice(device, for: stage) }
    }
  }
} catch { print("stages error:", String(reflecting: error)) }
for revision in VNRecognizeTextRequest.supportedRevisions {
  accurate("accurate, revision \(revision)") { $0.revision = revision }
}
do {
  let found = try await RecognizeTextRequest().perform(on: image)
  print("new request:", found.compactMap { $0.topCandidates(1).first?.string })
} catch { print("new request error:", String(reflecting: error)) }
do {
  let result = try await ImageAnalyzer().analyze(image, orientation: .up, configuration: .init([.text]))
  print("analyzer:", [result.transcript])
} catch { print("analyzer error:", String(reflecting: error)) }
