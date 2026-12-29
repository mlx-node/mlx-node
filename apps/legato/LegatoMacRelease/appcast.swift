// Writes the update feed of Legato for Mac, and signs the disk image for it as Sparkle expects.
//
//   UPDATE_KEY=… swift appcast.swift public-key
//   UPDATE_KEY=… swift appcast.swift feed <disk image> <Info.plist of the app in it> <address of the disk image> < notes.md
//
// UPDATE_KEY is a private Ed25519 key: 32 bytes in base64, as the tools of Sparkle keep it.

import CryptoKit
import Foundation

func fail(_ words: String) -> Never {
  FileHandle.standardError.write(Data("appcast: \(words)\n".utf8))
  exit(1)
}

guard
  let seed = ProcessInfo.processInfo.environment["UPDATE_KEY"].flatMap({ Data(base64Encoded: $0) }),
  let key = try? Curve25519.Signing.PrivateKey(rawRepresentation: seed)
else { fail("UPDATE_KEY is not 32 bytes in base64") }

let publicKey = key.publicKey.rawRepresentation.base64EncodedString()
let arguments = Array(CommandLine.arguments.dropFirst())

switch arguments.first {
case "public-key" where arguments.count == 1:
  print(publicKey)

case "feed" where arguments.count == 4:
  let image = try Data(contentsOf: URL(filePath: arguments[1]), options: .mappedIfSafe)
  let info = NSDictionary(contentsOf: URL(filePath: arguments[2])) as? [String: Any] ?? [:]
  guard
    let version = info["CFBundleShortVersionString"] as? String, let build = info["CFBundleVersion"] as? String,
    let system = info["LSMinimumSystemVersion"] as? String
  else { fail("the Info.plist has no version, or no oldest macOS") }
  // An app with another key could get this version and no later one.
  guard info["SUPublicEDKey"] as? String == publicKey else { fail("the app has another update key") }

  let notes = String(decoding: FileHandle.standardInput.readDataToEndOfFile(), as: UTF8.self)
  let date = DateFormatter()
  date.locale = Locale(identifier: "en_US_POSIX")
  date.timeZone = TimeZone(identifier: "UTC")
  date.dateFormat = "EEE, dd MMM yyyy HH:mm:ss Z"

  func element(_ name: String, _ text: String, _ attributes: [String: String] = [:]) -> XMLElement {
    let element = XMLElement(name: name, stringValue: text)
    element.setAttributesWith(attributes)
    return element
  }
  let item = XMLElement(name: "item")
  item.setChildren([
    element("title", version),
    element("pubDate", date.string(from: .now)),
    element("sparkle:version", build),
    element("sparkle:shortVersionString", version),
    element("sparkle:minimumSystemVersion", system),
    element("description", notes, ["sparkle:format": "markdown"]),
    element(
      "enclosure", "",
      [
        "url": arguments[3], "length": "\(image.count)", "type": "application/octet-stream",
        "sparkle:edSignature": try key.signature(for: image).base64EncodedString(),
      ]),
  ])
  let channel = XMLElement(name: "channel")
  channel.setChildren([element("title", "Legato for Mac"), item])
  let rss = XMLElement(name: "rss")
  rss.setAttributesWith(["version": "2.0", "xmlns:sparkle": "http://www.andymatuschak.org/xml-namespaces/sparkle"])
  rss.addChild(channel)
  let document = XMLDocument(rootElement: rss)
  document.version = "1.0"
  document.characterEncoding = "utf-8"
  FileHandle.standardOutput.write(document.xmlData(options: .nodePrettyPrint) + Data("\n".utf8))

default:
  fail("it knows public-key and feed")
}
