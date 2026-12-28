// swift-tools-version: 6.2
import PackageDescription

let package = Package(
  name: "LegatoKit",
  platforms: [.iOS(.v26), .macOS(.v26)],
  products: [
    .library(name: "LegatoKit", targets: ["LegatoKit"]),
    .library(name: "LegatoKeys", targets: ["LegatoKeys"]),
    .library(name: "LegatoDesk", targets: ["LegatoDesk"]),
    .executable(name: "legato-lab", targets: ["legato-lab"]),
  ],
  dependencies: [.package(path: "../../ios/PortatoKit")],
  targets: [
    .target(name: "LegatoKit", dependencies: ["PortatoKit"]),
    // What the keyboard decides without a view: layouts, shift, autocorrect, and edits through the document proxy.
    .target(name: "LegatoKeys"),
    // macOS only, without a view: the selection of other apps, shortcuts, the text on the screen, the voice.
    .target(name: "LegatoDesk", dependencies: ["LegatoKit"]),
    .executableTarget(name: "legato-lab", dependencies: ["LegatoKit"], resources: [.copy("Cases")]),
    .testTarget(name: "LegatoKitTests", dependencies: ["LegatoKit"]),
    .testTarget(name: "LegatoKeysTests", dependencies: ["LegatoKeys"]),
    .testTarget(name: "LegatoDeskTests", dependencies: ["LegatoDesk"]),
  ]
)
