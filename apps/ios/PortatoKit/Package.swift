// swift-tools-version: 6.2
import PackageDescription

let package = Package(
  name: "PortatoKit",
  platforms: [.iOS(.v26), .macOS(.v26)],
  products: [
    .library(name: "PortatoKit", targets: ["PortatoKit"]),
    .library(name: "PortatoPush", targets: ["PortatoPush"]),
  ],
  targets: [
    // The notification service extension links only this one: iOS gives it 24 MB of memory.
    .target(name: "PortatoPush"),
    .target(name: "PortatoKit", dependencies: ["PortatoPush"], resources: [.copy("Demo/Fixtures")]),
    .testTarget(
      name: "PortatoKitTests", dependencies: ["PortatoKit", "PortatoPush"], resources: [.copy("Fixtures")]),
  ]
)
