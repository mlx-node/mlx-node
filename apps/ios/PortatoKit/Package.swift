// swift-tools-version: 6.2
import PackageDescription

let package = Package(
  name: "PortatoKit",
  platforms: [.iOS(.v26), .macOS(.v26)],
  products: [.library(name: "PortatoKit", targets: ["PortatoKit"])],
  targets: [
    .target(name: "PortatoKit"),
    .testTarget(name: "PortatoKitTests", dependencies: ["PortatoKit"]),
  ]
)
