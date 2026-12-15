import Foundation
import Network

/// The address rules of `packages/desktop/src/remote/relay/address.ts`.
enum RelayAddress {
  /// The origin of a relay, or nil: `https://<script>.<subdomain>.workers.dev`. A debug build also takes plain HTTP
  /// on this device, for the development host.
  static func origin(_ text: String) -> String? {
    guard text.utf8.count <= 512, !text.contains(where: { $0.isWhitespace || !$0.isASCII }),
      let url = URLComponents(string: text), url.user == nil, url.password == nil, url.query == nil,
      url.fragment == nil, url.path.isEmpty || url.path == "/", let host = url.host?.lowercased()
    else { return nil }
    switch url.scheme?.lowercased() {
    case "https": return (url.port ?? 443) == 443 && isWorker(host) ? "https://\(host)" : nil
    #if DEBUG
      case "http" where ["127.0.0.1", "localhost"].contains(host):
        return url.port.map { "http://\(host):\($0)" }
    #endif
    default: return nil
    }
  }

  static func isKey(_ text: String) -> Bool {
    text.utf8.count == 43
      && text.utf8.allSatisfy {
        (48...57).contains($0) || (65...90).contains($0) || (97...122).contains($0) || $0 == UInt8(ascii: "-")
          || $0 == UInt8(ascii: "_")
      }
  }

  static func route(_ json: JSON) -> RelayRoute? {
    guard let url = json.url.string.flatMap(origin), let key = json.accessKey.string, isKey(key) else { return nil }
    return RelayRoute(url: url, accessKey: key)
  }

  private static func isWorker(_ host: String) -> Bool {
    let labels = host.split(separator: ".", omittingEmptySubsequences: false)
    return labels.count == 4 && labels[2] == "workers" && labels[3] == "dev" && labels.prefix(2).allSatisfy(isLabel)
  }

  private static func isLabel(_ label: Substring) -> Bool {
    (1...63).contains(label.utf8.count) && label.first != "-" && label.last != "-"
      && label.utf8.allSatisfy { (48...57).contains($0) || (97...122).contains($0) || $0 == UInt8(ascii: "-") }
  }
}
