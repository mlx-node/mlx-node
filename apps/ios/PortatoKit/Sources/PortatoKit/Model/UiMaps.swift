import Foundation

/// The addresses that show what a map app finds for `find`: the name of a place, or a position.
public enum UiMaps {
  public static func google(_ find: String) -> URL? { url("comgooglemaps://?q=", find) }
  public static func apple(_ find: String) -> URL? { url("https://maps.apple.com/?q=", find) }

  private static let plain = CharacterSet(
    charactersIn: "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-._~")

  private static func url(_ start: String, _ find: String) -> URL? {
    find.addingPercentEncoding(withAllowedCharacters: plain).flatMap { URL(string: start + $0) }
  }
}
