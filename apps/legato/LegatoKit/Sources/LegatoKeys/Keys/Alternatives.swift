/// What a long press on a key offers.
public enum Alternatives {
  /// The sign of the key first. Empty when there is nothing to pick.
  public static func of(_ text: String, letters: Letters = .qwerty) -> [String] {
    if text == ".com" { return [text, ".org", ".net", ".edu", ".io"] }
    guard text.count == 1, let sign = text.first else { return [] }
    let isUpper = sign.isUppercase
    let base = isUpper ? text.lowercased() : text
    guard var others = signs[base] else { return [] }
    if let first = firsts[letters]?[base], let place = others.firstIndex(of: first) {
      others.remove(at: place)
      others.insert(first, at: 0)
    }
    // "ß" becomes "SS", which is not one letter, and "ı" becomes "I".
    return [text] + (isUpper ? others.map { $0.uppercased() }.filter { $0.count == 1 && $0 != text } : others)
  }

  /// The one that the language of the layout needs most.
  private static let firsts: [Letters: [String: String]] = [
    .qwertz: ["a": "ä", "o": "ö", "u": "ü", "s": "ß"],
    .azerty: ["a": "à", "e": "é", "u": "ù", "i": "î", "o": "ô"],
    .spanish: ["a": "á", "e": "é", "i": "í", "o": "ó", "u": "ú"],
  ]

  private static let signs: [String: [String]] = [
    "a": list("àáâäæãåā"), "c": list("çćč"), "d": list("ďđ"), "e": list("éèêëēėęě"), "g": list("ğģ"),
    "i": list("íîïìīįı"), "l": list("łľ"), "n": list("ñńň"), "o": list("óôöòœøõō"), "r": list("řŕ"),
    "s": list("ßśšş"), "t": list("ťțþ"), "u": list("úûüùūů"), "y": list("ýÿ"), "z": list("žźż"),
    "0": list("°"), "1": list("½¼"), "3": list("¾"),
    "-": list("–—•"), "/": list("\\"), "$": list("€£¥₩¢₹"), "€": list("$£¥₩¢₹"), "£": list("$€¥₩¢₹"),
    "¥": list("$€£₩¢₹"), "&": list("§"), "\"": list("“”„«»"), "'": list("’‘‚`"), ".": list("…"), "?": list("¿"),
    "!": list("¡"), "%": list("‰"), "=": list("≠≈"), "+": list("*#"), "*": list("×"), ",": list(";"),
  ]

  private static func list(_ text: String) -> [String] { text.map(String.init) }
}
