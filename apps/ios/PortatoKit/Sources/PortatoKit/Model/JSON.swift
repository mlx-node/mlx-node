import Foundation

/// One JSON value. The host can be newer than the app, so every model reads from this type and keeps a default for a
/// field that is absent or has another type.
@dynamicMemberLookup
public enum JSON: Sendable, Hashable {
  case null
  case bool(Bool)
  case number(Double)
  case string(String)
  case array([JSON])
  case object([String: JSON])

  public struct ParseError: Error {}

  public init(data: Data) throws {
    guard let value = try? JSONSerialization.jsonObject(with: data, options: [.fragmentsAllowed]) else {
      throw ParseError()
    }
    self.init(any: value)
  }

  public init(text: String) throws {
    try self.init(data: Data(text.utf8))
  }

  private init(any value: Any) {
    switch value {
    case let value as NSNumber:
      self = CFGetTypeID(value) == CFBooleanGetTypeID() ? .bool(value.boolValue) : .number(value.doubleValue)
    case let value as String: self = .string(value)
    case let value as [Any]: self = .array(value.map(JSON.init(any:)))
    case let value as [String: Any]: self = .object(value.mapValues(JSON.init(any:)))
    default: self = .null
    }
  }

  private var any: Any {
    switch self {
    case .null: NSNull()
    case .bool(let value): value
    case .number(let value): Int64(exactly: value).map { $0 as Any } ?? value
    case .string(let value): value
    case .array(let value): value.map(\.any)
    case .object(let value): value.mapValues(\.any)
    }
  }

  /// `sortsKeys`: the keys by the alphabet. Without it, their order is another one in each run of the app.
  public func encodedData(sortsKeys: Bool = false) -> Data {
    var options: JSONSerialization.WritingOptions = [.fragmentsAllowed, .withoutEscapingSlashes]
    if sortsKeys { options.insert(.sortedKeys) }
    return (try? JSONSerialization.data(withJSONObject: any, options: options)) ?? Data()
  }

  public func encodedText() -> String { String(decoding: encodedData(), as: UTF8.self) }

  public subscript(dynamicMember key: String) -> JSON { self[key] }
  public subscript(key: String) -> JSON {
    if case .object(let value) = self { return value[key] ?? .null }
    return .null
  }
  public subscript(index: Int) -> JSON {
    if case .array(let value) = self, value.indices.contains(index) { return value[index] }
    return .null
  }

  public var isNull: Bool { self == .null }
  public var string: String? { if case .string(let value) = self { value } else { nil } }
  public var bool: Bool? { if case .bool(let value) = self { value } else { nil } }
  public var double: Double? { if case .number(let value) = self { value } else { nil } }
  public var int: Int? { double.flatMap { Int(exactly: $0.rounded()) } }
  public var array: [JSON] { if case .array(let value) = self { value } else { [] } }
  public var object: [String: JSON]? { if case .object(let value) = self { value } else { nil } }
  /// A time in epoch milliseconds.
  public var date: Date? { double.map { Date(timeIntervalSince1970: $0 / 1000) } }
}

extension JSON: ExpressibleByStringLiteral, ExpressibleByBooleanLiteral, ExpressibleByIntegerLiteral,
  ExpressibleByFloatLiteral, ExpressibleByArrayLiteral, ExpressibleByDictionaryLiteral, ExpressibleByNilLiteral
{
  public init(stringLiteral value: String) { self = .string(value) }
  public init(booleanLiteral value: Bool) { self = .bool(value) }
  public init(integerLiteral value: Int) { self = .number(Double(value)) }
  public init(floatLiteral value: Double) { self = .number(value) }
  public init(arrayLiteral elements: JSON...) { self = .array(elements) }
  public init(nilLiteral: ()) { self = .null }
  public init(dictionaryLiteral elements: (String, JSON)...) {
    self = .object(Dictionary(elements, uniquingKeysWith: { _, last in last }))
  }
}
