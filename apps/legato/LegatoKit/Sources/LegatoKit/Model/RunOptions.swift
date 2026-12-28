/// A model for one answer, in the place of the one of the settings.
public struct EnginePick: Codable, Sendable, Hashable, Identifiable {
  public var provider: Provider
  /// Nil: the model for rewrites that the settings have for a company, and the model that runs on a computer.
  public var model: String?
  public var id: String { "\(provider.rawValue)/\(model ?? "")" }

  public init(provider: Provider, model: String? = nil) {
    self.provider = provider
    self.model = model
  }
}

/// What the person set for one run only.
public struct RunOptions: Sendable, Hashable {
  /// The language of the text, as a BCP 47 tag. Nil: found on the device.
  public var from: String?
  /// The language of a translation. Nil: ``Languages/target(for:settings:device:)``.
  public var to: String?
  public var by: EnginePick?
  /// The text was read from a picture, so its line breaks and some letters can be wrong.
  public var isFromPicture: Bool

  public init(from: String? = nil, to: String? = nil, by: EnginePick? = nil, isFromPicture: Bool = false) {
    self.from = from
    self.to = to
    self.by = by
    self.isFromPicture = isFromPicture
  }
}

/// Who gets the text of a run.
public struct AnswerSource: Sendable, Hashable {
  public var provider: Provider
  /// The name of the model, when it is known.
  public var model: String?
  /// The build of an open model, such as "UD-Q6_K".
  public var build: String?
  /// The computer of ``Provider/portato``. Nil for this Mac and for a company.
  public var computer: String?
  /// Portato on this Mac uses the engine of ``computer``.
  public var isByWayOfThisMac: Bool

  public init(
    provider: Provider, model: String? = nil, build: String? = nil, computer: String? = nil,
    isByWayOfThisMac: Bool = false
  ) {
    self.provider = provider
    self.model = model
    self.build = build
    self.computer = computer
    self.isByWayOfThisMac = isByWayOfThisMac
  }
}
