import Foundation

/// The versions of one picture, oldest first. The first one can be a picture that a person gave.
public struct ImageFamily: Sendable, Equatable, Identifiable {
  public var id: String
  public var versions: [ImageRecord]
  public var newest: ImageRecord { versions[versions.count - 1] }

  /// `versions` has at least one picture.
  public init(id: String, versions: [ImageRecord]) { (self.id, self.versions) = (id, versions) }

  /// Newest first. A family of given pictures only is not there: nobody made it here.
  public static func make(_ images: [ImageRecord]) -> [ImageFamily] {
    Dictionary(grouping: images, by: \.familyId)
      .filter { $1.contains { $0.kind != .given } }
      .map { ImageFamily(id: $0, versions: $1.sorted { $0.createdAt < $1.createdAt }) }
      .sorted { ($0.newest.createdAt, $0.id) > ($1.newest.createdAt, $1.id) }
  }
}

/// A tile of the gallery.
public struct ImageTile: Sendable, Equatable, Identifiable {
  public enum Body: Sendable, Equatable {
    case family(ImageFamily)
    /// A run that starts a new family.
    case run(ImageJob)
    case failure(ImageFailure)
  }
  public var id: String
  public var body: Body
  /// The run that draws the next version of a family.
  public var job: ImageJob?

  /// Very long pictures are cut, so that a row keeps its height.
  public var ratio: Double {
    let size =
      switch body {
      case .family(let family): family.newest.size
      case .run(let job): job.size
      case .failure(let failure): failure.job.size
      }
    return min(2.4, max(0.5, size.ratio))
  }
}

/// The tiles of one day.
public struct ImageDay: Sendable, Equatable, Identifiable {
  /// The start of the day.
  public var id: Date
  public var tiles: [ImageTile]

  /// Runs and failures are in today's group, before the pictures. `tileIds` has the tile of a family that was a run's.
  public static func make(
    _ state: ImagesState, tileIds: [String: String] = [:], now: Date = .now, calendar: Calendar = .current
  ) -> [ImageDay] {
    let families = ImageFamily.make(state.images)
    let drawn = Set(families.map(\.id))
    func isNew(_ job: ImageJob) -> Bool { job.familyId.map { !drawn.contains($0) } ?? true }
    let today = calendar.startOfDay(for: now)
    let open =
      state.failures.map { ImageTile(id: $0.id, body: .failure($0)) }
      + state.jobs.filter(isNew).reversed().map { ImageTile(id: $0.id, body: .run($0)) }
    var days = open.isEmpty ? [] : [ImageDay(id: today, tiles: open)]
    for family in families {
      let job = state.jobs.first { $0.familyId == family.id }
      let tile = ImageTile(id: tileIds[family.id] ?? family.id, body: .family(family), job: job)
      // A computer's clock can be ahead of this device's.
      let day = min(today, calendar.startOfDay(for: family.newest.createdAt))
      if days.last?.id == day {
        days[days.count - 1].tiles.append(tile)
      } else {
        days.append(ImageDay(id: day, tiles: [tile]))
      }
    }
    return days
  }
}

/// Tiles of one height that fill the width together: the desktop's `justifiedRows`.
public struct ImageRow: Sendable, Equatable, Identifiable {
  public var height: Double
  public var tiles: [ImageTile]
  public var id: String { tiles[0].id }

  /// A last row that cannot fill the width keeps a usual height: on a phone, that of two squares.
  public static func make(_ tiles: [ImageTile], width: Double, gap: Double) -> [ImageRow] {
    guard width > 0 else { return [] }
    let least = min(230, max(150, width / 6.6))
    let most = min(least * 1.6, max(least, width / 4.3))
    var rows: [ImageRow] = []
    var line: [ImageTile] = []
    var sum = 0.0
    func height(_ count: Int, _ sum: Double) -> Double { (width - gap * Double(count - 1)) / sum }
    for tile in tiles {
      if !line.isEmpty {
        let joined = height(line.count + 1, sum + tile.ratio), alone = height(line.count, sum)
        // A little low is better than one picture over the whole width.
        let isSqueezed = alone > most * 1.4 && joined > least * 0.7
        if joined < least, !isSqueezed {
          rows.append(ImageRow(height: alone, tiles: line))
          (line, sum) = ([], 0)
        }
      }
      line.append(tile)
      sum += tile.ratio
    }
    let usual = max(most, min(190, (width - gap) / 2))
    if !line.isEmpty { rows.append(ImageRow(height: min(height(line.count, sum), usual), tiles: line)) }
    return rows
  }
}
