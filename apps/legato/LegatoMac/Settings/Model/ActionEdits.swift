import Foundation
import LegatoKit

/// What a person does with the list of the actions, and with the places in the pill.
extension WritingSettings {
  static let mostInPill = 3

  /// What is in the pill and still exists, in its places. The check is no action of the list.
  var pillPlaces: [WritingAction.ID] {
    let ids = mac.pillActions.filter { id in id == ActionChoice.checkId || actions.contains { $0.id == id } }
    return Array(ids.prefix(Self.mostInPill))
  }

  /// An action has one place: picked for a second one, the two change places. Nil empties the place, and the ones after
  /// it move up.
  mutating func setPill(_ id: WritingAction.ID?, at place: Int) {
    var ids = pillPlaces
    let isTaken = ids.indices.contains(place)
    if let id, let old = ids.firstIndex(of: id) {
      if isTaken { ids.swapAt(old, place) }
    } else if let id {
      if isTaken { ids[place] = id } else if ids.count < Self.mostInPill { ids.append(id) }
    } else if isTaken {
      ids.remove(at: place)
    }
    mac.pillActions = ids
  }

  /// Puts the action at `place` in the list, as it is after the move.
  mutating func move(_ id: WritingAction.ID, to place: Int) {
    guard let old = actions.firstIndex(where: { $0.id == id }) else { return }
    let action = actions.remove(at: old)
    actions.insert(action, at: min(max(0, place), actions.count))
  }

  /// Takes the new words of an action. One that is not there yet comes at the end.
  mutating func save(_ action: WritingAction) {
    if let index = actions.firstIndex(where: { $0.id == action.id }) {
      actions[index] = action
    } else {
      actions.append(action)
    }
  }

  /// Only an own one: a built-in action would come back.
  mutating func remove(_ id: WritingAction.ID) {
    actions.removeAll { $0.id == id && $0.builtin == nil }
    mac.pillActions = pillPlaces
  }

  /// A copy after the original.
  mutating func duplicate(_ id: WritingAction.ID) -> WritingAction? {
    guard let index = actions.firstIndex(where: { $0.id == id }) else { return nil }
    var copy = actions[index]
    copy.id = UUID().uuidString
    copy.name = "\(copy.shownName) copy"
    actions.insert(copy, at: index + 1)
    return copy
  }
}

extension WritingAction {
  /// Has all that it needs to be saved.
  var isWhole: Bool { !name.allSatisfy(\.isWhitespace) && !instruction.allSatisfy(\.isWhitespace) }

  /// The action as it ships, when the person changed it. The switch in the list is not a change.
  var original: WritingAction? {
    guard let builtin else { return nil }
    var standard = WritingAction.standard(builtin)
    standard.isOn = isOn
    return standard == self ? nil : standard
  }
}

/// Where a row lands that is dragged by `distance` from its place `start`. `passed` is the height of the rows that it
/// went over: half of a row is enough.
func landing(from start: Int, by distance: Double, heights: [Double]) -> (place: Int, passed: Double) {
  var (place, passed) = (start, 0.0)
  if distance > 0 {
    while place + 1 < heights.count, distance > passed + heights[place + 1] / 2 {
      place += 1
      passed += heights[place]
    }
  } else {
    while place > 0, distance < passed - heights[place - 1] / 2 {
      place -= 1
      passed -= heights[place]
    }
  }
  return (place, passed)
}
