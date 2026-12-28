import LegatoKit

extension [WritingAction] {
  /// For bindings, and never by the place: SwiftUI reads the binding of a row or a page once more after its action was
  /// deleted here or by another process (`SettingsStore.reload()`), and then the place has another action or none.
  subscript(id id: WritingAction.ID) -> WritingAction {
    get { first { $0.id == id } ?? WritingAction(id: id, name: "", instruction: "", isOn: false) }
    set { if let index = firstIndex(where: { $0.id == id }) { self[index] = newValue } }
  }
}
