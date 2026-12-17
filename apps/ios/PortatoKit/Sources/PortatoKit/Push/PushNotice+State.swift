import PortatoPush

extension PushNotice {
  /// Whether nothing waits any more, as `state` says, which came after the notification. An end stays until the person
  /// opens its subject.
  public func isOver(in state: HostState) -> Bool {
    guard role == .request else { return role == .clear }
    let now = state.active[subject]
    // A goal or a workflow run that paused has no open request.
    return kind == "stuck" ? now?.busy == true : now?.waiting != true
  }
}
