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

  /// The same for a message of Personal: it is over when someone read or answered it on any device.
  public func isOver(in state: PersonalState) -> Bool {
    if role == .tells { return state.unread.isEmpty }
    // A full list does not say what is behind its end.
    guard let messageId, state.unread.count < PersonalState.maxUnread else { return false }
    return !state.unread.contains(messageId)
  }
}
