//! A way for tests to make an update panic inside the engine.

use crate::wire::UiTextChange;

pub const PANIC_TEXT: &str = "\u{1}genui-test-panic\u{1}";

pub fn maybe_panic(ch: &UiTextChange) {
    let hit = ch.text.as_deref().is_some_and(|t| t.contains(PANIC_TEXT))
        || ch.append.as_deref().is_some_and(|t| t.contains(PANIC_TEXT));
    if hit {
        panic!("test panic");
    }
}
