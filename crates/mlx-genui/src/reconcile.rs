//! Resolved node vs the node the clients have → one op (6.3), and the op order of one fence (9.4).

use crate::wire::{UiNode, UiOp};

/// The ops of one fence in one call, kept apart by kind so they go out in the order clients apply them: a new
/// fence's meta first, then nodes (parents before children), text appends, kid appends (after the nodes they
/// name), deletes, the live state, and a changed meta last.
#[derive(Default)]
pub struct FenceOps {
    pub head: Vec<UiOp>,
    pub nodes: Vec<UiOp>,
    pub texts: Vec<UiOp>,
    pub kids: Vec<UiOp>,
    pub dels: Vec<UiOp>,
    pub live: Vec<UiOp>,
    pub tail: Vec<UiOp>,
}

impl FenceOps {
    pub fn drain_into(self, out: &mut Vec<UiOp>) {
        out.extend(self.head);
        out.extend(self.nodes);
        out.extend(self.texts);
        out.extend(self.kids);
        out.extend(self.dels);
        out.extend(self.live);
        out.extend(self.tail);
    }
}

fn same_but_text(a: &UiNode, b: &UiNode) -> bool {
    a.id == b.id && a.tag == b.tag && a.hidden == b.hidden && a.kids == b.kids && a.props == b.props
}

fn same_but_kids(a: &UiNode, b: &UiNode) -> bool {
    a.id == b.id && a.tag == b.tag && a.hidden == b.hidden && a.text == b.text && a.props == b.props
}

/// Add the op that turns `old` into `new`, if any.
pub fn diff(e: u32, f: u32, old: Option<&UiNode>, new: &UiNode, ops: &mut FenceOps) {
    let Some(old) = old else {
        ops.nodes.push(UiOp::Node {
            e,
            f,
            node: new.clone(),
        });
        return;
    };
    if old == new {
        return;
    }
    if let (Some(a), Some(b)) = (&old.text, &new.text)
        && b.len() > a.len()
        && b.starts_with(a.as_str())
        && same_but_text(old, new)
    {
        ops.texts.push(UiOp::Text {
            e,
            f,
            id: new.id.clone(),
            append: b[a.len()..].to_string(),
        });
        return;
    }
    if let (Some(a), Some(b)) = (&old.kids, &new.kids)
        && b.len() > a.len()
        && b.starts_with(a)
        && same_but_kids(old, new)
    {
        ops.kids.push(UiOp::Kids {
            e,
            f,
            id: new.id.clone(),
            append: b[a.len()..].to_vec(),
        });
        return;
    }
    ops.nodes.push(UiOp::Node {
        e,
        f,
        node: new.clone(),
    });
}
