//! Owner cells: parts by layer kind, the swap round trip, truncation
//! refusals, and the state at a block row (one seed row, MTP segments
//! shared between states) back into a cell.

use std::sync::Arc;

use super::tests_model::tiny_cfg;
use mlx_core::array::{DType, MxArray};
use mlx_core::models::hy_v4_flash::cache::WINDOW_SLACK;
use mlx_core::models::hy_v4_flash::config::{Attn, HyV4FlashConfig};
use mlx_core::models::hy_v4_flash::indexer::{IndexerGeometry, PagedIndexerState, TokTail};
use mlx_core::models::hy_v4_flash::mtp::Draft;
use mlx_core::models::hy_v4_flash::owner::{CellLayer, OwnerCell, Owners};
use mlx_core::models::hy_v4_flash::paged::pool_layers;
use mlx_core::models::hy_v4_flash::prefix_state::{Key, PrefixState, StateLayer, States, Stored};

fn rows(n: usize, width: usize, from: usize) -> MxArray {
    let v: Vec<f32> = (from * width..(from + n) * width)
        .map(|x| (x % 1024) as f32)
        .collect();
    MxArray::from_float32(&v, &[n as i64, width as i64]).unwrap()
}

fn read(x: &MxArray, n: usize) -> Vec<f32> {
    let w = x.shape_at(1).unwrap();
    x.slice(&[0, 0], &[n as i64, w])
        .unwrap()
        .astype(DType::Float32)
        .unwrap()
        .to_float32()
        .unwrap()
        .to_vec()
}

fn geometry(cfg: &HyV4FlashConfig) -> IndexerGeometry {
    let l = cfg
        .trunk()
        .iter()
        .position(|l| l.attn == Attn::Indexed)
        .unwrap();
    IndexerGeometry::of(cfg, l).unwrap()
}

/// A tail of `len` positions holding its last rows (as many as it keeps).
fn tail(g: &IndexerGeometry, len: usize) -> TokTail {
    let held = (g.kpool - 1 + mlx_core::models::hy_v4_flash::cache::WINDOW_SLACK).min(len);
    let r = (held > 0).then(|| rows(held, g.head_dim, len - held));
    TokTail::of_rows(g, r, len).unwrap()
}

/// Appends `ids` to every trunk layer of `cell` with synthetic rows.
fn grow(cfg: &HyV4FlashConfig, cell: &mut OwnerCell, ids: &[u32]) {
    let g = geometry(cfg);
    let (start, n) = (cell.len(), ids.len());
    for p in cell.layers_mut() {
        match p {
            CellLayer::Window(r) => {
                r.append(&rows(n, cfg.mla.kv_row(), start), start).unwrap();
            }
            CellLayer::Index(ix) => {
                *ix = PagedIndexerState::at(ix.layer(), tail(&g, start + n));
            }
        }
    }
    cell.advance(ids).unwrap();
}

fn lens(cell: &OwnerCell) -> Vec<(usize, usize)> {
    cell.layers()
        .iter()
        .map(|p| match p {
            CellLayer::Window(r) => (r.len(), r.kept()),
            CellLayer::Index(ix) => (ix.len(), ix.tail().held()),
        })
        .collect()
}

fn ids(n: usize, from: u32) -> Vec<u32> {
    (0..n as u32).map(|i| from + i).collect()
}

/// A sliding layer holds a window ring, an indexed one its pool layer's
/// tail; the cell keeps `max_ngram - 1` recent ids.
/// Mutation: `layers_of` numbers pool layers by trunk index → red.
#[test]
fn cell_layers_follow_the_config() {
    let cfg = tiny_cfg();
    let cell = OwnerCell::new(&cfg, None).unwrap();
    let pools = pool_layers(&cfg);
    assert_eq!(cell.layers().len(), cfg.trunk().len());
    for ((p, lc), pool) in cell.layers().iter().zip(cfg.trunk()).zip(&pools) {
        match (p, lc.attn) {
            (CellLayer::Window(r), Attn::Sliding) => assert_eq!(r.window(), cfg.window),
            (CellLayer::Index(ix), Attn::Indexed) => assert_eq!(Some(ix.layer()), *pool),
            _ => panic!("layer kind mismatch"),
        }
    }
    assert!(cell.is_empty() && cell.recent().is_empty());
    assert_eq!(cell.nbytes(), 0);
    let mut bad = tiny_cfg();
    bad.indexer.kpool = 3;
    assert!(OwnerCell::new(&bad, None).is_err());
}

/// Out of the table and back: every part keeps its lengths and held rows,
/// the recent ids and the bytes; a second cell for the same owner is
/// refused.
/// Mutation: `take` returns a fresh cell → red.
#[test]
fn swap_round_trip_keeps_lens() {
    let cfg = tiny_cfg();
    let mut owners = Owners::new();
    let a = owners.activate(1, || OwnerCell::new(&cfg, None)).unwrap();
    grow(&cfg, a, &ids(20, 3));
    grow(&cfg, a, &ids(1, 40));
    let before = (lens(a), a.recent().to_vec(), a.nbytes(), a.len());
    assert_eq!(before.1, vec![22, 40]);
    owners.activate(2, || OwnerCell::new(&cfg, None)).unwrap();
    assert_eq!(owners.active(), Some(2));
    owners.park();
    let cell = owners.take(1).unwrap();
    assert!(!owners.contains(1));
    assert_eq!(owners.held_bytes(1), 0);
    owners.put(1, cell).unwrap();
    let a = owners.activate(1, || panic!("owner 1 is held")).unwrap();
    assert_eq!((lens(a), a.recent().to_vec(), a.nbytes(), a.len()), before);
    let dup = OwnerCell::new(&cfg, None).unwrap();
    assert!(owners.put(1, dup).is_err());
    assert_eq!(owners.bytes(), owners.held_bytes(1) + owners.held_bytes(2));
    assert!(owners.release(1).is_some());
    assert_eq!(owners.active(), None);
}

/// A cut past the window's slack is refused with nothing changed; one
/// inside it keeps the recent ids of the history.
#[test]
fn truncate_refusal_changes_nothing() {
    let cfg = tiny_cfg();
    let mut cell = OwnerCell::new(&cfg, None).unwrap();
    let history = ids(40, 100);
    grow(&cfg, &mut cell, &history);
    let before = lens(&cell);
    assert!(!cell.can_truncate(20));
    assert!(cell.truncate(20, &history).is_err());
    assert_eq!(lens(&cell), before);
    assert!(cell.truncate(38, &history[..10]).is_err());
    cell.truncate(38, &history).unwrap();
    assert_eq!(cell.len(), 38);
    assert_eq!(cell.recent(), &history[36..38]);
    assert!(lens(&cell).iter().all(|l| l.0 == 38));
    cell.truncate(0, &history).unwrap();
    assert!(cell.is_empty() && cell.recent().is_empty());
}

/// A draft of `cfg` for a context of 64.
fn draft(cfg: &HyV4FlashConfig) -> Draft {
    Draft::new(cfg.mla.kv_row() as i64, &geometry(cfg), 64)
}

/// Fills `d` with `m` settled MTP rows and the seed of row `m`.
fn settle(cfg: &HyV4FlashConfig, d: &mut Draft, m: usize) {
    let g = geometry(cfg);
    let kv = rows(m, cfg.mla.kv_row(), 0);
    let pooled = rows(m / g.kpool, g.head_dim, 500);
    let seed = rows(1, cfg.dim, 900);
    d.fill(Some(&kv), Some(&pooled), tail(&g, m), seed).unwrap();
}

/// States only at block rows, and only with the draft settled there.
#[test]
fn states_need_a_block_row_and_a_settled_draft() {
    let cfg = tiny_cfg();
    let mut cell = OwnerCell::new(&cfg, None).unwrap();
    grow(&cfg, &mut cell, &ids(31, 1));
    assert!(cell.state().unwrap().is_none());
    grow(&cfg, &mut cell, &ids(1, 1));
    let s = cell.state().unwrap().unwrap();
    assert_eq!(s.row, 32);
    assert!(s.draft.is_none());
    let mut lagged = OwnerCell::new(&cfg, Some(draft(&cfg))).unwrap();
    grow(&cfg, &mut lagged, &ids(32, 1));
    assert!(lagged.state().unwrap().is_none());
    settle(&cfg, lagged.draft_mut().unwrap(), 30);
    assert!(lagged.state().unwrap().is_none());
}

/// A state at row 64 with the MTP layer: one seed row, one segment shared
/// by every state of the cell, 31 open rows; a cell made from it holds the
/// same lengths and MTP rows, and the seed of row 63 only. Two states held
/// count the segment once; the cell holds none of it.
/// Mutation: `draft_state` copies segments on every call → red (ptr_eq);
/// the cell keeps a strong segment → red (strong count, cell bytes).
#[test]
fn state_round_trip_with_the_draft() {
    let cfg = tiny_cfg();
    let g = geometry(&cfg);
    let history = ids(64, 10);
    let mut cell = OwnerCell::new(&cfg, Some(draft(&cfg))).unwrap();
    grow(&cfg, &mut cell, &history);
    settle(&cfg, cell.draft_mut().unwrap(), 63);
    let bare = cell.nbytes();
    let s = cell.state().unwrap().unwrap();
    let again = cell.state().unwrap().unwrap();
    assert_eq!(cell.nbytes(), bare);
    let (d, d2) = (s.draft.as_ref().unwrap(), again.draft.as_ref().unwrap());
    assert_eq!(d.seed.shape().unwrap().as_ref(), &[1, cfg.dim as i64]);
    assert_eq!(d.segments.len(), 1);
    assert!(Arc::ptr_eq(&d.segments[0], &d2.segments[0]));
    assert_eq!(Arc::strong_count(&d.segments[0]), 2);
    assert_eq!(d.rows().unwrap(), 63);
    assert_eq!(d.tail.len(), 63);
    assert!(s.layers.iter().all(|l| match l {
        StateLayer::Window(r) => r.len() == 64,
        StateLayer::Tail(t) => t.len() == 64,
    }));

    let back = OwnerCell::from_state(&cfg, &s, &history, Some(draft(&cfg))).unwrap();
    assert_eq!(lens(&back), lens(&cell));
    assert_eq!(back.recent(), &history[62..]);
    let (bd, cd) = (back.draft().unwrap(), cell.draft().unwrap());
    assert_eq!(bd.len(), 63);
    assert_eq!(
        read(bd.kv().rows().unwrap(), 63),
        read(cd.kv().rows().unwrap(), 63)
    );
    let groups = 63 / g.kpool;
    assert_eq!(bd.index().pooled_len(), groups);
    assert_eq!(
        read(bd.index().pooled_rows().unwrap(), groups),
        read(cd.index().pooled_rows().unwrap(), groups)
    );
    assert!(bd.seed(63).is_some() && bd.seed(62).is_none());
    assert!(OwnerCell::from_state(&cfg, &s, &history[..63], Some(draft(&cfg))).is_err());
    assert!(OwnerCell::from_state(&cfg, &s, &history, None).is_err());

    let seg = d.segments[0].nbytes() as u64;
    let (b1, b2) = (s.bytes(), again.bytes());
    let mut st = States::<PrefixState>::new();
    let other = ids(64, 5000);
    st.publish(
        Key::text(&history, 1),
        s,
        mlx_core::models::hy_v4_flash::ladder::Kind::Prompt,
    )
    .unwrap();
    st.publish(
        Key::text(&other, 1),
        again,
        mlx_core::models::hy_v4_flash::ladder::Kind::Prompt,
    )
    .unwrap();
    assert_eq!(st.held_bytes(), b1 + b2 - seg);
}

/// A step past the window slack cannot be truncated away: with the mark
/// taken before it, a failed step and a cut back to its start both restore
/// the cell (lengths, held rows, recent ids, draft); a step a truncate can
/// drop holds no mark.
/// Mutation: `hold_mark` keeps no mark → red; `rewind` ignores the mark →
/// red.
#[test]
fn a_step_past_the_slack_goes_back_to_its_mark() {
    let cfg = tiny_cfg();
    let history = ids(28, 10);
    let mut cell = OwnerCell::new(&cfg, Some(draft(&cfg))).unwrap();
    grow(&cfg, &mut cell, &history[..20]);
    settle(&cfg, cell.draft_mut().unwrap(), 19);
    let before = (lens(&cell), cell.recent().to_vec(), cell.len());

    cell.hold_mark(8);
    grow(&cfg, &mut cell, &history[20..]);
    assert!(cell.rewind(20, &history));
    assert_eq!((lens(&cell), cell.recent().to_vec(), cell.len()), before);
    assert_eq!(cell.draft().unwrap().len(), 19);
    assert!(cell.draft().unwrap().seed(19).is_some());

    cell.hold_mark(8);
    grow(&cfg, &mut cell, &history[20..]);
    cell.truncate(20, &history).unwrap();
    assert_eq!((lens(&cell), cell.recent().to_vec(), cell.len()), before);

    cell.hold_mark(8);
    grow(&cfg, &mut cell, &history[20..]);
    cell.drop_mark();
    assert!(cell.truncate(20, &history).is_err());
    assert!(!cell.rewind(20, &history));

    let mut plain = OwnerCell::new(&cfg, None).unwrap();
    grow(&cfg, &mut plain, &history[..20]);
    plain.hold_mark(WINDOW_SLACK);
    grow(&cfg, &mut plain, &history[20..28]);
    assert!(plain.truncate(20, &history).is_err());
}

#[test]
fn block_table_gen_monotonic_and_stable_across_truncate() {
    let cfg = tiny_cfg();
    let mut a = OwnerCell::new(&cfg, None).unwrap();
    let b = OwnerCell::new(&cfg, None).unwrap();
    let gen_a0 = a.block_table_gen();
    let gen_b0 = b.block_table_gen();
    assert!(gen_a0 > 0 && gen_b0 > gen_a0);

    let history = ids(26, 7);
    grow(&cfg, &mut a, &history[..20]);
    grow(&cfg, &mut a, &history[20..26]);
    a.truncate(20, &history).unwrap();
    assert_eq!(
        a.block_table_gen(),
        gen_a0,
        "normal append + truncate rollback must keep block_table_gen stable"
    );

    a.bump_block_table_gen();
    let gen_a1 = a.block_table_gen();
    assert!(gen_a1 > gen_b0);
    a.bump_block_table_gen();
    assert!(a.block_table_gen() > gen_a1);
}

#[test]
fn state_at_snapshots_earlier_block_row_with_and_without_draft() {
    let cfg = tiny_cfg();
    let g = geometry(&cfg);
    let history = ids(40, 23);

    // 1. Trunk-only cell that jumped past row 32 to row 35 (within WINDOW_SLACK = 6).
    let mut exact = OwnerCell::new(&cfg, None).unwrap();
    grow(&cfg, &mut exact, &history[..32]);
    let want = exact.state().unwrap().unwrap();

    let mut ahead = OwnerCell::new(&cfg, None).unwrap();
    grow(&cfg, &mut ahead, &history[..32]);
    grow(&cfg, &mut ahead, &history[32..35]);
    assert!(ahead.state_at(0).unwrap().is_none());
    assert!(ahead.state_at(31).unwrap().is_none());
    assert!(ahead.state_at(64).unwrap().is_none());
    let got = ahead
        .state_at(32)
        .unwrap()
        .expect("state_at(32) must succeed");
    assert_eq!(got.row, 32);
    assert!(got.draft.is_none());

    let restored = OwnerCell::from_state(&cfg, &got, &history[..32], None).unwrap();
    assert_eq!(restored.len(), 32);
    assert_eq!(restored.recent(), exact.recent());
    for ((len, kept), (want_len, _)) in lens(&restored).into_iter().zip(lens(&exact)) {
        assert_eq!(len, want_len);
        assert!(kept <= want_len);
    }
    for (a, b) in got.layers.iter().zip(&want.layers) {
        match (a, b) {
            (StateLayer::Window(wa), StateLayer::Window(wb)) => {
                assert_eq!(wa.len(), 32);
                assert_eq!(wb.len(), 32);
                let common = wa.kept().min(wb.kept());
                assert!(common >= cfg.window);
                let ra = read(wa.rows().unwrap(), wa.kept());
                let rb = read(wb.rows().unwrap(), wb.kept());
                let w = cfg.mla.kv_row();
                assert_eq!(
                    &ra[(wa.kept() - common) * w..],
                    &rb[(wb.kept() - common) * w..]
                );
            }
            (StateLayer::Tail(ta), StateLayer::Tail(tb)) => {
                assert_eq!(ta.len(), 32);
                assert_eq!(tb.len(), 32);
                let common = ta.held().min(tb.held());
                if common > 0 {
                    let ra = read(ta.rows().unwrap(), ta.held());
                    let rb = read(tb.rows().unwrap(), tb.held());
                    let w = g.head_dim;
                    assert_eq!(
                        &ra[(ta.held() - common) * w..],
                        &rb[(tb.held() - common) * w..]
                    );
                }
            }
            _ => panic!("layer kind mismatch"),
        }
    }

    // 2. Cell with native MTP draft settled at 34 (trunk at 35, seed 31 still held in Seeds).
    let mut cell_mtp = OwnerCell::new(&cfg, Some(draft(&cfg))).unwrap();
    grow(&cfg, &mut cell_mtp, &history[..35]);
    settle(&cfg, cell_mtp.draft_mut().unwrap(), 34);
    cell_mtp.draft_mut().unwrap().seeds_mut().extend(vec![
        (31, rows(1, cfg.dim, 931)),
        (34, rows(1, cfg.dim, 934)),
    ]);
    let s_mtp = cell_mtp
        .state_at(32)
        .unwrap()
        .expect("state_at(32) with MTP draft must succeed");
    assert_eq!(s_mtp.row, 32);
    let ds = s_mtp.draft.as_ref().expect("draft state must be present");
    assert_eq!(ds.rows().unwrap(), 31);
    assert_eq!(ds.tail.len(), 31);
    let back_mtp = OwnerCell::from_state(&cfg, &s_mtp, &history[..32], Some(draft(&cfg))).unwrap();
    assert_eq!(back_mtp.len(), 32);
    assert_eq!(back_mtp.draft().unwrap().len(), 31);
    assert!(back_mtp.draft().unwrap().seed(31).is_some());

    // 3. Advancing past WINDOW_SLACK beyond 32 (window + slack < 32 + 8 -> 40) makes state_at(32)
    //    return Ok(None) because the window ring no longer retains a full window ending at 32.
    grow(&cfg, &mut ahead, &history[35..40]);
    assert!(ahead.state_at(32).unwrap().is_none());
}
