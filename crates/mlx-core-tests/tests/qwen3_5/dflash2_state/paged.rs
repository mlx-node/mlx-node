pub(crate) use mlx_core::models::qwen3_5::dflash2_state::paged::*;
#[allow(unused_imports)]
pub(crate) use napi::bindgen_prelude::{Error, Result};

#[allow(unused_imports)]
pub(crate) use mlx_core::array::MxArray;
#[allow(unused_imports)]
pub(crate) use mlx_core::models::qwen3_5::arrays_cache::ArraysCache;
#[allow(unused_imports)]
pub(crate) use mlx_core::models::qwen3_5::config::Qwen3_5Config;
#[allow(unused_imports)]
pub(crate) use mlx_core::models::qwen3_5::dflash2::{
    DFlash2Config, DFlash2ContextCache, DFlash2Model,
};
#[allow(unused_imports)]
pub(crate) use mlx_core::models::qwen3_5::dflash2_decode::{DraftedProposals, append_kept_taps};
#[allow(unused_imports)]
pub(crate) use mlx_core::models::qwen3_5::dflash2_state::plan::StatePlan;
#[allow(unused_imports)]
pub(crate) use mlx_core::models::qwen3_5::dflash2_state::store::{
    Entry, EntryId, HybridStateStore, StateBytes,
};
#[allow(unused_imports)]
pub(crate) use mlx_core::models::qwen3_5::draft_context::DraftContextWindow;
#[allow(unused_imports)]
pub(crate) use mlx_core::models::qwen3_5::gated_delta_net::GdnLayerTape;
#[allow(unused_imports)]
pub(crate) use mlx_core::models::qwen3_5::gdn_blob::GdnStateBlobs;
#[allow(unused_imports)]
pub(crate) use mlx_core::models::qwen3_5::layer_cache::Qwen3_5LayerCache;
#[allow(unused_imports)]
pub(crate) use mlx_paged_attn::CacheRecency;
#[allow(unused_imports)]
pub(crate) use std::collections::{HashMap, HashSet};
#[allow(unused_imports)]
pub(crate) use std::sync::Arc;

mod tests {
    use super::*;
    use mlx_core::array::DType;
    use mlx_core::models::qwen3_5::dflash2_state::store::{Lineage, StateClass};

    fn anchor() -> PagedAnchor {
        let mut gdn = ArraysCache::new(2);
        gdn.set(
            0,
            MxArray::zeros(&[1, 3, 64], Some(DType::BFloat16)).unwrap(),
        )
        .unwrap();
        gdn.set(
            1,
            MxArray::zeros(&[1, 2, 16, 16], Some(DType::Float32)).unwrap(),
        )
        .unwrap();
        let config = mlx_core::models::qwen3_5::dflash2::tiny_dflash2_config();
        PagedAnchor {
            linear: vec![
                Qwen3_5LayerCache::Linear(gdn),
                Qwen3_5LayerCache::new_full_attention(),
            ],
            window: Some(config.context_window().unwrap()),
        }
    }

    /// A parked state holds its GDN cell and window, plus its lineage's
    /// token and chain vectors: no KV term grows with the lineage it sits on
    /// (the chain is pool blocks, charged once). Pre-pages a 78.6K state
    /// also held ~2.44 GiB of target KV.
    /// Mutation KV1 (the entry charges its chain's KV rows) → red.
    #[test]
    fn parked_state_bytes_have_no_kv_term() {
        let mut store = HybridStateStore::<PagedAnchor>::new(16);
        let want = 3 * 64 * 2 + 2 * 16 * 16 * 4 + DraftContextWindow::bytes(64, 8);
        let short: Vec<u32> = (0..1_600).collect();
        let long: Vec<u32> = (0..78_592).collect();
        let a = store
            .insert(Lineage::text(&short, 0), anchor(), StateClass::Ordinary)
            .unwrap()
            .id;
        let b = store
            .insert(Lineage::text(&long, 0), anchor(), StateClass::Ordinary)
            .unwrap()
            .id;
        let lineage = |tokens: u64| tokens * 4 + tokens / 16 * 8;
        assert_eq!(store.get(a).unwrap().state_bytes(), want + lineage(1_600));
        assert_eq!(store.get(b).unwrap().state_bytes(), want + lineage(78_592));
    }

    /// A 27B state is one GDN cell and the 4-bit window (Splash
    /// `CompositeStateLayout::cachedBytes`); the store adds its lineage
    /// vectors (`state_bytes_count_the_lineage`).
    /// Mutation WB1 (the window counts bf16 rows) → red.
    #[test]
    fn state_bytes_27b_geometry() {
        let target = crate::dflash2_decode::tests::qwen38_27b_cfg();
        let draft = mlx_core::models::qwen3_5::dflash2::dflash2_config_with_context(5120, 2048);
        assert_eq!(target.recurrent_state_bytes(), 153_944_064);
        assert_eq!(DraftContextWindow::bytes(5120, 2048), 5_898_240);
        assert_eq!(anchor_bytes(&target, Some(&draft)), 159_842_304);
        assert_eq!(anchor_bytes(&target, None), 153_944_064);
    }
}
