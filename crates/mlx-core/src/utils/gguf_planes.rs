//! The MDGG0001 planes plan of a GGUF load (Splash 1.6.1 d8af1054
//! runtime/model/GgufPreparation.cpp, runtime/ops/KernelSelection.cpp;
//! Apache-2.0, see THIRD_PARTY_NOTICES): which tensors also get Splash's
//! weight planes, and the kernel, K splits, pass and walk each 8-row call runs,
//! decided from the header and the device alone.
//!
//! The plan covers only what was measured: the Qwen3.8-27B shapes (hidden
//! 5120, 64 trunk blocks, FFN 17408, mixer width 6144), the trunk's MLP,
//! GDN out and attention o projections, and per format and role only the
//! kernels measured faster than the Tiled64 route on a 40-core M5 Max. A
//! device with fewer cores, or whose ledger budget (under the configured
//! memory cap) cannot hold the weights, the planes and one lane at the
//! trained window, plans nothing. A load plans only with a DFlash2 draft (the
//! verify the planes serve), never for a CLEF decision model.
//!
//! The plan is made for one lane (8 rows) and kept for 16 / 24 / 32 rows.
//! A load sums the split-K partials in Tiled64's order (the product walk):
//! the planes give the Tiled64 route's bits in both activations modes, so the
//! plan adds nothing to the state store identity. Splash's spread walk stays
//! a plan the tests reach.

use std::collections::HashMap;
use std::fmt::Write as _;

use napi::{Error, Result};

use sha2::{Digest, Sha256};

use crate::array::{DType, MxArray};
use crate::engine::memory_plan::{Margin, hard_budget_bytes};
use crate::utils::gguf::{GgufFile, GgufTensorInfo, GgufTensorType};

pub const FMT_Q4K: u32 = 0;
pub const FMT_IQ4XS: u32 = 1;
pub const FMT_IQ4NL: u32 = 2;
pub const FMT_Q5K: u32 = 3;
pub const FMT_Q6K: u32 = 4;
pub const FMT_Q3K: u32 = 5;
pub const FMT_Q8_0: u32 = 6;
pub const FMT_IQ3S: u32 = 7;

const ARCHITECTURE: &str = "qwen35";
const HIDDEN: u32 = 5120;
const FFN: u32 = 17408;
const MIXER: u32 = 6144;
const TRUNK_BLOCKS: u32 = 64;
pub const TILE_ROWS: u32 = 8;
/// One lane's bytes besides its KV that the floor keeps: the DFlash2 draft
/// (3.85 GB on disk), the lane's GDN cells, ring and window, the verify
/// transients and the plan's pipeline and runtime reserves.
const LANE_RESERVE_BYTES: u64 = 8 << 30;
/// The device class the plan's tables were measured on.
const MIN_CORES: u32 = 40;
/// sha256 of the planes route's sources, oldest first: everything under
/// `crates/mlx-sys/src/metal/splash_gguf` (its compile flags included) and
/// `crates/mlx-sys/src/metal/mlx_gguf_planes.{h,cpp}`. A test fails while the last
/// entry is not the sources' hash: append the new hash, which bumps
/// [`ROUTE_VERSION`], so stored states never restore across two routes.
pub const ROUTE_SOURCES: [&str; 2] = [
    "65d35fd2f6cc9125e05d69643792ae77bb71e1d5f2957b977776d86a2989a1bf",
    "e7febe55a349869eee89ce4fa40a2091fb8946e265eaad30fca35c451d7dfd45",
];
/// Hashed into the identity.
pub const ROUTE_VERSION: u32 = ROUTE_SOURCES.len() as u32;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PlanesDevice {
    /// Metal, an Apple10 GPU and tensor ops.
    pub planes: bool,
    pub cores: u32,
    /// Metal's recommended working set.
    pub working_set_bytes: u64,
    /// The load's configured `max_memory_bytes`: it only lowers the ledger
    /// budget.
    pub max_memory_bytes: Option<u64>,
}

impl PlanesDevice {
    pub fn this(max_memory_bytes: Option<u64>) -> Self {
        // SAFETY: plain queries that catch internally.
        let (planes, cores) = unsafe {
            (
                mlx_sys::mlx_gguf_planes_available(),
                mlx_sys::mlx_gpu_reported_core_count(),
            )
        };
        Self {
            planes,
            // Splash's DeviceCapabilities fallback when the IORegistry publishes no count.
            cores: u32::try_from(cores).ok().filter(|&c| c > 0).unwrap_or(32),
            working_set_bytes: crate::engine::memory_plan::recommended_working_set().unwrap_or(0),
            max_memory_bytes,
        }
    }
}

/// The order the planes' split-K partials sum in.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Walk {
    /// Tiled64's order: the planes route gives the Tiled64 route's bits.
    #[default]
    Product,
    /// Splash's spread walk, where the plan's law spreads.
    Spread,
}

/// What a load adds to the header and device for its plan.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PlanesLoad {
    /// The load installs a DFlash2 draft.
    pub draft: bool,
    pub clef: bool,
    /// GGUF files of the main checkpoint.
    pub files: usize,
    pub walk: Walk,
}

impl PlanesLoad {
    /// A load's planes inputs, in both activations modes on the product
    /// walk: the planes give the Tiled64 route's bits, so a state written
    /// under either mode restores under the other.
    pub fn of_load(draft: bool, clef: bool, files: usize) -> Self {
        Self {
            draft,
            clef,
            files,
            walk: Walk::Product,
        }
    }
}

/// A projection's place in the trunk block.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Role {
    /// One merged `[2 x FFN, HIDDEN]` tensor of a same-format gate and up.
    GateUp,
    Gate,
    Up,
    Down,
    /// GDN `ssm_out`.
    Out,
    /// Attention `attn_output`.
    O,
}

/// The decode kernel of a planned tensor at 8 / 16 / 32 rows.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Kernel {
    /// `gguf_decode_<f>_m<r>_a`.
    Plain,
    /// `_r`: plus the residual.
    Residual,
    /// `_g`: swiglu of the gate output and this up projection.
    Gate,
    /// `_gate_up`: both halves of a merged tensor and their swiglu in one pass.
    GateUp,
}

impl Kernel {
    fn name(self) -> &'static str {
        match self {
            Kernel::Plain => "a",
            Kernel::Residual => "r",
            Kernel::Gate => "g",
            Kernel::GateUp => "gate_up",
        }
    }

    /// `mlx_gguf_planes_prepare` kind.
    pub fn prepare_kind(self) -> u32 {
        match self {
            Kernel::Plain => 0,
            Kernel::Residual => 1,
            Kernel::Gate => 2,
            Kernel::GateUp => 3,
        }
    }
}

/// One planes array: the GGUF tensors whose rows it holds (row offset each),
/// its format and shape, and how its 8-row call runs.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PlanesTensor {
    /// The import map key of the planes array.
    pub key: String,
    pub layer: u32,
    pub sources: Vec<(String, u32)>,
    pub format: u32,
    pub rows: u32,
    pub k: u32,
    pub role: Role,
    pub kernel: Kernel,
    pub splits: u32,
    pub one_pass: bool,
    pub walk: bool,
    pub tile: u32,
    pub bytes: u64,
}

impl PlanesTensor {
    pub fn line(&self) -> String {
        let mut s = format!(
            "{} fmt={} rows={} k={} role={:?} kernel={} splits={} one_pass={} walk={} tile={}",
            self.key,
            self.format,
            self.rows,
            self.k,
            self.role,
            self.kernel.name(),
            self.splits,
            u8::from(self.one_pass),
            u8::from(self.walk),
            self.tile
        );
        for (name, row0) in &self.sources {
            let _ = write!(s, " {name}@{row0}");
        }
        s
    }
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct PlanesPlan {
    pub tensors: Vec<PlanesTensor>,
    pub walk: Walk,
    /// Why the load plans nothing, or why a trunk projection stays off the
    /// planes: `(what, reason)`.
    pub left_out: Vec<(String, &'static str)>,
}

impl PlanesPlan {
    pub fn bytes(&self) -> u64 {
        self.tensors.iter().map(|t| t.bytes).sum()
    }

    /// The planes id: a hash of the route version and every planned tensor's
    /// line, empty when nothing is planned.
    pub fn identity(&self) -> String {
        self.identity_at(ROUTE_VERSION)
    }

    pub fn identity_at(&self, version: u32) -> String {
        if self.tensors.is_empty() {
            return String::new();
        }
        let mut lines: Vec<String> = self.tensors.iter().map(PlanesTensor::line).collect();
        lines.sort();
        let mut h = Sha256::new();
        h.update(format!("route {version}\n").as_bytes());
        for line in &lines {
            h.update(line.as_bytes());
            h.update(b"\n");
        }
        let hex: String = h.finalize().iter().map(|b| format!("{b:02x}")).collect();
        format!("planes-route:{hex}")
    }

    /// The part the state store identity takes: the planes id under the
    /// spread walk; nothing under the product walk, whose bits are the
    /// Tiled64 route's.
    pub fn store_identity(&self) -> Option<String> {
        (self.walk == Walk::Spread && !self.tensors.is_empty()).then(|| self.identity())
    }

    pub fn describe(&self) -> String {
        let mut by_role = std::collections::BTreeMap::new();
        for t in &self.tensors {
            *by_role
                .entry((t.role, t.kernel.name(), t.splits))
                .or_insert(0u32) += 1;
        }
        let mut s = format!(
            "GGUF planes: {} tensors, {} bytes, {:?} walk",
            self.tensors.len(),
            self.bytes(),
            self.walk
        );
        for ((role, kernel, splits), n) in by_role {
            let _ = write!(s, "; {role:?} {kernel} splits {splits} x{n}");
        }
        if self.tensors.is_empty()
            && let Some((what, why)) = self.left_out.first()
        {
            let _ = write!(s, "; none: {what}: {why}");
        }
        s
    }

    fn none(what: impl Into<String>, why: &'static str) -> Self {
        Self {
            tensors: Vec::new(),
            walk: Walk::default(),
            left_out: vec![(what.into(), why)],
        }
    }

    /// The plan without every tensor `why` gives a reason for. A gate or up
    /// leaves with its pair partner: one half of a pair never runs.
    fn without(self, why: impl Fn(&PlanesTensor) -> Option<&'static str>) -> Self {
        let mut leaving: Vec<Option<&'static str>> = self.tensors.iter().map(why).collect();
        let pairs_out: Vec<u32> = self
            .tensors
            .iter()
            .zip(&leaving)
            .filter(|(t, why)| why.is_some() && matches!(t.role, Role::Gate | Role::Up))
            .map(|(t, _)| t.layer)
            .collect();
        for (t, why) in self.tensors.iter().zip(&mut leaving) {
            if why.is_none()
                && matches!(t.role, Role::Gate | Role::Up)
                && pairs_out.contains(&t.layer)
            {
                *why = Some("its gate|up partner left the plan");
            }
        }
        let mut out = Self {
            tensors: Vec::new(),
            walk: self.walk,
            left_out: self.left_out,
        };
        for (t, why) in self.tensors.into_iter().zip(leaving) {
            match why {
                Some(why) => out.left_out.push((t.key, why)),
                None => out.tensors.push(t),
            }
        }
        out
    }

    /// The plan with every tensor whose sources the import does not read in
    /// whole 64-row bands (`banded(name)` false) left out.
    pub fn keep_banded(self, banded: impl Fn(&str) -> bool) -> Self {
        self.without(|t| {
            (!t.sources.iter().all(|(name, _)| banded(name))).then_some("not read in 64-row bands")
        })
    }

    /// The plan with every tensor left out whose K split count is not the
    /// Tiled64 route's at its shape on `cores` GPU cores. The product walk
    /// gives the Tiled64 bits only at Tiled64's splits; the lane tier splits
    /// as the 8-row call does, and the planes keep their 8-row splits at 16
    /// and 32 rows, so one count covers alone and waves.
    pub fn keep_tiled_splits(self, cores: u32) -> Self {
        self.without(|t| {
            (tiled_splits(t.rows, t.k, cores) != Some(t.splits))
                .then_some("K splits differ from the Tiled64 route's")
        })
    }
}

/// K splits of the K-quant Tiled64 call of an `[n, k]` weight on `cores`
/// GPU cores; `None` without Metal.
pub fn tiled_splits(n: u32, k: u32, cores: u32) -> Option<u32> {
    let (n, k, cores) = (
        i32::try_from(n).ok()?,
        i32::try_from(k).ok()?,
        i32::try_from(cores).ok()?,
    );
    // SAFETY: pure arithmetic over its arguments.
    let splits = unsafe { mlx_sys::mlx_kquant_tiled_splits(n, k, cores) };
    u32::try_from(splits).ok().filter(|&s| s > 0)
}

fn format_of(ty: GgufTensorType) -> Option<u32> {
    // SAFETY: plain query.
    let f = unsafe { mlx_sys::mlx_gguf_planes_format_of(ty as u32) };
    (f < 8).then_some(f)
}

fn bits16(fmt: u32) -> u32 {
    // SAFETY: plain query.
    unsafe { mlx_sys::mlx_gguf_planes_bits16(fmt) }
}

pub fn planes_bytes(fmt: u32, n: u32, k: u32) -> u64 {
    // SAFETY: plain query; null parts.
    unsafe { mlx_sys::mlx_gguf_planes_bytes(fmt, n.into(), k.into(), std::ptr::null_mut()) }
}

/// Splash's one-lane plan of `[n, k]`; a gate/up pair names both formats.
fn law(n: u32, k: u32, cores: u32, fmt: u32, pair: Option<(u32, u32)>) -> mlx_sys::GgufPlanesPlan {
    let mut out = mlx_sys::GgufPlanesPlan::default();
    let (b16, one, gb, ub) = match pair {
        Some((g, u)) => ((bits16(g) + bits16(u)) / 2, g == u, bits16(g), bits16(u)),
        None => (bits16(fmt), false, 0, 0),
    };
    // SAFETY: `out` is a live struct; `cores` is nonzero, so no device query.
    let ok = unsafe { mlx_sys::mlx_gguf_planes_plan(n, k, b16, cores, one, gb, ub, &mut out) };
    if !ok {
        out.staged = 0;
    }
    out
}

/// The routes measured faster than Tiled64 (8 rows, 40-core M5 Max): the
/// formats of a merged gate|up whose one-pass kernel was, those whose `_a`
/// over both halves was, the split pairs `(gate, up)` whose `_a` + `_g` was,
/// and per residual role the formats whose `_r` was. IQ4_XS gates with a
/// Q5_K or Q3_K up were not faster and stay on Tiled64; Q4_K / IQ4_XS pairs,
/// either way round, were not faster on real tensors.
const MERGED_ONE_PASS: [u32; 3] = [FMT_Q5K, FMT_Q4K, FMT_Q6K];
const MERGED_PLAIN: [u32; 1] = [FMT_IQ4XS];
pub const PAIRS: [(u32, u32); 5] = [
    (FMT_Q4K, FMT_Q5K),
    (FMT_Q6K, FMT_Q5K),
    (FMT_IQ4NL, FMT_Q5K),
    (FMT_Q5K, FMT_IQ4NL),
    (FMT_IQ4NL, FMT_IQ4XS),
];
const DOWN: [u32; 5] = [FMT_Q5K, FMT_IQ4XS, FMT_Q4K, FMT_IQ4NL, FMT_IQ3S];
const OUT: [u32; 2] = [FMT_Q5K, FMT_Q4K];
const O: [u32; 2] = [FMT_Q5K, FMT_IQ4XS];

fn meta_u64(header: &GgufFile, key: &str) -> Option<u64> {
    header.metadata.get(key).and_then(|v| v.as_u64())
}

/// `blk.<i>.<role>.weight` -> `(i, role)`.
fn trunk_name(name: &str) -> Option<(u32, &str)> {
    let rest = name.strip_prefix("blk.")?;
    let (index, rest) = rest.split_once('.')?;
    if index.is_empty() || !index.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    let role = rest.strip_suffix(".weight")?;
    Some((index.parse().ok()?, role))
}

fn fits(t: &GgufTensorInfo, n: u32, k: u32) -> bool {
    shape(t) == Some((n, k))
}

/// `[n, k]` of a 2-D tensor.
fn shape(t: &GgufTensorInfo) -> Option<(u32, u32)> {
    match t.dims.as_slice() {
        [k, n] => Some((u32::try_from(*n).ok()?, u32::try_from(*k).ok()?)),
        _ => None,
    }
}

/// One lane's int8 K/V bytes at `tokens`: K and V of every full-attention
/// layer, one byte per value and an f16 scale per head.
fn lane_kv_bytes(header: &GgufFile, tokens: u64) -> Option<u64> {
    let blocks = meta_u64(header, "qwen35.block_count")?;
    let mtp = meta_u64(header, "qwen35.nextn_predict_layers").unwrap_or(0);
    let interval = meta_u64(header, "qwen35.full_attention_interval")?.max(1);
    let kv_heads = meta_u64(header, "qwen35.attention.head_count_kv")?;
    let key = meta_u64(header, "qwen35.attention.key_length")?;
    let value = meta_u64(header, "qwen35.attention.value_length")?;
    let layers = blocks.saturating_sub(mtp) / interval;
    Some(tokens * layers * kv_heads * (key + value + 4))
}

fn tensor(
    key: String,
    layer: u32,
    sources: Vec<(String, u32)>,
    (format, rows, k): (u32, u32, u32),
    role: Role,
    kernel: Kernel,
    law: mlx_sys::GgufPlanesPlan,
) -> PlanesTensor {
    PlanesTensor {
        key,
        layer,
        sources,
        format,
        rows,
        k,
        role,
        kernel,
        splits: law.splits,
        one_pass: law.one_pass == 1,
        walk: law.spread == 1,
        tile: TILE_ROWS,
        bytes: planes_bytes(format, rows, k),
    }
}

/// A layer's gate and up: one merged planes tensor of a same-format pair,
/// else one each.
fn plan_mlp(
    plan: &mut PlanesPlan,
    layer: u32,
    stem: &str,
    g: &GgufTensorInfo,
    u: &GgufTensorInfo,
    cores: u32,
) {
    let (Some(gf), Some(uf)) = (format_of(g.tensor_type), format_of(u.tensor_type)) else {
        plan.left_out
            .push((format!("{stem}.ffn_gate|up"), "no planes format"));
        return;
    };
    if gf == uf {
        let key = format!("{stem}.ffn_gate_up.planes");
        let sources = vec![(g.name.clone(), 0), (u.name.clone(), FFN)];
        let shape = (gf, 2 * FFN, HIDDEN);
        let pair = law(FFN, HIDDEN, cores, gf, Some((gf, uf)));
        if pair.staged == 1 && pair.one_pass == 1 && MERGED_ONE_PASS.contains(&gf) {
            plan.tensors.push(tensor(
                key,
                layer,
                sources,
                shape,
                Role::GateUp,
                Kernel::GateUp,
                pair,
            ));
            return;
        }
        let whole = law(2 * FFN, HIDDEN, cores, gf, None);
        if whole.staged == 1 && MERGED_PLAIN.contains(&gf) {
            plan.tensors.push(tensor(
                key,
                layer,
                sources,
                shape,
                Role::GateUp,
                Kernel::Plain,
                whole,
            ));
        } else {
            plan.left_out
                .push((key, "not a faster route on this device"));
        }
        return;
    }
    let pair = law(FFN, HIDDEN, cores, gf, Some((gf, uf)));
    if pair.staged != 1 || !PAIRS.contains(&(gf, uf)) {
        plan.left_out.push((
            format!("{stem}.ffn_gate|up"),
            "not a faster route on this device",
        ));
        return;
    }
    plan.tensors.push(tensor(
        format!("{stem}.ffn_gate.planes"),
        layer,
        vec![(g.name.clone(), 0)],
        (gf, FFN, HIDDEN),
        Role::Gate,
        Kernel::Plain,
        pair,
    ));
    plan.tensors.push(tensor(
        format!("{stem}.ffn_up.planes"),
        layer,
        vec![(u.name.clone(), 0)],
        (uf, FFN, HIDDEN),
        Role::Up,
        Kernel::Gate,
        pair,
    ));
}

/// The plan of `header` on `device`. Pure: the same header and device give
/// the same plan.
pub fn plan_planes(header: &GgufFile, device: &PlanesDevice) -> PlanesPlan {
    let arch = header
        .metadata
        .get("general.architecture")
        .and_then(|v| v.as_str());
    if arch != Some(ARCHITECTURE) {
        return PlanesPlan::none("general.architecture", "not qwen35");
    }
    let blocks = meta_u64(header, "qwen35.block_count").unwrap_or(0);
    let mtp = meta_u64(header, "qwen35.nextn_predict_layers").unwrap_or(0);
    let trunk = blocks.saturating_sub(mtp);
    if meta_u64(header, "qwen35.embedding_length") != Some(HIDDEN.into())
        || meta_u64(header, "qwen35.feed_forward_length") != Some(FFN.into())
        || trunk != u64::from(TRUNK_BLOCKS)
    {
        return PlanesPlan::none("shape", "not the measured 27B shapes");
    }
    if !device.planes || device.cores == 0 {
        return PlanesPlan::none("device", "no Apple10 GPU with tensor ops");
    }
    if device.cores < MIN_CORES {
        return PlanesPlan::none(
            format!("device of {} GPU cores", device.cores),
            "fewer cores than the measured device class",
        );
    }
    let mut by_layer: Vec<HashMap<&str, &GgufTensorInfo>> =
        (0..TRUNK_BLOCKS).map(|_| Default::default()).collect();
    for t in &header.tensors {
        if let Some((layer, role)) = trunk_name(&t.name)
            && layer < TRUNK_BLOCKS
        {
            by_layer[layer as usize].insert(role, t);
        }
    }
    let mut plan = PlanesPlan {
        walk: Walk::Spread,
        ..PlanesPlan::default()
    };
    let cores = device.cores;
    for (layer, roles) in by_layer.iter().enumerate() {
        let layer = layer as u32;
        let stem = format!("blk.{layer}");
        match (roles.get("ffn_gate"), roles.get("ffn_up")) {
            (Some(g), Some(u)) if fits(g, FFN, HIDDEN) && fits(u, FFN, HIDDEN) => {
                plan_mlp(&mut plan, layer, &stem, g, u, cores);
            }
            (None, None) => {}
            _ => plan
                .left_out
                .push((format!("{stem}.ffn_gate|up"), "not the 27B shape")),
        }
        for (gguf_role, role, n, k, formats) in [
            ("ffn_down", Role::Down, HIDDEN, FFN, &DOWN[..]),
            ("ssm_out", Role::Out, HIDDEN, MIXER, &OUT[..]),
            ("attn_output", Role::O, HIDDEN, MIXER, &O[..]),
        ] {
            let Some(t) = roles.get(gguf_role) else {
                continue;
            };
            let key = format!("{stem}.{gguf_role}.planes");
            let Some(fmt) = format_of(t.tensor_type).filter(|_| fits(t, n, k)) else {
                plan.left_out
                    .push((key, "not a planes tensor of the 27B shape"));
                continue;
            };
            if fmt == FMT_Q8_0 {
                plan.left_out.push((key, "Q8_0 has no Tiled64 bands"));
                continue;
            }
            let single = law(n, k, cores, fmt, None);
            if single.staged == 1 && formats.contains(&fmt) {
                let sources = vec![(t.name.clone(), 0)];
                plan.tensors.push(tensor(
                    key,
                    layer,
                    sources,
                    (fmt, n, k),
                    role,
                    Kernel::Residual,
                    single,
                ));
            } else {
                plan.left_out
                    .push((key, "not a faster route on this device"));
            }
        }
    }
    let trained = meta_u64(header, "qwen35.context_length").unwrap_or(0);
    let weights: u64 = header
        .tensors
        .iter()
        .map(|t| t.data_size().unwrap_or(u64::MAX))
        .fold(0u64, u64::saturating_add);
    let floor = weights
        .saturating_add(plan.bytes())
        .saturating_add(lane_kv_bytes(header, trained).unwrap_or(u64::MAX))
        .saturating_add(LANE_RESERVE_BYTES);
    let budget = hard_budget_bytes(
        device.working_set_bytes,
        device.max_memory_bytes,
        Margin::Ledger,
    );
    if budget < floor {
        return PlanesPlan::none(
            format!("ledger budget {budget} below the floor {floor}"),
            "weights, planes and one lane at the trained window",
        );
    }
    plan
}

/// A load's planes line: logged, and kept for a test to read back.
pub fn load_line(line: String) {
    tracing::info!("{line}");
    #[cfg(any(test, feature = "test-hooks"))]
    LOAD_LINES
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .push(line);
}

#[cfg(any(test, feature = "test-hooks"))]
#[allow(dead_code)]
pub static LOAD_LINES: std::sync::Mutex<Vec<String>> = std::sync::Mutex::new(Vec::new());

/// The plan a load of `header` makes on `device`: [`plan_planes`] when the
/// load has a DFlash2 draft, is not CLEF and reads one GGUF file whose
/// tensor data is 4-byte aligned (the planes writer's band offsets), every
/// tensor on `load`'s walk; on the product walk only the tensors at the
/// Tiled64 route's K splits ([`PlanesPlan::keep_tiled_splits`]).
pub fn plan_for_load(header: &GgufFile, device: &PlanesDevice, load: &PlanesLoad) -> PlanesPlan {
    if !load.draft {
        return PlanesPlan::none("load", "no DFlash2 draft");
    }
    if load.clef {
        return PlanesPlan::none("load", "a CLEF decision model");
    }
    if load.files != 1 {
        return PlanesPlan::none("load", "a split GGUF");
    }
    if !header.alignment.is_multiple_of(4) {
        return PlanesPlan::none("load", "tensor data not 4-byte aligned");
    }
    let mut plan = plan_planes(header, device);
    plan.walk = load.walk;
    if load.walk == Walk::Product {
        for t in &mut plan.tensors {
            t.walk = false;
        }
        plan = plan.keep_tiled_splits(device.cores);
    }
    plan
}

/// The plan with every tensor whose pipelines this device refuses left out.
pub fn prepare_planes(plan: PlanesPlan) -> PlanesPlan {
    plan.without(|t| {
        let fmts = [t.format];
        // SAFETY: one format in `fmts`.
        let built =
            unsafe { mlx_sys::mlx_gguf_planes_prepare(t.kernel.prepare_kind(), fmts.as_ptr(), 1) };
        (!built).then_some("pipeline refused")
    })
}

/// Rows `[row0, row0 + rows)` of an `n_total x k` tensor of `fmt` whose
/// native GGUF rows sit in `staging` from byte `src_offset`, repacked into
/// the tensor's planes `dst`; returns the lazy array sharing `dst`'s buffer.
#[allow(clippy::too_many_arguments)]
pub fn repack_band(
    staging: &MxArray,
    src_offset: u64,
    fmt: u32,
    k: u32,
    n_total: u32,
    row0: u32,
    rows: u32,
    dst: &MxArray,
) -> Result<MxArray> {
    let mut out: *mut mlx_sys::mlx_array = std::ptr::null_mut();
    let mut err = [0 as std::ffi::c_char; 512];
    // SAFETY: live handles; `err` is writable for its length.
    let rc = unsafe {
        mlx_sys::mlx_gguf_planes_repack_band(
            staging.as_raw_ptr(),
            src_offset,
            fmt,
            k,
            n_total,
            row0,
            rows,
            dst.as_raw_ptr(),
            &mut out,
            err.as_mut_ptr(),
            err.len(),
        )
    };
    if rc != 0 {
        // SAFETY: the callee leaves a NUL-terminated message.
        let msg = unsafe { std::ffi::CStr::from_ptr(err.as_ptr()) };
        return Err(Error::from_reason(msg.to_string_lossy().into_owned()));
    }
    MxArray::from_handle(out, "gguf planes band")
}

struct PlanesDst {
    key: String,
    format: u32,
    rows: u32,
    k: u32,
    array: MxArray,
    bands_left: usize,
}

/// The import's second writer: every band of a planned tensor, read once into
/// the staging ring for its Tiled64 arrays, is also repacked into the planes
/// array of the plan, at the tensor's row offset there.
pub struct PlanesWriter {
    dsts: Vec<PlanesDst>,
    /// Header tensor index -> (planes array, row offset).
    of_tensor: HashMap<usize, (usize, u32)>,
}

impl PlanesWriter {
    /// `tiled(i)`: tensor `i` is read in whole 64-row bands; `bands[i]`: its
    /// band count.
    pub fn new(
        header: &GgufFile,
        plan: &PlanesPlan,
        tiled: impl Fn(usize) -> bool,
        bands: &[usize],
    ) -> Result<Self> {
        let index: HashMap<&str, usize> = header
            .tensors
            .iter()
            .enumerate()
            .map(|(i, t)| (t.name.as_str(), i))
            .collect();
        let mut dsts = Vec::new();
        let mut of_tensor = HashMap::new();
        for t in &plan.tensors {
            let (array, _, _) = MxArray::alloc_uninit(&[t.bytes as i64], DType::Uint8)?;
            let mut bands_left = 0;
            for (name, row0) in &t.sources {
                let &i = index.get(name.as_str()).ok_or_else(|| {
                    Error::from_reason(format!("planned tensor {name} is not in the GGUF"))
                })?;
                if !tiled(i) {
                    return Err(Error::from_reason(format!(
                        "planned tensor {name} is not read in 64-row bands"
                    )));
                }
                if of_tensor.insert(i, (dsts.len(), *row0)).is_some() {
                    return Err(Error::from_reason(format!("{name} is planned twice")));
                }
                bands_left += bands[i];
            }
            dsts.push(PlanesDst {
                key: t.key.clone(),
                format: t.format,
                rows: t.rows,
                k: t.k,
                array,
                bands_left,
            });
        }
        Ok(Self { dsts, of_tensor })
    }

    /// The band `[row0, row0 + rows)` of header tensor `tensor` at byte
    /// `src_off` of `staging`; the encoded array when the tensor is planned.
    pub fn band(
        &mut self,
        staging: &MxArray,
        tensor: usize,
        src_off: usize,
        row0: usize,
        rows: usize,
    ) -> Result<Option<MxArray>> {
        let Some(&(i, offset)) = self.of_tensor.get(&tensor) else {
            return Ok(None);
        };
        let d = &mut self.dsts[i];
        let u32_of = |v: usize| {
            u32::try_from(v).map_err(|_| Error::from_reason(format!("{}: {v} past 32 bits", d.key)))
        };
        let (row0, rows) = (u32_of(row0)?, u32_of(rows)?);
        let next = repack_band(
            staging,
            src_off as u64,
            d.format,
            d.k,
            d.rows,
            offset + row0,
            rows,
            &d.array,
        )?;
        d.array = next.clone();
        d.bands_left -= 1;
        Ok(Some(next))
    }

    /// `(key, planes)` of every planned tensor, each fully written.
    pub fn finish(self) -> Result<Vec<(String, MxArray)>> {
        self.dsts
            .into_iter()
            .map(|d| {
                if d.bands_left != 0 {
                    return Err(Error::from_reason(format!(
                        "{}: {} bands not written",
                        d.key, d.bands_left
                    )));
                }
                Ok((d.key, d.array))
            })
            .collect()
    }
}

/// The 27B UD-Q4_K_XL header from `testdata/gguf_planes/q4kxl.header.txt`.
#[cfg(any(test, feature = "test-hooks"))]
#[allow(dead_code)]
#[cfg_attr(not(test), allow(clippy::unwrap_used, clippy::expect_used))]
#[doc(hidden)]
pub fn fixture_header() -> GgufFile {
    use crate::utils::gguf::GgufMetaValue;
    let text = include_str!("testdata/gguf_planes/q4kxl.header.txt");
    let mut metadata = std::collections::HashMap::new();
    let mut tensors = Vec::new();
    for line in text.lines() {
        let fields: Vec<&str> = line.split(' ').collect();
        match fields.as_slice() {
            ["KV", key, value] => {
                let parsed = if let Ok(v) = value.parse::<u64>() {
                    GgufMetaValue::Uint64(v)
                } else if let Ok(v) = value.parse::<f32>() {
                    GgufMetaValue::Float32(v)
                } else {
                    GgufMetaValue::String((*value).to_string())
                };
                metadata.insert((*key).to_string(), parsed);
            }
            ["T", name, ty, dims, offset] => {
                let tensor_type = match *ty {
                    "F32" => GgufTensorType::F32,
                    "Q3_K" => GgufTensorType::Q3K,
                    "Q4_K" => GgufTensorType::Q4K,
                    "Q5_K" => GgufTensorType::Q5K,
                    "Q6_K" => GgufTensorType::Q6K,
                    "Q8_0" => GgufTensorType::Q8_0,
                    "IQ4_XS" => GgufTensorType::IQ4XS,
                    "IQ4_NL" => GgufTensorType::IQ4NL,
                    "IQ3_S" => GgufTensorType::IQ3S,
                    other => panic!("fixture type {other}"),
                };
                let dims: Vec<u64> = dims.split('x').map(|d| d.parse().unwrap()).collect();
                tensors.push(GgufTensorInfo {
                    name: (*name).to_string(),
                    n_dims: dims.len() as u32,
                    dims,
                    tensor_type,
                    offset: offset.parse().unwrap(),
                });
            }
            _ => {}
        }
    }
    GgufFile {
        version: 3,
        tensor_count: tensors.len() as u64,
        metadata,
        tensors,
        alignment: 32,
        data_offset: 0,
    }
}
