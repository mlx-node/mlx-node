use std::collections::{BTreeMap, BTreeSet};
use std::fmt;

/// Cache element type used for physical KV storage.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum KVCacheDType {
    Float16,
    BFloat16,
    Int8,
}

/// Physical cache layout. Layers with equal layouts can share a cache group.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct KVCachePhysicalLayout {
    pub block_size: u32,
    pub num_kv_heads: u32,
    pub head_size: u32,
    pub cache_dtype: KVCacheDType,
}

impl KVCachePhysicalLayout {
    pub fn new(
        block_size: u32,
        num_kv_heads: u32,
        head_size: u32,
        cache_dtype: KVCacheDType,
    ) -> Self {
        Self {
            block_size,
            num_kv_heads,
            head_size,
            cache_dtype,
        }
    }

    pub fn is_valid(&self) -> bool {
        self.block_size > 0 && self.num_kv_heads > 0 && self.head_size > 0
    }
}

/// Attention behavior that determines KV admission pressure.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum AttentionKind {
    Full,
    SlidingWindow { sliding_window: u32 },
}

impl AttentionKind {
    pub fn full_attention_max_blocks(
        max_model_len: u32,
        block_size: u32,
    ) -> Result<u32, KVCacheSpecError> {
        if block_size == 0 {
            return Err(KVCacheSpecError::InvalidBlockSize { block_size });
        }
        Ok(div_ceil(max_model_len, block_size))
    }

    /// vLLM-style admission bound for sliding-window layers.
    ///
    /// A chunk can attend to the previous `sliding_window - 1` tokens plus the
    /// new chunk. The token bound is capped by `max_model_len`, rounded up to
    /// blocks, then one extra block is admitted for the trailing partial block.
    pub fn sliding_window_max_admission_blocks(
        sliding_window: u32,
        max_model_len: u32,
        max_chunk: u32,
        block_size: u32,
    ) -> Result<u32, KVCacheSpecError> {
        if block_size == 0 {
            return Err(KVCacheSpecError::InvalidBlockSize { block_size });
        }
        if sliding_window == 0 {
            return Err(KVCacheSpecError::InvalidSlidingWindow { sliding_window });
        }
        let uncapped = sliding_window.saturating_sub(1).saturating_add(max_chunk);
        let admitted_tokens = uncapped.min(max_model_len);
        Ok(div_ceil(admitted_tokens, block_size).saturating_add(1))
    }

    pub fn max_admission_blocks(
        self,
        max_model_len: u32,
        max_chunk: u32,
        block_size: u32,
    ) -> Result<u32, KVCacheSpecError> {
        match self {
            Self::Full => Self::full_attention_max_blocks(max_model_len, block_size),
            Self::SlidingWindow { sliding_window } => Self::sliding_window_max_admission_blocks(
                sliding_window,
                max_model_len,
                max_chunk,
                block_size,
            ),
        }
    }
}

/// Model-independent per-layer KV cache requirements.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LayerKVCacheSpec {
    pub layer_index: usize,
    pub attention_kind: AttentionKind,
    pub physical_layout: KVCachePhysicalLayout,
    /// `Some(anchor)` means this logical layer reuses the anchor layer's
    /// physical KV cache and should not allocate a second cache of its own.
    pub shared_kv_anchor: Option<usize>,
}

impl LayerKVCacheSpec {
    pub fn new(
        layer_index: usize,
        attention_kind: AttentionKind,
        physical_layout: KVCachePhysicalLayout,
    ) -> Self {
        Self {
            layer_index,
            attention_kind,
            physical_layout,
            shared_kv_anchor: None,
        }
    }

    pub fn full(layer_index: usize, physical_layout: KVCachePhysicalLayout) -> Self {
        Self::new(layer_index, AttentionKind::Full, physical_layout)
    }

    pub fn sliding_window(
        layer_index: usize,
        sliding_window: u32,
        physical_layout: KVCachePhysicalLayout,
    ) -> Self {
        Self::new(
            layer_index,
            AttentionKind::SlidingWindow { sliding_window },
            physical_layout,
        )
    }

    pub fn shared_with_anchor(mut self, anchor_layer_index: usize) -> Self {
        self.shared_kv_anchor = Some(anchor_layer_index);
        self
    }

    pub fn physical_layer_index(&self) -> usize {
        self.shared_kv_anchor.unwrap_or(self.layer_index)
    }

    fn is_physical_layout_compatible_with(&self, other: &Self) -> bool {
        self.physical_layout == other.physical_layout
    }

    pub fn max_admission_blocks(
        &self,
        max_model_len: u32,
        max_chunk: u32,
    ) -> Result<u32, KVCacheSpecError> {
        self.attention_kind.max_admission_blocks(
            max_model_len,
            max_chunk,
            self.physical_layout.block_size,
        )
    }
}

/// A group of layers that can be served by a compatible physical cache pool.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct KVCacheGroup {
    pub group_id: usize,
    pub attention_kind: AttentionKind,
    pub physical_layout: KVCachePhysicalLayout,
    pub layer_indices: Vec<usize>,
    /// Logical layers with `shared_kv_anchor` are omitted here because their
    /// anchor layer owns the physical KV storage.
    pub physical_layer_indices: Vec<usize>,
    pub max_admission_blocks: u32,
}

/// Model-neutral per-layer route into a grouped KV cache.
///
/// This is the stable boundary model code should consume after declaring
/// `LayerKVCacheSpec`s: it resolves logical layer index, group id, physical
/// storage owner, and the owner's ordinal inside the group. Shared-KV aliases
/// map to their anchor's physical layer and ordinal.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LayerKVCacheRoute {
    pub layer_index: usize,
    pub group_id: usize,
    pub attention_kind: AttentionKind,
    pub physical_layout: KVCachePhysicalLayout,
    pub physical_layer_index: usize,
    pub physical_layer_ordinal: usize,
    pub shared_kv_anchor: Option<usize>,
}

/// Runtime owner for the cache manager assigned to each compatible KV group.
///
/// Models declare [`LayerKVCacheSpec`]s, build one manager per resulting
/// [`KVCacheGroup`], and then route every logical layer through this object.
/// Keeping the group metadata, routes, and managers together prevents model
/// implementations from silently deriving a second, divergent layer map.
pub struct KVCacheCoordinator<M> {
    groups: Vec<KVCacheGroup>,
    routes: Vec<LayerKVCacheRoute>,
    managers: Vec<M>,
}

impl<M> KVCacheCoordinator<M> {
    pub fn from_groups(
        specs: &[LayerKVCacheSpec],
        groups: Vec<KVCacheGroup>,
        managers: Vec<M>,
    ) -> Result<Self, KVCacheCoordinatorError> {
        if groups.len() != managers.len() {
            return Err(KVCacheCoordinatorError::ManagerCountMismatch {
                group_count: groups.len(),
                manager_count: managers.len(),
            });
        }
        for (expected_group_id, group) in groups.iter().enumerate() {
            if group.group_id != expected_group_id {
                return Err(KVCacheCoordinatorError::NonContiguousGroupId {
                    expected_group_id,
                    actual_group_id: group.group_id,
                });
            }
        }
        let by_layer: BTreeMap<usize, &LayerKVCacheSpec> =
            specs.iter().map(|spec| (spec.layer_index, spec)).collect();
        let mut assigned_layers = BTreeSet::new();
        for group in &groups {
            let mut expected_physical_layers = Vec::new();
            for &layer_index in &group.layer_indices {
                let spec = by_layer.get(&layer_index).ok_or(
                    KVCacheCoordinatorError::UnknownGroupLayer {
                        group_id: group.group_id,
                        layer_index,
                    },
                )?;
                if !assigned_layers.insert(layer_index) {
                    return Err(KVCacheCoordinatorError::DuplicateLayerAssignment { layer_index });
                }
                if spec.attention_kind != group.attention_kind
                    || spec.physical_layout != group.physical_layout
                {
                    return Err(KVCacheCoordinatorError::IncompatibleGroupLayer {
                        group_id: group.group_id,
                        layer_index,
                    });
                }
                if spec.shared_kv_anchor.is_none() {
                    expected_physical_layers.push(layer_index);
                }
            }
            if group.physical_layer_indices != expected_physical_layers {
                return Err(KVCacheCoordinatorError::PhysicalLayerMembershipMismatch {
                    group_id: group.group_id,
                });
            }
        }
        if let Some(missing) = specs
            .iter()
            .find(|spec| !assigned_layers.contains(&spec.layer_index))
        {
            return Err(KVCacheCoordinatorError::MissingLayerAssignment {
                layer_index: missing.layer_index,
            });
        }
        let routes = derive_layer_kv_cache_routes_from_groups(specs, &groups)?;
        Ok(Self {
            groups,
            routes,
            managers,
        })
    }

    pub fn groups(&self) -> &[KVCacheGroup] {
        &self.groups
    }

    pub fn routes(&self) -> &[LayerKVCacheRoute] {
        &self.routes
    }

    pub fn manager(&self, group_id: usize) -> Option<&M> {
        self.managers.get(group_id)
    }

    pub fn manager_mut(&mut self, group_id: usize) -> Option<&mut M> {
        self.managers.get_mut(group_id)
    }

    pub fn route_for_layer(&self, layer_index: usize) -> Option<&LayerKVCacheRoute> {
        self.routes
            .binary_search_by_key(&layer_index, |route| route.layer_index)
            .ok()
            .map(|index| &self.routes[index])
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum KVCacheCoordinatorError {
    Spec(KVCacheSpecError),
    ManagerCountMismatch {
        group_count: usize,
        manager_count: usize,
    },
    NonContiguousGroupId {
        expected_group_id: usize,
        actual_group_id: usize,
    },
    UnknownGroupLayer {
        group_id: usize,
        layer_index: usize,
    },
    DuplicateLayerAssignment {
        layer_index: usize,
    },
    MissingLayerAssignment {
        layer_index: usize,
    },
    IncompatibleGroupLayer {
        group_id: usize,
        layer_index: usize,
    },
    PhysicalLayerMembershipMismatch {
        group_id: usize,
    },
}

impl fmt::Display for KVCacheCoordinatorError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Spec(error) => write!(f, "invalid KV cache coordinator specs: {error}"),
            Self::ManagerCountMismatch {
                group_count,
                manager_count,
            } => write!(
                f,
                "KV cache coordinator has {group_count} groups but {manager_count} managers"
            ),
            Self::NonContiguousGroupId {
                expected_group_id,
                actual_group_id,
            } => write!(
                f,
                "KV cache coordinator expected group id {expected_group_id}, got {actual_group_id}"
            ),
            Self::UnknownGroupLayer {
                group_id,
                layer_index,
            } => write!(
                f,
                "KV cache group {group_id} references unknown layer {layer_index}"
            ),
            Self::DuplicateLayerAssignment { layer_index } => write!(
                f,
                "KV cache layer {layer_index} is assigned to more than one group"
            ),
            Self::MissingLayerAssignment { layer_index } => write!(
                f,
                "KV cache layer {layer_index} is not assigned to a runtime group"
            ),
            Self::IncompatibleGroupLayer {
                group_id,
                layer_index,
            } => write!(
                f,
                "KV cache layer {layer_index} is incompatible with group {group_id}"
            ),
            Self::PhysicalLayerMembershipMismatch { group_id } => write!(
                f,
                "KV cache group {group_id} physical-layer membership does not match its specs"
            ),
        }
    }
}

impl std::error::Error for KVCacheCoordinatorError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Spec(error) => Some(error),
            Self::ManagerCountMismatch { .. }
            | Self::NonContiguousGroupId { .. }
            | Self::UnknownGroupLayer { .. }
            | Self::DuplicateLayerAssignment { .. }
            | Self::MissingLayerAssignment { .. }
            | Self::IncompatibleGroupLayer { .. }
            | Self::PhysicalLayerMembershipMismatch { .. } => None,
        }
    }
}

impl From<KVCacheSpecError> for KVCacheCoordinatorError {
    fn from(error: KVCacheSpecError) -> Self {
        Self::Spec(error)
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum KVCacheSpecError {
    DuplicateLayerIndex {
        layer_index: usize,
    },
    InvalidPhysicalLayout {
        layer_index: usize,
    },
    InvalidBlockSize {
        block_size: u32,
    },
    InvalidSlidingWindow {
        sliding_window: u32,
    },
    MissingSharedKVAnchor {
        layer_index: usize,
        anchor_layer_index: usize,
    },
    SharedKVAnchorIsAlias {
        layer_index: usize,
        anchor_layer_index: usize,
        root_anchor_layer_index: usize,
    },
    SharedKVIncompatible {
        layer_index: usize,
        anchor_layer_index: usize,
    },
    MissingPhysicalLayerOrdinal {
        layer_index: usize,
        physical_layer_index: usize,
    },
    UnknownGroupLayerIndex {
        layer_index: usize,
    },
}

impl fmt::Display for KVCacheSpecError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::DuplicateLayerIndex { layer_index } => {
                write!(f, "duplicate KV cache spec for layer {layer_index}")
            }
            Self::InvalidPhysicalLayout { layer_index } => {
                write!(
                    f,
                    "invalid KV cache physical layout for layer {layer_index}"
                )
            }
            Self::InvalidBlockSize { block_size } => {
                write!(f, "invalid KV cache block_size {block_size}")
            }
            Self::InvalidSlidingWindow { sliding_window } => {
                write!(f, "invalid sliding_window {sliding_window}")
            }
            Self::MissingSharedKVAnchor {
                layer_index,
                anchor_layer_index,
            } => write!(
                f,
                "layer {layer_index} shares KV with missing anchor layer {anchor_layer_index}"
            ),
            Self::SharedKVAnchorIsAlias {
                layer_index,
                anchor_layer_index,
                root_anchor_layer_index,
            } => write!(
                f,
                "layer {layer_index} shares KV with alias layer {anchor_layer_index}; \
                 use root anchor layer {root_anchor_layer_index}"
            ),
            Self::SharedKVIncompatible {
                layer_index,
                anchor_layer_index,
            } => write!(
                f,
                "layer {layer_index} is not KV-cache compatible with shared anchor \
                 layer {anchor_layer_index}"
            ),
            Self::MissingPhysicalLayerOrdinal {
                layer_index,
                physical_layer_index,
            } => write!(
                f,
                "layer {layer_index} maps to physical KV layer {physical_layer_index}, \
                 but that physical layer is not present in its KV group"
            ),
            Self::UnknownGroupLayerIndex { layer_index } => write!(
                f,
                "KV cache group returned layer {layer_index}, which has no spec"
            ),
        }
    }
}

impl std::error::Error for KVCacheSpecError {}

/// Group layer specs by attention behavior and physical layout.
///
/// The returned order is deterministic: groups are sorted by
/// `(attention_kind, physical_layout)`, and each group's layer lists are sorted
/// by layer index.
pub fn group_layer_kv_cache_specs(
    specs: &[LayerKVCacheSpec],
    max_model_len: u32,
    max_chunk: u32,
) -> Result<Vec<KVCacheGroup>, KVCacheSpecError> {
    validate_layer_kv_cache_specs(specs)?;

    let mut groups: BTreeMap<(AttentionKind, KVCachePhysicalLayout), Vec<&LayerKVCacheSpec>> =
        BTreeMap::new();
    for spec in specs {
        groups
            .entry((spec.attention_kind, spec.physical_layout))
            .or_default()
            .push(spec);
    }

    groups
        .into_iter()
        .enumerate()
        .map(
            |(group_id, ((attention_kind, physical_layout), mut layers))| {
                layers.sort_by_key(|spec| spec.layer_index);
                let layer_indices = layers.iter().map(|spec| spec.layer_index).collect();
                let physical_layer_indices = layers
                    .iter()
                    .filter(|spec| spec.shared_kv_anchor.is_none())
                    .map(|spec| spec.layer_index)
                    .collect();
                let max_admission_blocks = attention_kind.max_admission_blocks(
                    max_model_len,
                    max_chunk,
                    physical_layout.block_size,
                )?;

                Ok(KVCacheGroup {
                    group_id,
                    attention_kind,
                    physical_layout,
                    layer_indices,
                    physical_layer_indices,
                    max_admission_blocks,
                })
            },
        )
        .collect()
}

pub fn derive_layer_kv_cache_routes(
    specs: &[LayerKVCacheSpec],
    max_model_len: u32,
    max_chunk: u32,
) -> Result<Vec<LayerKVCacheRoute>, KVCacheSpecError> {
    let groups = group_layer_kv_cache_specs(specs, max_model_len, max_chunk)?;
    derive_layer_kv_cache_routes_from_groups(specs, &groups)
}

pub(crate) fn derive_layer_kv_cache_routes_from_groups(
    specs: &[LayerKVCacheSpec],
    groups: &[KVCacheGroup],
) -> Result<Vec<LayerKVCacheRoute>, KVCacheSpecError> {
    validate_layer_kv_cache_specs(specs)?;

    let by_layer: BTreeMap<usize, &LayerKVCacheSpec> =
        specs.iter().map(|spec| (spec.layer_index, spec)).collect();
    let mut routes: BTreeMap<usize, LayerKVCacheRoute> = BTreeMap::new();

    for group in groups {
        let physical_ordinals: BTreeMap<usize, usize> = group
            .physical_layer_indices
            .iter()
            .copied()
            .enumerate()
            .map(|(ordinal, layer_index)| (layer_index, ordinal))
            .collect();

        for layer_index in &group.layer_indices {
            let spec =
                by_layer
                    .get(layer_index)
                    .ok_or(KVCacheSpecError::UnknownGroupLayerIndex {
                        layer_index: *layer_index,
                    })?;
            let physical_layer_index = spec.physical_layer_index();
            let physical_layer_ordinal = physical_ordinals
                .get(&physical_layer_index)
                .copied()
                .ok_or(KVCacheSpecError::MissingPhysicalLayerOrdinal {
                    layer_index: *layer_index,
                    physical_layer_index,
                })?;

            routes.insert(
                *layer_index,
                LayerKVCacheRoute {
                    layer_index: *layer_index,
                    group_id: group.group_id,
                    attention_kind: group.attention_kind,
                    physical_layout: group.physical_layout,
                    physical_layer_index,
                    physical_layer_ordinal,
                    shared_kv_anchor: spec.shared_kv_anchor,
                },
            );
        }
    }

    Ok(routes.into_values().collect())
}

pub fn validate_layer_kv_cache_specs(specs: &[LayerKVCacheSpec]) -> Result<(), KVCacheSpecError> {
    let mut seen = BTreeSet::new();
    let by_layer: BTreeMap<usize, &LayerKVCacheSpec> =
        specs.iter().map(|spec| (spec.layer_index, spec)).collect();

    for spec in specs {
        if !seen.insert(spec.layer_index) {
            return Err(KVCacheSpecError::DuplicateLayerIndex {
                layer_index: spec.layer_index,
            });
        }
        if !spec.physical_layout.is_valid() {
            return Err(KVCacheSpecError::InvalidPhysicalLayout {
                layer_index: spec.layer_index,
            });
        }
        let Some(anchor_layer_index) = spec.shared_kv_anchor else {
            continue;
        };
        let Some(anchor) = by_layer.get(&anchor_layer_index) else {
            return Err(KVCacheSpecError::MissingSharedKVAnchor {
                layer_index: spec.layer_index,
                anchor_layer_index,
            });
        };
        if let Some(root_anchor_layer_index) = anchor.shared_kv_anchor {
            return Err(KVCacheSpecError::SharedKVAnchorIsAlias {
                layer_index: spec.layer_index,
                anchor_layer_index,
                root_anchor_layer_index,
            });
        }
        if spec.attention_kind != anchor.attention_kind
            || !spec.is_physical_layout_compatible_with(anchor)
        {
            return Err(KVCacheSpecError::SharedKVIncompatible {
                layer_index: spec.layer_index,
                anchor_layer_index,
            });
        }
    }

    Ok(())
}

fn div_ceil(n: u32, d: u32) -> u32 {
    if n == 0 { 0 } else { 1 + (n - 1) / d }
}

// ─── The window-carrying contract ────────────────────────────────────────────

/// How one attention route can express a sliding window.
///
/// This is a property of the ROUTE, supplied by the dispatch site, because that
/// is the fact the route knows and the group does not. Adding a route means
/// adding a variant, and a new variant is a compile error in
/// [`paged_window_for_kind`]'s match rather than a silently window-blind path.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WindowCarrier {
    /// The route hands the window to the kernel as the `sliding_window: i32` FFI
    /// argument, and the kernel derives its own per-query-row lower bound from
    /// it. Take the value from [`PagedWindowSlot::kernel_slot`].
    KernelArgument,
    /// The route builds an explicit boolean mask and hands it to SDPA. Take the
    /// window from [`PagedWindowSlot::mask_window`] and pass it as
    /// `create_causal_mask(seq_len, Some(cached_prefix_len), window)`.
    ExplicitMask,
    /// The route has no way to express a window: no kernel argument, no mask
    /// parameter. Legal for a full-attention group and for nothing else.
    Unsupported,
}

impl WindowCarrier {
    /// Can this route carry a non-zero window at all?
    pub fn can_carry_a_window(self) -> bool {
        match self {
            Self::KernelArgument | Self::ExplicitMask => true,
            Self::Unsupported => false,
        }
    }
}

/// The window argument for ONE admitted attention dispatch.
///
/// Fields are private and there is no `Default`, no public constructor and no
/// `From`. The only way to obtain one is [`paged_window_for_kind`] /
/// [`paged_window_for_group`] / [`admit_paged_dispatch_plan`], each of which
/// derives the window from the group's own [`AttentionKind`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PagedWindowSlot {
    carrier: WindowCarrier,
    /// 0 means full attention. Non-zero only ever came from an
    /// `AttentionKind::SlidingWindow` payload, validated to fit `i32`.
    window: i32,
}

impl PagedWindowSlot {
    /// The value for the kernel's `sliding_window: i32` FFI slot, or `None` when
    /// this dispatch is not a kernel-argument route and therefore has no such
    /// slot to fill.
    pub fn kernel_slot(&self) -> Option<i32> {
        match self.carrier {
            WindowCarrier::KernelArgument => Some(self.window),
            WindowCarrier::ExplicitMask | WindowCarrier::Unsupported => None,
        }
    }

    /// The `window_size` argument for `create_causal_mask`, or `None` when no
    /// mask is needed.
    pub fn mask_window(&self) -> Option<i32> {
        match self.carrier {
            WindowCarrier::ExplicitMask if self.window != 0 => Some(self.window),
            _ => None,
        }
    }

    /// Does this dispatch have a window to lose?
    pub fn is_windowed(&self) -> bool {
        self.window != 0
    }

    /// The route that was admitted.
    pub fn carrier(&self) -> WindowCarrier {
        self.carrier
    }
}

/// Admit ONE dispatch: pair an attention kind with the route that will execute
/// it, or refuse.
///
/// Refuses:
///   * a windowed kind on a route whose [`WindowCarrier`] cannot express a window.
///   * a `SlidingWindow { sliding_window: 0 }` payload.
///   * a window past `i32::MAX` (both the kernel FFI argument and
///     `create_causal_mask` take an `i32`).
pub fn paged_window_for_kind(
    attention_kind: AttentionKind,
    carrier: WindowCarrier,
) -> std::result::Result<PagedWindowSlot, String> {
    let window = match attention_kind {
        AttentionKind::Full => 0,
        AttentionKind::SlidingWindow { sliding_window: 0 } => {
            return Err(
                "paged dispatch: a SlidingWindow { sliding_window: 0 } spec \
                 reached dispatch admission; 0 is the Metal kernel's \"disable the sliding \
                 mask\" sentinel (mlx_paged_ops.cpp:482), so it is full causal attention \
                 and not a window — reject it at config load, where the field has a name"
                    .to_string(),
            );
        }
        AttentionKind::SlidingWindow { sliding_window } => {
            i32::try_from(sliding_window).map_err(|_| {
                format!(
                    "paged dispatch: sliding window {sliding_window} exceeds \
                     i32::MAX ({}), so it cannot reach a dispatch intact; both consumers \
                     take an i32 — the kernel's sliding_window FFI slot, which rejects a \
                     negative (mlx_paged_ops.cpp:483), and create_causal_mask's \
                     window_size, where a negative width masks EVERY key with no error \
                     and returns the uniform mean of all V rows. Reject the window at \
                     config load, where the field has a name",
                    i32::MAX
                )
            })?
        }
    };

    if window != 0 && !carrier.can_carry_a_window() {
        return Err(format!(
            "paged dispatch: a sliding-window group (window {window}) was \
             routed to {carrier:?}, which cannot express a window. Dropping it makes the \
             dispatch attend every position back to 0, including positions already retired \
             to the reserved null block — never-written StorageModePrivate memory. Either \
             give the route a window (kernel sliding_window argument, or \
             create_causal_mask's window_size) and report the matching WindowCarrier, or \
             route the sliding group elsewhere"
        ));
    }

    Ok(PagedWindowSlot { carrier, window })
}

/// [`paged_window_for_kind`] for a [`KVCacheGroup`], attaching group id and
/// layer count to any refusal error.
pub fn paged_window_for_group(
    group: &KVCacheGroup,
    carrier: WindowCarrier,
) -> std::result::Result<PagedWindowSlot, String> {
    paged_window_for_kind(group.attention_kind, carrier).map_err(|e| {
        format!(
            "{e} (group_id {}, {} layers: {:?})",
            group.group_id,
            group.layer_indices.len(),
            group.layer_indices
        )
    })
}

/// Admit EVERY group of one turn against the routes that turn selected, before
/// any of them launches.
///
/// `carriers` is indexed by `group_id` (and position), returning one
/// [`PagedWindowSlot`] per group in `group_id` order.
pub fn admit_paged_dispatch_plan(
    groups: &[KVCacheGroup],
    carriers: &[WindowCarrier],
) -> std::result::Result<Vec<PagedWindowSlot>, String> {
    if groups.is_empty() {
        return Err(
            "paged dispatch: no KV cache groups to admit; a hybrid paged decoder is \
             hybrid by construction and must present its KV cache groups"
                .to_string(),
        );
    }
    if groups.len() != carriers.len() {
        return Err(format!(
            "paged dispatch: {} KV cache group(s) but {} route carrier(s); \
             carriers are indexed by group_id, so a missing entry would leave a group \
             dispatching unadmitted — which is how a sliding group loses its window",
            groups.len(),
            carriers.len()
        ));
    }

    let mut slots = Vec::with_capacity(groups.len());
    for (index, group) in groups.iter().enumerate() {
        if group.group_id != index {
            return Err(format!(
                "paged dispatch: group at position {index} reports group_id \
                 {}; carriers are indexed by group_id and position, so a gap or a \
                 permutation would apply each route to the wrong group",
                group.group_id
            ));
        }
        slots.push(paged_window_for_group(group, carriers[index])?);
    }
    Ok(slots)
}
